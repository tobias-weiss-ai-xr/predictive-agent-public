"""Ephemeral-port helpers for tests that bind the real HTTP server.

Why this module exists
----------------------
``predictive_agent.server.start_server(metrics_port, health_port)`` takes two
explicit TCP ports, so the server fixtures used to hard-code them (18100/18101,
18150/18151, 18170/18171, …). That is fine for a single local run, but the suite
is executed by several agentflow workers at the same time — in parallel
worktrees and in orphaned processes left behind by a killed run — and every one
of them then fights over the same port. The loser raises
``OSError: [Errno 98] Address already in use`` and a whole module's worth of
tests errors out (40 contract-test errors in the incident that motivated this).

The fix is to stop choosing ports ourselves: bind a socket to port ``0``, let
the kernel pick a free one, read the assignment back with ``getsockname()``, and
hand those ports to ``start_server()``. Every run therefore gets its own ports.

The reservation sockets are closed before the caller binds (they must be — the
server cannot bind a port that is still held), which leaves a tiny window where
another process could claim the same port. It is milliseconds wide and the
ports are machine-wide unique per call, so the collision probability is many
orders of magnitude below that of a fixed port shared by every worker.

Usage::

    from tests.server_port_helpers import reserve_port_pair

    @pytest.fixture(scope="module")
    def server():
        metrics_port, health_port = reserve_port_pair()
        srv = start_server(metrics_port, health_port)
        try:
            yield srv
        finally:
            srv.shutdown()   # always release the ports
"""

from __future__ import annotations

import socket
from dataclasses import dataclass

__all__ = ["ServerPorts", "reserve_ephemeral_ports", "reserve_port_pair"]

# The production server binds 0.0.0.0 (see predictive_agent/server.py), so the
# reservation must too: a port that is only free on the loopback interface could
# still be taken on another interface and the server bind would then fail.
BIND_HOST = "0.0.0.0"


@dataclass
class ServerPorts:
    """Mutable ``(metrics, health)`` port holder for module-scoped fixtures.

    A module-scoped fixture cannot hand its ports to individual tests without
    threading a new argument through every signature, so the convention is a
    module-level holder that the fixture fills in before the first test runs::

        PORTS = ServerPorts()

        @pytest.fixture(scope="module")
        def server():
            PORTS.metrics, PORTS.health = reserve_port_pair()
            srv = start_server(PORTS.metrics, PORTS.health)
            try:
                yield srv
            finally:
                srv.shutdown()          # always release the ports

    Tests then build their URLs at call time from ``PORTS.metrics`` /
    ``PORTS.health`` instead of a hard-coded port number.
    """

    metrics: int = 0
    health: int = 0


def reserve_ephemeral_ports(count: int = 2, host: str = BIND_HOST) -> tuple[int, ...]:
    """Reserve ``count`` ephemeral ports and return them as a tuple.

    Each port is obtained by binding a socket to port 0 (kernel-assigned) and
    reading back ``getsockname()[1]``. All sockets are bound *before* any of
    them is closed — otherwise two reservations could land on the same port —
    and every socket is closed before returning so the ports are free again for
    the caller to bind.

    Args:
        count: Number of distinct ports to reserve (>= 1).
        host: Address to reserve on. Defaults to the server's bind address.

    Returns:
        Tuple of ``count`` ints, each a currently-free TCP port.

    Raises:
        ValueError: If ``count`` is not positive.
    """
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count!r}")

    sockets: list[socket.socket] = []
    try:
        for _ in range(count):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            # Deliberately NOT SO_REUSEADDR: the reservation must be exclusive
            # while it is held, so the kernel is forced to hand out ports that
            # no other process is using.
            sock.bind((host, 0))
            sockets.append(sock)
        ports = tuple(int(sock.getsockname()[1]) for sock in sockets)
    finally:
        for sock in sockets:
            sock.close()
    return ports


def reserve_port_pair(host: str = BIND_HOST) -> tuple[int, int]:
    """Reserve two ephemeral ports as ``(metrics_port, health_port)``.

    Thin convenience wrapper over :func:`reserve_ephemeral_ports` for the very
    common "start a server on two free ports" case.
    """
    metrics_port, health_port = reserve_ephemeral_ports(2, host=host)
    return metrics_port, health_port
