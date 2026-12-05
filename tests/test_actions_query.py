"""P1: /actions query semantics — filter full history before limit/offset.

Verifies that the action-history endpoint:
- filters the *full bounded* remediation log before applying ``limit``, so an
  acted entry older than the limit is still returned when filtered by outcome;
- exposes ``total`` as the full filtered count, independent of ``limit``;
- supports ``offset`` pagination so older matches are reachable without
  raising ``limit``;
- honours the namespace / target / since filters.

Handlers are driven fully in-process (no sockets/threads), mirroring
``tests/test_server_edges2.py``.
"""

import io
import json
from typing import Dict, List, Optional, Tuple
from unittest import mock

import pytest

import predictive_agent.server as server
from predictive_agent.remediator import RemediationManager


class _NoCloseBytesIO(io.BytesIO):
    """BytesIO whose ``close`` is a no-op so the response stays readable."""

    def close(self):
        pass


class _FakeSocket:
    """Minimal stand-in for a connected socket (mirrors test_server_edges.py)."""

    def __init__(self, raw_request):
        self.rfile = io.BytesIO(raw_request)
        self.wfile = _NoCloseBytesIO()

    def makefile(self, mode, *args, **kwargs):
        return self.rfile if mode.startswith("r") else self.wfile

    def sendall(self, data):
        self.wfile.write(data)

    def shutdown(self, how):
        pass

    def close(self):
        pass


class _TestRequestHandler(server.RequestHandler):
    wbufsize = 65536


def _dispatch(method: str, path: str, body: bytes = b"", headers: Optional[Dict[str, str]] = None) -> Tuple[int, str]:
    """Run one full HTTP request through RequestHandler; return (status, body_str)."""
    lines = [f"{method} {path} HTTP/1.0"]
    headers = dict(headers or {})
    if body:
        headers.setdefault("Content-Length", str(len(body)))
    for name, value in headers.items():
        lines.append(f"{name}: {value}")
    raw = ("\r\n".join(lines) + "\r\n\r\n").encode() + body

    sock = _FakeSocket(raw)
    _TestRequestHandler(sock, ("127.0.0.1", 0), mock.Mock())

    response = sock.wfile.getvalue()
    head, _, payload = response.partition(b"\r\n\r\n")
    status_line = head.split(b"\r\n", 1)[0].decode("utf-8", "replace")
    status = int(status_line.split(" ", 2)[1])
    return status, payload.decode("utf-8", "replace")


def _json(result: Tuple[int, str]) -> Tuple[int, dict]:
    """Return (status, parsed_json) for a ``_dispatch`` result."""
    status, body = result
    return status, json.loads(body)


def _entry(action: str = "pod_restart", outcome: str = "skipped",
           namespace: str = "openedusuite", target: str = "api",
           timestamp: str = "2026-12-01T00:00:00+00:00",
           idx: int = 0) -> dict:
    """A remediation-log entry shaped exactly like ``_add_to_remediation_log``."""
    return {
        "action": action,
        "target": target,
        "namespace": namespace,
        "outcome": outcome,
        "lifecycle": outcome,
        "idempotency_key": f"{namespace}/{target}-{idx}/{action}/window",
        "success": outcome == "acted",
        "dry_run": False,
        "message": f"{outcome} {action}",
        "timestamp": timestamp,
        "command": action,
    }


@pytest.fixture
def ctx():
    """Stub the module-level server context with a real remediation manager."""
    fresh = server._ServerState()
    manager = RemediationManager(dry_run=False, risk_threshold=0.9)
    fresh.remediation_manager = manager
    with mock.patch.object(server, "_context", fresh):
        yield fresh


def _populate(manager: RemediationManager, entries: List[dict]) -> None:
    """Seed the structured remediation log (newest entries at the end)."""
    manager.context.remediation_log.extend(entries)


def _log_with_old_acted(n_skipped: int = 30, n_acted: int = 2) -> List[dict]:
    """A log with ``n_acted`` acted entries older than the recent ``n_skipped``
    skipped entries — the exact live shape that used to hide acted entries
    behind ``limit``."""
    acted = [
        _entry(outcome="acted", timestamp=f"2026-11-30T00:{i:02d}:00+00:00", idx=i)
        for i in range(n_acted)
    ]
    skipped = [
        _entry(outcome="skipped", timestamp=f"2026-12-01T00:{i:02d}:00+00:00", idx=i)
        for i in range(n_skipped)
    ]
    return acted + skipped


def test_acted_older_than_limit_returned_when_filtered(ctx):
    """An acted entry beyond the most-recent ``limit`` entries is still
    returned when filtered by outcome=acted (filter-before-limit)."""
    _populate(ctx.remediation_manager, _log_with_old_acted())
    status, body = _json(_dispatch("GET", "/actions?outcome=acted&limit=20"))
    assert status == 200
    assert body["total"] == 2
    acted = [e for e in body["actions"] if e["outcome"] == "acted"]
    assert len(acted) == 2
    # The returned acted entries are the old ones, not truncated away.
    assert all("2026-11-30" in e["timestamp"] for e in acted)


def test_total_independent_of_limit(ctx):
    """``total`` is the full filtered count and does not shrink with ``limit``."""
    _populate(ctx.remediation_manager, _log_with_old_acted())
    _, body_small = _json(_dispatch("GET", "/actions?outcome=acted&limit=1"))
    _, body_large = _json(_dispatch("GET", "/actions?outcome=acted&limit=30"))
    assert body_small["total"] == 2
    assert body_large["total"] == 2
    # limit still controls how many are actually returned (pagination size).
    assert len(body_small["actions"]) == 1
    assert len(body_large["actions"]) == 2


def test_offset_paginates_older_matches(ctx):
    """``offset`` pages into older acted entries without raising ``limit``."""
    _populate(ctx.remediation_manager, _log_with_old_acted())
    _, first = _json(_dispatch("GET", "/actions?outcome=acted&limit=1&offset=0"))
    _, second = _json(_dispatch("GET", "/actions?outcome=acted&limit=1&offset=1"))
    _, beyond = _json(_dispatch("GET", "/actions?outcome=acted&limit=1&offset=5"))
    assert first["total"] == 2
    assert second["total"] == 2
    assert len(first["actions"]) == 1
    assert len(second["actions"]) == 1
    assert first["offset"] == 0
    assert second["offset"] == 1
    # Out-of-range offset yields an empty page but keeps the honest total.
    assert beyond["actions"] == []
    assert beyond["total"] == 2


def test_namespace_filter(ctx):
    """namespace filter narrows the full history before pagination."""
    entries = [
        _entry(outcome="acted", namespace="openedusuite", idx=0),
        _entry(outcome="acted", namespace="kube-system", idx=1),
        _entry(outcome="skipped", namespace="openedusuite", idx=2),
    ]
    _populate(ctx.remediation_manager, entries)
    status, body = _json(_dispatch("GET", "/actions?outcome=acted&namespace=kube-system"))
    assert status == 200
    assert body["total"] == 1
    assert body["actions"][0]["namespace"] == "kube-system"


def test_target_filter(ctx):
    """target filter narrows matches on the target string."""
    entries = [
        _entry(outcome="acted", target="api-0", idx=0),
        _entry(outcome="acted", target="worker", idx=1),
        _entry(outcome="acted", target="api-2", idx=2),
    ]
    _populate(ctx.remediation_manager, entries)
    _, body = _json(_dispatch("GET", "/actions?outcome=acted&target=worker"))
    assert body["total"] == 1
    assert body["actions"][0]["target"] == "worker"


def test_since_filter(ctx):
    """since is a lexical ISO-8601 prefix/floor comparison on timestamps."""
    entries = [
        _entry(outcome="acted", timestamp="2026-11-30T23:00:00+00:00", idx=0),
        _entry(outcome="acted", timestamp="2026-12-02T01:00:00+00:00", idx=1),
    ]
    _populate(ctx.remediation_manager, entries)
    _, body = _json(_dispatch("GET", "/actions?outcome=acted&since=2026-12-01T00:00:00"))
    assert body["total"] == 1
    assert "2026-12-02" in body["actions"][0]["timestamp"]


def test_default_limit_still_applies_to_unfiltered_query(ctx):
    """Without a filter, limit still bounds the returned page of newest entries."""
    entries = _log_with_old_acted(n_skipped=30, n_acted=2)
    _populate(ctx.remediation_manager, entries)
    _, body = _json(_dispatch("GET", "/actions?limit=20"))
    assert body["total"] == 32
    assert len(body["actions"]) == 20
    # Unfiltered pagination returns the newest entries first (end of log).
    assert all(e["outcome"] == "skipped" for e in body["actions"])
