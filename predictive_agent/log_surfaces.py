"""Three-surface structured logging (P5): operational / cognitive / contextual.

Surfaces
--------
``op``   — operational: *what the agent did* (cycle lifecycle, actions executed).
``cog``  — cognitive: *why* (risk_decision: score vs threshold, chosen action,
           short rationale).
``ctx``  — contextual: *on what state* (decision_context: the signals the
           decision consumed — markov state, memory/cpu, Kalman trend,
           restart and log-error rates).

A post-hoc audit reconstructs a decision by reading the ``cog`` event (why),
the ``ctx`` event (evidence) and the ``op`` stream (effect).

Design
------
``emit`` (log-only, no pod) and ``record`` (per-pod, also buffered for
``/trace``) are wired through ONE internal path, :func:`_append`. Single path =
single policy: the ``LOG_SURFACES`` filter, the never-raise guarantee and the
ring-buffer write are defined exactly once, so the two entry points cannot
drift apart. ``emit`` appends with ``pod_key=None`` (those entries are
invisible to :func:`trace`, which filters on ``pod_key``).

Configuration (read from ``os.environ`` on every call — no import-time
snapshot, so tests and live reconfiguration just work):

``LOG_FORMAT``     ``json`` → one ``json.dumps`` line per event on the
                   package logger (``predictive-agent``); anything else →
                   compact single-line text (the stdlog formatter already
                   stamps time, so ``ts`` is not repeated in text mode).
``LOG_SURFACES``   comma list of enabled surfaces, default ``"op,cog,ctx"``;
                   a surface not in the list is skipped entirely (neither
                   logged nor buffered).

Nothing here may ever break a caller (the reconcile loop logs mid-flight), so
every failure is swallowed and reported once via :func:`_warn_once`.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections import deque
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger("predictive-agent")

#: The three audit surfaces, in canonical (documented) order.
ALL_SURFACES: tuple[str, ...] = ("op", "cog", "ctx")

#: In-process ring buffer capacity: enough to hold several reconcile cycles of
#: a mid-size cluster for the ``/trace/<pod>`` endpoint without unbounded growth.
RING_SIZE: int = 2000

_ring: deque[dict[str, Any]] = deque(maxlen=RING_SIZE)
_ring_lock = threading.Lock()

# Once-only failure reporting: a broken sink must not turn into log spam.
_warned_once = False
_warn_lock = threading.Lock()


def _warn_once(msg: str) -> None:
    """Report the first internal failure, then stay quiet."""
    global _warned_once
    with _warn_lock:
        if _warned_once:
            return
        _warned_once = True
    try:
        logger.warning(msg)
    except Exception:  # noqa: BLE001 - even the complaint must never raise
        pass


def surfaces() -> tuple[str, ...]:
    """Return the enabled surfaces, canonical order, from ``LOG_SURFACES``.

    Unset → all three. Entries are stripped/lower-cased and matched against
    :data:`ALL_SURFACES`; unknown names are ignored. An explicitly empty list
    disables every surface (a deliberate opt-out, not a typo to paper over).
    """
    raw = os.environ.get("LOG_SURFACES")
    if raw is None:
        return ALL_SURFACES
    enabled = {part.strip().lower() for part in raw.split(",") if part.strip()}
    return tuple(s for s in ALL_SURFACES if s in enabled)


def emit(surface: str, event: str, **fields: Any) -> None:
    """Emit one event on ``surface`` (``"op"`` | ``"cog"`` | ``"ctx"``).

    Logs the event (format per ``LOG_FORMAT``) and appends it to the ring
    buffer without a ``pod_key``. Never raises.
    """
    _append(surface, event, dict(fields), pod_key=None)


def record(pod_key: str, surface: str, event: str, **fields: Any) -> None:
    """Record a per-pod event: logged like :func:`emit` *and* buffered under
    ``pod_key`` so :func:`trace` / ``GET /trace/<pod_key>`` can replay it."""
    _append(surface, event, dict(fields), pod_key=pod_key)


def trace(pod_key: str, limit: int = 100) -> list[dict[str, Any]]:
    """Return the most recent buffered events for ``pod_key`` (newest first).

    Unknown pods yield ``[]``. Copies are returned — callers cannot mutate the
    buffer. A non-positive ``limit`` yields ``[]``.
    """
    if limit is None or limit <= 0:
        return []
    with _ring_lock:
        snapshot = list(_ring)
    out: list[dict[str, Any]] = []
    for entry in reversed(snapshot):
        if entry.get("pod_key") != pod_key:
            continue
        out.append(dict(entry))
        if len(out) >= limit:
            break
    return out


def reset() -> None:
    """Drop the ring buffer and the once-only warning stamp (tests)."""
    global _warned_once
    with _ring_lock:
        _ring.clear()
    with _warn_lock:
        _warned_once = False


# ─── Single internal path ────────────────────────────────────────────────────

def _append(
    surface: str, event: str, fields: dict, pod_key: str | None = None
) -> None:
    """The one path both :func:`emit` and :func:`record` flow through.

    Order: surface gate → payload build → ring buffer → log line. Wrapped in a
    blanket except so a broken sink (or a hostile field object) can never
    propagate into the caller.
    """
    try:
        if surface not in ALL_SURFACES or surface not in surfaces():
            return  # unknown or disabled surface: skipped, by policy
        entry: dict[str, Any] = {
            "ts": _now_iso(),
            "surface": surface,
            "event": event,
        }
        if pod_key is not None:
            entry["pod_key"] = pod_key
        if fields:
            entry.update(fields)
        with _ring_lock:
            _ring.append(dict(entry))  # copy: later caller mutations are theirs
        _log_entry(entry)
    except Exception:  # noqa: BLE001 - logging must never break the caller
        _warn_once("log_surfaces: event dropped (sink failure, suppressed)")


def _now_iso() -> str:
    """UTC timestamp, millisecond precision, ``Z``-suffixed (sorts/compares)."""
    return datetime.now(timezone.utc).isoformat(
        timespec="milliseconds"
    ).replace("+00:00", "Z")


def _log_entry(entry: dict[str, Any]) -> None:
    """Write one event to the package logger in the configured format."""
    fmt = (os.environ.get("LOG_FORMAT") or "text").strip().lower()
    if fmt == "json":
        # Exactly one json.dumps line: {ts, surface, event[, pod_key], **fields}.
        # default=str keeps arbitrary field objects from raising here.
        logger.info(json.dumps(entry, default=str))
        return
    flat = " ".join(
        f"{key}={entry[key]}"
        for key in entry
        if key not in ("ts", "surface", "event")
    )
    # Collapse internal whitespace so field values (e.g. multi-line rationales)
    # cannot split the record across lines.
    logger.info(
        "%s %s %s", entry["surface"], entry["event"], " ".join(flat.split())
    )
