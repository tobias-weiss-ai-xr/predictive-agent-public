"""Bounded audit/history store for remediation decisions (P4).

Historically the remediation history lived in two independent containers on
``RemediationManager``:

* ``audit_trail`` — list[RemediationResult], read by ``get_stats`` (metrics);
* ``context.remediation_log`` — list[dict], read by ``/actions`` and
  ``/remediation-log``.

They were appended by separate call sites, so the metric view and the served
history could diverge (e.g. planner-path decisions reached only one of them).
``RemediationAuditStore`` is the single canonical owner of that history: one
``append`` writes both views in lockstep, and every read (filter, pagination,
stats, serialization) is served from the same records.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from predictive_agent.remediator import RemediationResult

# Default bound; mirrors the persisted action-history bound in config
# (``ACTION_HISTORY_MAX``) so the in-memory store and the on-disk history
# hold the same window.
DEFAULT_MAX_ENTRIES = 1000


class RemediationAuditStore:
    """Single canonical, bounded store for remediation decisions.

    One ``append(result, namespace)`` writes the object view (``results`` —
    the historical ``RemediationManager.audit_trail``) and the serialized
    view (``entries`` — the historical ``context.remediation_log`` served to
    ``/actions`` and ``/remediation-log``) from the same record, so the two
    surfaces can no longer drift apart.

    The store is bounded: once ``max_entries`` records are held, the oldest
    are dropped from both views together.
    """

    def __init__(self, max_entries: int = DEFAULT_MAX_ENTRIES) -> None:
        self._max_entries = max(1, int(max_entries))
        # Object view: one RemediationResult per decision (metrics / stats).
        self._results: list[RemediationResult] = []
        # Serialized view: one dict per decision (/actions, /remediation-log).
        self._entries: list[dict] = []

    # ── writes ──────────────────────────────────────────────────────────
    def append(self, result: RemediationResult, namespace: str = "") -> dict:
        """Record one remediation decision in both views; returns the entry.

        This is the only write path: the object view and the serialized view
        are updated together, so they can never disagree about what happened.
        """
        entry = self.serialize(result, namespace)
        self._results.append(result)
        self._entries.append(entry)
        self._trim()
        return entry

    def adopt_entries(
        self,
        entries: Sequence[dict],
        reconstruct: Callable[[dict], RemediationResult],
    ) -> int:
        """Ingest externally restored history (state restore, trimmed write-back).

        Two writers outside the manager rebind the serialized view: bootstrap
        restores the persisted action history after an operator restart, and
        the reconcile persist phase writes back the trimmed snapshot it just
        saved. Entries already present in the store (same action/target/
        timestamp/message signature) are skipped, so re-adopting a trimmed
        tail of this store's own history is a no-op. Every ingested entry is
        re-recorded through ``append`` so both views (and the bound) stay in
        lockstep. Returns the number of entries ingested.
        """
        known = {self.signature(entry) for entry in self._entries}
        adopted = 0
        for entry in entries or ():
            if not isinstance(entry, dict):
                continue
            sig = self.signature(entry)
            if sig in known:
                continue
            known.add(sig)
            self.append(reconstruct(entry), str(entry.get("namespace") or ""))
            adopted += 1
        return adopted

    # ── reads ───────────────────────────────────────────────────────────
    @property
    def results(self) -> list[RemediationResult]:
        """Object view (the historical ``audit_trail``), oldest first."""
        return self._results

    @property
    def entries(self) -> list[dict]:
        """Serialized view (the historical ``remediation_log``), oldest first."""
        return self._entries

    def __len__(self) -> int:
        """Number of decisions currently held (the bounded history length)."""
        return len(self._entries)

    def recent_entries(self, limit: Optional[int] = None) -> list[dict]:
        """Serialized view, newest ``limit`` entries (``None`` = full history).

        With ``limit=None`` the full bounded history is returned so callers
        can filter first and paginate afterwards (/actions semantics).
        """
        if limit is None:
            return list(self._entries)
        return self._entries[-limit:]

    def filter(
        self,
        action: Optional[str] = None,
        outcome: Optional[str] = None,
        namespace: Optional[str] = None,
        target: Optional[str] = None,
        since: Optional[str] = None,
    ) -> list[dict]:
        """Serialized entries matching ALL given predicates, oldest → newest.

        Filtering always runs over the full bounded history; pagination
        (``paginate``) is applied afterwards so a small ``limit`` cannot hide
        older matching entries. ``since`` is the same lexical ISO-8601 floor
        comparison the /actions endpoint uses.
        """
        matched: list[dict] = []
        for entry in self._entries:
            if action and entry.get("action") != action:
                continue
            if outcome and entry.get("outcome") != outcome:
                continue
            if namespace and entry.get("namespace") != namespace:
                continue
            if target and entry.get("target") != target:
                continue
            if since and entry.get("timestamp", "") < since:
                continue
            matched.append(entry)
        return matched

    def paginate(
        self,
        entries: Sequence[dict],
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> list[dict]:
        """Newest-first page over ``filter`` output (limit/offset semantics).

        ``offset`` 0 is the most recent page; growing offsets walk backwards
        towards older entries — mirrors the /actions endpoint so callers can
        filter first and paginate afterwards.
        """
        try:
            offset = max(0, int(offset))
        except (TypeError, ValueError):
            offset = 0
        page = list(reversed(entries))[offset:]
        if limit is None:
            return page
        return page[:limit]

    def stats(self, outcomes: Optional[Sequence[str]] = None) -> dict:
        """Aggregate the object view: totals + per-outcome decision counts.

        Each observed outcome is counted separately (a skipped decision is
        never lumped into failed), and keys named in ``outcomes`` are
        zero-filled so callers can keep a stable response shape.
        """
        counted: dict[str, int] = {}
        successful = 0
        dry_run = 0
        for result in self._results:
            if result.success:
                successful += 1
            if result.dry_run:
                dry_run += 1
            outcome = result.get_outcome()
            counted[outcome] = counted.get(outcome, 0) + 1
        for key in outcomes or ():
            counted.setdefault(key, 0)
        return {
            "total": len(self._results),
            "successful": successful,
            "dry_run": dry_run,
            "outcomes": counted,
        }

    # ── serialization ───────────────────────────────────────────────────
    def serialize(self, result: RemediationResult, namespace: str = "") -> dict:
        """Serialize one decision with the legacy /actions entry keys."""
        outcome = result.get_outcome()
        return {
            "action": result.action,
            "target": result.target,
            "namespace": namespace,
            "outcome": outcome,
            # Closed loop: lifecycle mirrors outcome with the extended verdicts
            # (verified/held/reverted/canary/widened/approval_required) so
            # consumers can track act → verify → widen/revert explicitly.
            "lifecycle": result.outcome or outcome,
            "idempotency_key": getattr(result, "idempotency_key", "") or "",
            "success": result.success,
            "dry_run": result.dry_run,
            "message": result.message,
            "timestamp": result.timestamp,
            "command": result.command,
        }

    @staticmethod
    def signature(entry: dict) -> tuple:
        """Identity of a serialized entry (de-duplicates adopted history)."""
        return (
            entry.get("action"),
            entry.get("target"),
            entry.get("timestamp"),
            entry.get("message"),
        )

    # ── bounding ────────────────────────────────────────────────────────
    def _trim(self) -> None:
        """Drop the oldest records from both views together over the bound."""
        overflow = len(self._entries) - self._max_entries
        if overflow > 0:
            del self._entries[:overflow]
        overflow = len(self._results) - self._max_entries
        if overflow > 0:
            del self._results[:overflow]

    def replace(
        self,
        results: Sequence[RemediationResult],
        namespaces: Optional[Sequence[str]] = None,
    ) -> None:
        """Replace both views with the given object records (legacy rebind).

        Some legacy consumers rebind ``manager.audit_trail`` wholesale; the
        store re-derives the serialized view from those records (in place, so
        live aliases keep pointing at the same lists) and both views again
        describe exactly the same history. Namespaces are not carried by
        ``RemediationResult`` and default to "".
        """
        if namespaces is None:
            namespaces = [""] * len(results)
        self._results[:] = results
        self._entries[:] = [
            self.serialize(result, namespace)
            for result, namespace in zip(self._results, namespaces)
        ]
        self._trim()
