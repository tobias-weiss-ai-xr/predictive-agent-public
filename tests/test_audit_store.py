"""P4: RemediationAuditStore — single canonical remediation audit/history store.

Verifies that:
- one ``append`` records both views (object + serialized) in lockstep, with
  the legacy /actions entry keys preserved on roundtrip;
- filtering runs over the full bounded history BEFORE limit/offset pagination,
  so an acted entry older than the recent window stays reachable;
- stats count each outcome separately (a skipped decision is never a failure);
- the store is bounded: the oldest records drop once ``max_entries`` is hit;
- the manager keeps exactly one canonical history: ``audit_trail`` and
  ``context.remediation_log`` are live views of the same records, appended
  once per decision — including planner-path decisions that previously
  reached only one of the two containers.
"""

from predictive_agent.audit import RemediationAuditStore
from predictive_agent.remediator import (
    RemediationAction,
    RemediationManager,
    RemediationOutcome,
    RemediationResult,
)

LEGACY_ENTRY_KEYS = {
    "action", "target", "namespace", "outcome", "lifecycle",
    "idempotency_key", "success", "dry_run", "message", "timestamp", "command",
}


def _result(
    action: str = "pod_restart",
    target: str = "ns1/pod-1",
    outcome: str = "acted",
    success: bool = True,
    timestamp: str = "2026-12-01T00:00:00+00:00",
    idempotency_key: str = "",
    dry_run: bool = False,
) -> RemediationResult:
    return RemediationResult(
        action=action,
        target=target,
        success=success,
        dry_run=dry_run,
        message=f"{outcome} {action}",
        timestamp=timestamp,
        command=action,
        outcome=outcome,
        idempotency_key=idempotency_key,
    )


class _FakeAction(RemediationAction):
    """Minimal eligible action whose executions always succeed."""

    name = "scale"

    def __init__(self):
        self.executed = 0

    def should_execute(self, pod_state, prediction, risk_score):
        return True

    def execute(self, target, context):
        self.executed += 1
        return RemediationResult(
            action=self.name,
            target=target,
            success=True,
            dry_run=context.dry_run,
            message=f"executed {self.name}",
            command=self.name,
        )


class _Pod:
    """Stand-in with the attributes evaluate()/dispatch read off a pod."""

    def __init__(self, name="pod-1", namespace="ns1", node_name="node-1"):
        self.name = name
        self.namespace = namespace
        self.node_name = node_name
        self.state = "STRESSED"
        self.deployment = "dep-1"
        self.cpu_trend = 0.0
        self.memory_trend = 0.0


# ── append / roundtrip ──────────────────────────────────────────────────────

class TestAppendRoundtrip:
    def test_append_records_both_views_in_lockstep(self):
        store = RemediationAuditStore()
        result = _result(idempotency_key="ns1/pod-1/scale/w300")
        entry = store.append(result, "ns1")

        assert store.results == [result]
        assert store.entries == [entry]
        assert len(store) == 1

    def test_serialized_entry_keeps_legacy_keys_and_values(self):
        store = RemediationAuditStore()
        entry = store.append(_result(idempotency_key="k1"), "ns1")

        assert set(entry) == LEGACY_ENTRY_KEYS
        assert entry["action"] == "pod_restart"
        assert entry["target"] == "ns1/pod-1"
        assert entry["namespace"] == "ns1"
        assert entry["outcome"] == "acted"
        # lifecycle mirrors the extended verdict (outcome here).
        assert entry["lifecycle"] == "acted"
        assert entry["idempotency_key"] == "k1"
        assert entry["success"] is True
        assert entry["dry_run"] is False
        assert entry["message"] == "acted pod_restart"
        assert entry["timestamp"] == "2026-12-01T00:00:00+00:00"
        assert entry["command"] == "pod_restart"

    def test_roundtrip_through_recent_entries(self):
        store = RemediationAuditStore()
        first = store.append(_result(outcome="acted", timestamp="2026-12-01T00:00:00+00:00"), "ns1")
        second = store.append(
            _result(outcome="skipped", success=False, timestamp="2026-12-01T00:01:00+00:00"),
            "ns1",
        )

        assert store.recent_entries() == [first, second]
        assert store.recent_entries(limit=1) == [second]
        # limit=None returns the full bounded history (filter-then-paginate).
        full = store.recent_entries(limit=None)
        assert full == [first, second]

    def test_extended_lifecycle_verdict_preserved(self):
        store = RemediationAuditStore()
        entry = store.append(_result(outcome=RemediationOutcome.HELD.value, success=False), "ns1")
        assert entry["outcome"] == "held"
        assert entry["lifecycle"] == "held"

    def test_stats_zero_fill_keeps_shape_stable(self):
        store = RemediationAuditStore()
        stats = store.stats(outcomes=["acted", "skipped", "failed"])
        assert stats == {"total": 0, "successful": 0, "dry_run": 0,
                         "outcomes": {"acted": 0, "skipped": 0, "failed": 0}}


# ── filter before limit ─────────────────────────────────────────────────────

def _seed_log(store: RemediationAuditStore, n_skipped: int = 30, n_acted: int = 2) -> None:
    """A log with acted entries older than the recent skipped window."""
    for i in range(n_acted):
        store.append(
            _result(outcome="acted", timestamp=f"2026-11-30T00:{i:02d}:00+00:00"),
            "openedusuite",
        )
    for i in range(n_skipped):
        store.append(
            _result(outcome="skipped", success=False,
                    timestamp=f"2026-12-01T00:{i:02d}:00+00:00"),
            "openedusuite",
        )


class TestFilterBeforeLimit:
    def test_old_acted_entries_reachable_through_outcome_filter(self):
        store = RemediationAuditStore()
        _seed_log(store)
        # A naive limit-first slice of the newest 20 would hide both acted
        # entries entirely; the filter runs over the full bounded history.
        assert len(store.recent_entries(limit=20)) == 20
        acted = store.filter(outcome="acted")
        assert len(acted) == 2
        assert all(e["outcome"] == "acted" for e in acted)
        assert all("2026-11-30" in e["timestamp"] for e in acted)

    def test_total_is_full_filtered_count_independent_of_limit(self):
        store = RemediationAuditStore()
        _seed_log(store)
        filtered = store.filter(outcome="acted")
        assert len(store.paginate(filtered, limit=1)) == 1
        assert len(store.paginate(filtered, limit=30)) == 2
        assert len(filtered) == 2

    def test_offset_pages_newest_first(self):
        store = RemediationAuditStore()
        _seed_log(store, n_skipped=3, n_acted=2)
        filtered = store.filter(outcome="acted")
        first = store.paginate(filtered, limit=1, offset=0)
        second = store.paginate(filtered, limit=1, offset=1)
        beyond = store.paginate(filtered, limit=1, offset=5)
        # offset 0 is the most recent page; growing offsets walk backwards.
        assert first[0]["timestamp"] == "2026-11-30T00:01:00+00:00"
        assert second[0]["timestamp"] == "2026-11-30T00:00:00+00:00"
        assert beyond == []

    def test_all_predicates_narrow_the_history(self):
        store = RemediationAuditStore()
        store.append(_result(action="scale", target="api", outcome="acted"), "ns1")
        store.append(_result(action="scale", target="worker", outcome="acted"), "kube-system")
        store.append(
            _result(action="pod_restart", target="worker", outcome="skipped",
                    success=False, timestamp="2026-12-02T01:00:00+00:00"),
            "ns1",
        )

        assert len(store.filter(action="scale")) == 2
        assert len(store.filter(namespace="kube-system")) == 1
        assert [e["target"] for e in store.filter(target="worker")] == ["worker", "worker"]
        assert [e["action"] for e in store.filter(target="worker", namespace="kube-system")] == ["scale"]
        # since is a lexical ISO-8601 floor on timestamps.
        assert len(store.filter(since="2026-12-02T00:00:00")) == 1
        assert store.filter(since="2026-12-02T00:00:00")[0]["action"] == "pod_restart"
        # combined predicates AND together.
        assert len(store.filter(action="scale", outcome="skipped")) == 0


# ── stats ───────────────────────────────────────────────────────────────────

class TestStatsSeparateOutcomes:
    def test_skipped_and_failed_counted_separately(self):
        store = RemediationAuditStore()
        store.append(_result(outcome="acted"), "ns1")
        store.append(_result(outcome="skipped", success=False), "ns1")
        store.append(_result(outcome="failed", success=False), "ns1")
        store.append(_result(outcome="skipped", success=False), "ns1")
        store.append(_result(outcome="held", success=False), "ns1")

        stats = store.stats()
        assert stats["total"] == 5
        assert stats["successful"] == 1
        assert stats["dry_run"] == 0
        assert stats["outcomes"]["skipped"] == 2
        assert stats["outcomes"]["failed"] == 1
        assert stats["outcomes"]["acted"] == 1
        assert stats["outcomes"]["held"] == 1

    def test_dry_run_counted(self):
        store = RemediationAuditStore()
        store.append(_result(dry_run=True), "ns1")
        store.append(_result(outcome="skipped", success=False), "ns1")
        assert store.stats()["dry_run"] == 1

    def test_unrequested_observed_outcomes_still_counted(self):
        store = RemediationAuditStore()
        store.append(_result(outcome="review_required", success=False), "ns1")
        stats = store.stats(outcomes=["acted"])
        assert stats["outcomes"]["review_required"] == 1
        assert stats["outcomes"]["acted"] == 0


# ── bounding ────────────────────────────────────────────────────────────────

class TestBounded:
    def test_oldest_records_drop_over_max_entries(self):
        store = RemediationAuditStore(max_entries=5)
        for i in range(8):
            store.append(
                _result(timestamp=f"2026-12-01T00:0{i}:00+00:00"), "ns1"
            )

        assert len(store) == 5
        assert [e["timestamp"] for e in store.entries] == [
            "2026-12-01T00:03:00+00:00",
            "2026-12-01T00:04:00+00:00",
            "2026-12-01T00:05:00+00:00",
            "2026-12-01T00:06:00+00:00",
            "2026-12-01T00:07:00+00:00",
        ]
        # Both views stay aligned after trimming.
        assert [r.timestamp for r in store.results] == [e["timestamp"] for e in store.entries]

    def test_max_entries_floor_is_one(self):
        store = RemediationAuditStore(max_entries=0)
        store.append(_result(), "ns1")
        store.append(_result(timestamp="2026-12-01T00:01:00+00:00"), "ns1")
        assert len(store) == 1


# ── adopting externally restored history ────────────────────────────────────

class TestAdoptEntries:
    def test_unknown_entries_ingested_into_both_views(self):
        store = RemediationAuditStore()
        restored = [{
            "action": "pod_restart", "target": "ns/p1", "namespace": "ns",
            "outcome": "acted", "lifecycle": "acted", "idempotency_key": "k",
            "success": True, "dry_run": False, "message": "acted pod_restart",
            "timestamp": "2026-12-01T00:00:00+00:00", "command": "pod_restart",
        }]
        adopted = store.adopt_entries(restored, RemediationResult.from_audit_entry)

        assert adopted == 1
        assert store.entries == restored
        assert store.results[0].action == "pod_restart"
        assert store.results[0].get_outcome() == "acted"

    def test_known_entries_are_skipped(self):
        store = RemediationAuditStore()
        result = _result(timestamp="2026-12-01T00:00:00+00:00")
        entry = store.append(result, "ns1")
        # A trimmed write-back of this store's own tail adopts nothing.
        assert store.adopt_entries([entry], RemediationResult.from_audit_entry) == 0
        assert len(store) == 1

    def test_non_dict_entries_ignored(self):
        store = RemediationAuditStore()
        assert store.adopt_entries([None, "junk", 42], RemediationResult.from_audit_entry) == 0
        assert len(store) == 0


# ── manager delegation: one canonical history, no duplicate state ───────────

class TestManagerSingleStore:
    def _manager(self) -> tuple[RemediationManager, _FakeAction]:
        mgr = RemediationManager(dry_run=False, risk_threshold=0.9)
        action = _FakeAction()
        mgr.register_action(action)
        return mgr, action

    def test_reactive_decision_appended_once_to_both_views(self):
        mgr, _action = self._manager()
        results = mgr.evaluate(_Pod(), None, 0.9)

        assert len(results) == 1
        assert len(mgr.audit_trail) == 1
        assert len(mgr.get_remediation_log(limit=None)) == 1
        assert len(mgr.context.remediation_log) == 1

    def test_views_are_aliases_of_one_store(self):
        mgr, _action = self._manager()
        mgr.evaluate(_Pod(), None, 0.9)

        assert mgr.audit_trail is mgr.audit_store.results
        assert mgr.context.remediation_log is mgr.audit_store.entries
        # Same record count on both sides of the store: one decision, one record.
        assert len(mgr.audit_store.results) == len(mgr.audit_store.entries) == 1
        assert mgr.get_stats()["total_actions"] == len(mgr.get_remediation_log(limit=None))

    def test_planner_path_reaches_both_views(self):
        """Previously the planner path wrote only the object view — the
        served /actions history diverged from the metrics. Both now come from
        one store append."""
        mgr, _action = self._manager()
        result = mgr._apply_named_action(
            "scale", "pod-1", _Pod(), None, 0.9, "ns1", "node-1",
        )

        assert result is not None and result.success is True
        assert len(mgr.audit_trail) == 1
        entries = mgr.get_remediation_log(limit=None)
        assert len(entries) == 1
        assert entries[0]["outcome"] == "acted"
        assert entries[0]["namespace"] == "ns1"
        assert mgr.get_stats()["outcomes"]["acted"] == 1

    def test_entry_shape_matches_legacy_add_to_remediation_log(self):
        mgr, _action = self._manager()
        mgr.evaluate(_Pod(), None, 0.9)
        entry = mgr.get_remediation_log(limit=None)[0]
        assert set(entry) == LEGACY_ENTRY_KEYS
        assert entry["namespace"] == "ns1"
        assert entry["action"] == "scale"

    def test_restored_history_adopted_and_never_duplicated(self):
        """bootstrap restores the persisted log into context.remediation_log;
        the manager must adopt it into the store and keep appending to the
        same history without re-counting the write-back snapshot."""
        mgr, action = self._manager()
        restored = [{
            "action": "pod_restart", "target": "ns/old", "namespace": "ns",
            "outcome": "acted", "lifecycle": "acted", "idempotency_key": "",
            "success": True, "dry_run": False, "message": "acted pod_restart",
            "timestamp": "2026-11-30T00:00:00+00:00", "command": "pod_restart",
        }]
        mgr.context.remediation_log = restored

        log = mgr.get_remediation_log(limit=None)
        assert log == restored
        # Adopted into the object view too, so stats see the restored history.
        assert len(mgr.audit_trail) == 1
        assert mgr.get_stats()["total_actions"] == 1

        # The reconcile persist phase writes back a trimmed snapshot of the
        # same history — adopting it must not duplicate anything.
        mgr.context.remediation_log = mgr.get_remediation_log(limit=100)
        assert len(mgr.get_remediation_log(limit=None)) == 1

        # New decisions extend the same canonical list.
        mgr.evaluate(_Pod(), None, 0.9)
        assert len(mgr.audit_trail) == 2
        assert len(mgr.get_remediation_log(limit=None)) == 2
        assert mgr.context.remediation_log is mgr.audit_store.entries
        assert action.executed == 1

    def test_get_remediation_log_limit_semantics_unchanged(self):
        mgr, _action = self._manager()
        for i in range(5):
            mgr.audit_store.append(
                _result(timestamp=f"2026-12-01T00:0{i}:00+00:00"), "ns1"
            )
        assert len(mgr.get_remediation_log()) == 5
        assert len(mgr.get_remediation_log(limit=2)) == 2
        assert mgr.get_remediation_log(limit=2)[-1]["timestamp"] == "2026-12-01T00:04:00+00:00"
        assert len(mgr.get_remediation_log(limit=None)) == 5

    def test_wholesale_audit_trail_rebind_refolded_into_store(self):
        """Legacy consumers may replace the object view wholesale
        (``manager.audit_trail = [results...]``); the store re-derives both
        views from it so stats and the served history keep agreeing."""
        mgr, _action = self._manager()
        mgr.audit_trail = [
            _result(outcome="acted"),
            _result(action="scale", outcome="skipped", success=False),
        ]
        stats = mgr.get_stats()
        assert stats["total_actions"] == 2
        assert stats["outcomes"]["skipped"] == 1
        assert stats["outcomes"]["acted"] == 1
        # The rebound list became the canonical object view again, and the
        # serialized view was re-derived from the same records.
        assert mgr.audit_trail is mgr.audit_store.results
        assert len(mgr.get_remediation_log(limit=None)) == 2

        # A later decision extends the same canonical history.
        mgr.evaluate(_Pod(), None, 0.9)
        assert len(mgr.audit_trail) == 3
        assert len(mgr.get_remediation_log(limit=None)) == 3

    def test_direct_audit_trail_append_still_visible_in_stats(self):
        """Backward compatibility: callers appending results straight onto
        ``audit_trail`` (as older tests/consumers do) keep working."""
        mgr, _action = self._manager()
        mgr.audit_trail.append(_result(outcome="skipped", success=False))
        stats = mgr.get_stats()
        assert stats["total_actions"] == 1
        assert stats["outcomes"]["skipped"] == 1
        assert stats["failed_actions"] == 0
