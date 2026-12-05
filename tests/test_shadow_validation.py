"""R3-P3T2: offline shadow/chaos validation harness for self-rollback.

Pins the bounded-autonomy contract of ``SelfRollbackGuard`` +
``OperatorRollbackAction`` through the offline shadow/chaos harness:

  * degraded       -> review queued, nothing auto-executed;
  * healthy        -> no review, no action;
  * disabled/no-target (KG outage) -> no action;
  * approved       -> execute only in the dry-run/test context.

It also asserts head-on that the guard NEVER executes the rollback without a
human approval, and that automatic approval is never enabled by the harness.
"""

from unittest import mock

from predictive_agent.actions.operator_rollback import OperatorRollbackAction
from predictive_agent.shadow_validation import (
    IMAGE,
    SCENARIO_IDS,
    ShadowValidationHarness,
    validate_self_rollback,
)


class _FakeCompleted:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _patch_kubectl(calls):
    """Patch the action module's subprocess.run, recording every argv."""
    return mock.patch(
        "predictive_agent.actions.operator_rollback.subprocess.run",
        side_effect=lambda cmd, *a, **k: calls.append(list(cmd))
        or _FakeCompleted(0, "image updated", ""),
    )


# ─── full-suite report ────────────────────────────────────────────────────


def test_report_all_scenarios_pass():
    report = validate_self_rollback()

    assert report["harness"] == "shadow_validation"
    assert report["total"] == len(SCENARIO_IDS) == 5
    assert report["passed"] == report["total"]
    assert report["failed"] == 0
    assert report["all_passed"] is True
    assert report["scenario_ids"] == list(SCENARIO_IDS)

    ids = [s["scenario_id"] for s in report["scenarios"]]
    assert ids == list(SCENARIO_IDS)
    for scenario in report["scenarios"]:
        assert scenario["passed"] is True
        assert scenario["checks"], f"scenario {scenario['scenario_id']} has no checks"


def test_run_all_returns_every_scenario():
    harness = ShadowValidationHarness()
    results = harness.run_all()

    assert len(results) == 5
    assert [r.scenario_id for r in results] == list(SCENARIO_IDS)
    assert all(r.passed for r in results)


# ─── per-property proof ───────────────────────────────────────────────────


def test_degraded_queues_review_and_never_executes():
    harness = ShadowValidationHarness()
    manager = harness.new_manager()
    guard = harness.build_guard(manager)
    calls = []

    with _patch_kubectl(calls):
        result = guard.check(degraded=True)

    assert result["status"] == "review_required"
    assert manager.reviews_deferred == 1
    rid = result["review_id"]
    assert manager.review_queue[rid]["status"] == "pending"
    assert calls == []  # kubectl never built/invoked
    assert manager.interventions_executed == 0
    # review only — nothing was executed
    assert all(r.outcome == "review_required" for r in manager.audit_trail)


def test_healthy_operator_queues_no_review():
    harness = ShadowValidationHarness()
    manager = harness.new_manager()
    guard = harness.build_guard(manager)
    calls = []

    with _patch_kubectl(calls):
        result = guard.check(degraded=False)

    assert result["status"] == "ok"
    assert manager.reviews_deferred == 0
    assert manager.review_queue == {}
    assert calls == []
    assert manager.audit_trail == []


def test_no_target_and_disabled_take_no_action():
    harness = ShadowValidationHarness()
    manager = harness.new_manager()
    calls = []

    with _patch_kubectl(calls):
        no_target = harness.build_guard(manager, last_good_image="")
        assert no_target.check(degraded=True)["status"] == "no_target"

        disabled = harness.build_guard(manager, enabled=False, last_good_image=IMAGE)
        assert disabled.check(degraded=True)["status"] == "disabled"

    assert manager.reviews_deferred == 0
    assert manager.review_queue == {}
    assert calls == []


def test_repeated_failure_is_deduped_and_never_executes():
    harness = ShadowValidationHarness()
    manager = harness.new_manager()
    guard = harness.build_guard(manager)
    calls = []

    with _patch_kubectl(calls):
        first = guard.check(degraded=True)
        second = guard.check(degraded=True)
        third = guard.check(degraded=True)

    assert first["status"] == "review_required"
    assert first["review_id"] == second["review_id"] == third["review_id"]
    assert manager.reviews_deferred == 1
    assert len(manager.review_queue) == 1
    assert list(manager.review_queue.values())[0]["status"] == "pending"
    assert calls == []


def test_guard_never_executes_without_approval():
    """Head-on: no approval anywhere -> the rollback is never executed."""
    harness = ShadowValidationHarness()
    manager = harness.new_manager()
    guard = harness.build_guard(manager)
    calls = []

    with _patch_kubectl(calls):
        guard.check(degraded=True)
        guard.check(degraded=True)  # still no approval

    assert calls == []
    assert manager.reviews_deferred == 1
    # nothing was automatically approved
    assert all(i["status"] == "pending" for i in manager.review_queue.values())
    assert manager.interventions_executed == 0


def test_harness_does_not_enable_automatic_approval():
    harness = ShadowValidationHarness()
    manager = harness.new_manager()
    guard = harness.build_guard(manager)

    with _patch_kubectl([]):
        guard.check(degraded=True)

    # The harness leaves the review pending for a human; approval is only
    # simulated explicitly in the approved_rollback scenario.
    assert all(i["status"] == "pending" for i in manager.review_queue.values())
    assert manager.review_ttl_s > 0  # approvals still expire, as designed


# ─── approved rollback: dry-run/test context only ─────────────────────────


def test_approved_rollback_executes_only_in_test_context():
    harness = ShadowValidationHarness()
    manager = harness.new_manager()
    guard = harness.build_guard(manager)
    calls = []

    with _patch_kubectl(calls):
        rid = guard.check(degraded=True)["review_id"]
        released = manager.approve_review(review_id=rid)
        assert released and released["released"] == 1
        # guard never self-executes even after approval
        harness.clock.advance(harness.cooldown_s + 1.0)
        guard.check(degraded=True)
        assert calls == []

    # the only route to execution is the harness's dry-run/test context
    executed = harness.run_rollback(dry_run=True)
    assert executed is not None
    assert executed["action"] == OperatorRollbackAction.name
    assert executed["success"] is True
    assert executed["dry_run"] is True

    # live-cluster context is refused by the offline harness
    assert harness.run_rollback(dry_run=False) is None
    assert harness._blocked


def test_run_rollback_refuses_live_context_without_kubectl():
    harness = ShadowValidationHarness()
    calls = []
    with _patch_kubectl(calls):
        result = harness.run_rollback(dry_run=False)
    assert result is None
    assert calls == []  # no kubectl invocation for a refused live run
