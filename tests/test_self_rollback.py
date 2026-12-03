"""R2-T4: self-maintaining operator — canary rollback guard + rollback action.

Covers the Phase-5 bounded-autonomy contract:

- ``OperatorRollbackAction`` rolls the operator deployment back to the
  operator-declared last-good image (``kubectl set image``), never invents an
  image, and is not selected by the per-pod loop.
- ``SelfRollbackGuard.check`` queues that action through the
  RemediationManager review gate (review-gated, NEVER executes), notifies the
  operator channel, dedups to one pending review per signature, and reports
  ``disabled`` / ``no_target`` / ``ok`` honestly.
- ``reconcile_phases.apply_calibration_guardrail`` calls the guard on
  calibration drift, and a guard failure never breaks the reconcile loop.
"""

import dataclasses
import time
from unittest.mock import MagicMock

import pytest

from predictive_agent import reconcile_phases as phases
from predictive_agent.actions.operator_rollback import OperatorRollbackAction
from predictive_agent.remediator import (
    RemediationManager,
    RemediationOutcome,
)
from predictive_agent.self_rollback import SelfRollbackGuard, rollback_enabled

# ─── Test doubles ───────────────────────────────────────────────────────────


class RecordingNotifier:
    """Minimal notifier double: records every notify() call."""

    def __init__(self):
        self.calls = []

    def notify(self, **kwargs):
        self.calls.append(kwargs)
        return True, True

    @property
    def review_calls(self):
        return [c for c in self.calls if c.get("alert_type") == "review_required"]


class ExplodingNotifier:
    """Notifier whose channel is down: notify() raises."""

    def notify(self, **kwargs):
        raise RuntimeError("webhook unreachable")


class FakeClock:
    """Injectable monotonic clock (advance(t) moves it forward)."""

    def __init__(self, now: float = 1000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


IMAGE = "registry.example/predictive-agent:v4.2.0-nix"
OPERATOR = "openedusuite-predictive-agent"
NAMESPACE = "openedusuite"
SIGNATURE = f"{NAMESPACE}/{OPERATOR}/operator_rollback"


@pytest.fixture(autouse=True)
def _armed_env(monkeypatch):
    """Arm the guard with an operator-declared last-good image."""
    monkeypatch.setenv("OPERATOR_ROLLBACK_ENABLED", "1")
    monkeypatch.setenv("OPERATOR_LAST_GOOD_IMAGE", IMAGE)
    monkeypatch.setenv("OPERATOR_NAME", OPERATOR)
    monkeypatch.setenv("OPERATOR_NAMESPACE", NAMESPACE)
    yield


@pytest.fixture(autouse=True)
def _reset_guard():
    """Drop the module-level guard between tests (reconcile wiring)."""
    phases.reset_self_rollback()
    yield
    phases.reset_self_rollback()


def _manager(review_tier="destructive", notifier=None, **kwargs):
    rem = RemediationManager(
        dry_run=True, risk_threshold=0.1, review_tier=review_tier,
        notifier=notifier, **kwargs,
    )
    return rem


def _guard(rem, notifier=None, clock=None, **kwargs):
    return SelfRollbackGuard(
        rem, notifier=notifier,
        cooldown_s=kwargs.pop("cooldown_s", 3600.0),
        clock=clock or time.monotonic, **kwargs,
    )


def _build_ctx(**over):
    """Build a ReconcileContext; unspecified components/hooks are MagicMocks."""
    kwargs = {}
    for f in dataclasses.fields(phases.ReconcileContext):
        kwargs[f.name] = over.pop(f.name) if f.name in over else MagicMock()
    assert not over, f"unknown ReconcileContext fields: {sorted(over)}"
    return phases.ReconcileContext(**kwargs)


# ─── (a) drift queues a review — never executes ────────────────────────────


def test_drift_queues_review_and_never_executes():
    notifier = RecordingNotifier()
    rem = _manager(notifier=notifier)
    guard = _guard(rem)

    result = guard.check(degraded=True)

    assert result["status"] == "review_required"
    assert result["reason"] == "calibration_drift"
    assert result["target_image"] == IMAGE
    assert result["signature"] == SIGNATURE
    rid = result["review_id"]
    assert rid and rid.startswith("rev-")
    assert rem.reviews_deferred == 1

    item = rem.review_queue[rid]
    assert item["signature"] == SIGNATURE
    assert item["action"] == "operator_rollback"
    assert item["status"] == "pending"
    assert item["namespace"] == NAMESPACE
    assert item["target"] == OPERATOR
    assert item["tier"] == "destructive"

    # the operator channel was round-tripped (manager notifier wired)
    assert len(notifier.review_calls) == 1
    assert notifier.review_calls[0]["action_taken"] == "operator_rollback"
    assert notifier.review_calls[0]["pod_name"] == f"{NAMESPACE}/{OPERATOR}"

    # review-gated: nothing was executed — only the deferral hit the audit trail
    executed = [r for r in rem.audit_trail if r.outcome != RemediationOutcome.REVIEW_REQUIRED.value]
    assert executed == []
    assert [r.outcome for r in rem.audit_trail] == ["review_required"]
    assert rem.interventions_executed == 0


def test_guard_notifies_when_manager_has_no_notifier():
    notifier = RecordingNotifier()
    rem = _manager(notifier=None)
    guard = _guard(rem, notifier=notifier)

    result = guard.check(degraded=True)

    assert result["status"] == "review_required"
    assert len(notifier.review_calls) == 1
    call = notifier.review_calls[0]
    assert call["alert_type"] == "review_required"
    assert call["action_taken"] == "operator_rollback"
    assert result["review_id"] in call["details"]


def test_no_duplicate_alert_when_manager_notifies():
    notifier = RecordingNotifier()
    rem = _manager(notifier=notifier)
    guard = _guard(rem, notifier=notifier)

    guard.check(degraded=True)

    # one channel, one alert — the manager owns the round-trip
    assert len(notifier.review_calls) == 1


def test_raising_notifier_never_breaks_the_guard():
    rem = _manager(notifier=None)
    guard = _guard(rem, notifier=ExplodingNotifier())

    result = guard.check(degraded=True)

    assert result["status"] == "review_required"
    assert rem.reviews_deferred == 1


# ─── (b) idempotency: one pending review per signature ─────────────────────


def test_repeated_check_within_cooldown_reuses_pending_review():
    rem = _manager()
    guard = _guard(rem, cooldown_s=3600.0)

    first = guard.check(degraded=True)
    second = guard.check(degraded=True)
    third = guard.check(degraded=True)

    assert first["review_id"] == second["review_id"] == third["review_id"]
    assert second["status"] == "review_required"
    assert second["deduped"] is True
    assert rem.reviews_deferred == 1
    assert len(rem.review_queue) == 1


def test_new_review_after_cooldown_when_previous_resolved():
    clock = FakeClock()
    rem = _manager()
    guard = _guard(rem, cooldown_s=100.0, clock=clock)

    first = guard.check(degraded=True)
    rid = first["review_id"]

    # the review was resolved (approved + rolled back / rejected) → no longer
    # pending, but the cooldown still holds so the guard does not immediately
    # re-file the same rollback.
    rem.review_queue[rid]["status"] = "executed"
    assert guard.check(degraded=True)["status"] == "cooldown"

    clock.advance(200.0)
    third = guard.check(degraded=True)
    assert third["status"] == "review_required"
    assert third["review_id"] != rid
    assert rem.reviews_deferred == 2


def test_recovery_re_arms_the_cooldown():
    rem = _manager()
    guard = _guard(rem, cooldown_s=3600.0)

    rid = guard.check(degraded=True)["review_id"]
    rem.review_queue[rid]["status"] = "executed"

    assert guard.check(degraded=False)["status"] == "ok"
    again = guard.check(degraded=True)

    assert again["status"] == "review_required"
    assert again["review_id"] != rid
    assert rem.reviews_deferred == 2


def test_check_never_raises_when_gate_explodes():
    rem = _manager()
    rem._gate_reviews = MagicMock(side_effect=RuntimeError("gate boom"))
    guard = _guard(rem)

    result = guard.check(degraded=True)

    assert result["status"] == "error"
    assert "gate boom" in result["reason"]


def test_check_never_raises_with_broken_manager():
    class BrokenManager:
        review_queue = None  # not a dict → scan must not blow up

        def _gate_reviews(self, *a, **k):
            return "deferred"

    guard = SelfRollbackGuard(BrokenManager())
    result = guard.check(degraded=True)
    assert result["status"] in ("review_required", "not_queued", "error")


# ─── (c) honest statuses ───────────────────────────────────────────────────


def test_healthy_operator_is_ok_and_queues_nothing():
    notifier = RecordingNotifier()
    rem = _manager(notifier=notifier)
    guard = _guard(rem, notifier=notifier)

    result = guard.check(degraded=False)

    assert result["status"] == "ok"
    assert rem.reviews_deferred == 0
    assert rem.review_queue == {}
    assert notifier.calls == []


def test_env_off_reports_disabled(monkeypatch):
    monkeypatch.delenv("OPERATOR_ROLLBACK_ENABLED", raising=False)
    rem = _manager()
    guard = _guard(rem)

    result = guard.check(degraded=True)

    assert result["status"] == "disabled"
    assert rem.reviews_deferred == 0
    assert rollback_enabled() is False


def test_env_off_is_picked_up_live(monkeypatch):
    rem = _manager()
    guard = _guard(rem)
    assert guard.check(degraded=True)["status"] == "review_required"

    monkeypatch.setenv("OPERATOR_ROLLBACK_ENABLED", "false")
    assert guard.check(degraded=True)["status"] == "disabled"


def test_missing_last_good_image_reports_no_target(monkeypatch):
    monkeypatch.setenv("OPERATOR_LAST_GOOD_IMAGE", "")
    rem = _manager()
    guard = _guard(rem)

    result = guard.check(degraded=True)

    assert result["status"] == "no_target"
    assert result["target_image"] == ""
    assert rem.reviews_deferred == 0


def test_gate_disabled_does_not_queue_and_does_not_execute():
    rem = _manager(review_tier="none")
    guard = _guard(rem)

    result = guard.check(degraded=True)

    assert result["status"] == "not_queued"
    assert result["review_id"] is None
    assert rem.review_queue == {}
    assert rem.audit_trail == []


def test_status_introspection():
    clock = FakeClock()
    rem = _manager()
    guard = _guard(rem, clock=clock, cooldown_s=60.0)

    before = guard.status()
    assert before["enabled"] is True
    assert before["last_good_image"] == IMAGE
    assert before["signature"] == SIGNATURE
    assert before["pending_review_id"] is None
    assert before["last_status"] is None

    rid = guard.check(degraded=True)["review_id"]
    clock.advance(5.0)
    after = guard.status()
    assert after["pending_review_id"] == rid
    assert after["last_status"] == "review_required"
    assert after["last_check_age_s"] == 5.0
    assert after["checks"] == 1


def test_status_never_raises():
    guard = _guard(_manager())
    guard.check(degraded=True)  # sets last_check so status() needs the clock
    guard._clock = MagicMock(side_effect=RuntimeError("clock boom"))
    assert "error" in guard.status()


# ─── (d) OperatorRollbackAction ─────────────────────────────────────────────


class _FakeCompleted:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _patch_kubectl(monkeypatch, calls, responses=None):
    """Patch subprocess.run in the action module, recording every argv."""

    def fake_run(cmd, capture_output=True, text=True, timeout=None):
        calls.append(list(cmd))
        if responses:
            return responses(cmd)
        return _FakeCompleted(0, "image updated", "")

    monkeypatch.setattr(
        "predictive_agent.actions.operator_rollback.subprocess.run", fake_run
    )


def _action(**kwargs):
    return OperatorRollbackAction(
        enabled=True, last_good_image=IMAGE, deployment=OPERATOR,
        namespace=NAMESPACE, kubectl_timeout=5.0, **kwargs
    )


def test_action_class_contract():
    action = OperatorRollbackAction()
    assert action.name == "operator_rollback"
    assert action.risk_tier == "destructive"
    assert action.idempotent is True
    assert action.reversible is False


def test_action_defaults_come_from_env_and_config():
    action = OperatorRollbackAction()
    assert action.enabled is True
    assert action.last_good_image == IMAGE
    assert action.deployment == OPERATOR
    assert action.namespace == NAMESPACE


def test_should_execute_requires_enabled_and_target(monkeypatch):
    monkeypatch.setenv("OPERATOR_ROLLBACK_ENABLED", "false")
    assert OperatorRollbackAction().should_execute(None, None, 1.0) is False

    monkeypatch.setenv("OPERATOR_ROLLBACK_ENABLED", "1")
    assert OperatorRollbackAction().should_execute(None, None, 1.0) is True

    monkeypatch.setenv("OPERATOR_LAST_GOOD_IMAGE", "")
    assert OperatorRollbackAction().should_execute(None, None, 1.0) is False


def test_execute_dry_run_sets_image(monkeypatch):
    calls = []
    _patch_kubectl(
        monkeypatch, calls,
        responses=lambda cmd: _FakeCompleted(
            0, "operator" if "jsonpath={.spec.template.spec.containers[0].name}" in cmd[-1]
            else IMAGE, "",
        ),
    )
    action = _action()
    ctx = MagicMock(namespace=NAMESPACE, dry_run=True)

    result = action.execute(OPERATOR, ctx)

    assert result.action == "operator_rollback"
    assert result.dry_run is True
    assert result.success is True
    assert "kubectl set image" in result.command
    assert f"deployment/{OPERATOR}" in result.command
    assert f"operator={IMAGE}" in result.command
    assert "-n " + NAMESPACE in result.command
    assert "--dry-run=client" in result.command
    assert result.desired_state["new_image"] == IMAGE
    assert result.desired_state["prev_image"] == IMAGE
    assert result.desired_state["container"] == "operator"
    # the dry-run flag reached kubectl itself, not just the audit string
    assert calls[-1][-1] == "--dry-run=client"


def test_execute_live_run_has_no_dry_run_flag(monkeypatch):
    calls = []
    _patch_kubectl(monkeypatch, calls)
    action = _action()
    result = action.execute(OPERATOR, MagicMock(namespace=NAMESPACE, dry_run=False))

    assert result.success is True
    assert result.dry_run is False
    assert "--dry-run" not in result.command
    assert "--dry-run" not in calls[-1]


def test_execute_resolves_container_from_deployment(monkeypatch):
    calls = []

    def responses(cmd):
        if cmd[-1].endswith("containers[0].name}"):
            return _FakeCompleted(0, "operator-sidecar", "")
        return _FakeCompleted(0, "image updated", "")

    _patch_kubectl(monkeypatch, calls, responses=responses)
    result = _action().execute(OPERATOR, MagicMock(namespace=NAMESPACE, dry_run=True))
    assert "operator-sidecar=" + IMAGE in result.command
    assert result.desired_state["container"] == "operator-sidecar"


def test_execute_falls_back_to_default_container(monkeypatch):
    calls = []
    _patch_kubectl(
        monkeypatch, calls,
        responses=lambda cmd: _FakeCompleted(1, "", "kubectl: not found")
        if "jsonpath" in cmd[-1] else _FakeCompleted(0, "image updated", ""),
    )
    result = _action().execute(OPERATOR, MagicMock(namespace=NAMESPACE, dry_run=True))
    assert f"operator={IMAGE}" in result.command


def test_execute_disabled_refuses_without_kubectl(monkeypatch):
    calls = []
    _patch_kubectl(monkeypatch, calls)
    action = OperatorRollbackAction(
        enabled=False, last_good_image=IMAGE, deployment=OPERATOR,
        namespace=NAMESPACE, kubectl_timeout=5.0,
    )
    result = action.execute(OPERATOR, MagicMock(namespace=NAMESPACE, dry_run=True))

    assert result.success is False
    assert "not enabled" in result.message
    assert calls == []


def test_execute_never_invents_an_image(monkeypatch):
    calls = []
    _patch_kubectl(monkeypatch, calls)
    action = OperatorRollbackAction(
        enabled=True, last_good_image="", deployment=OPERATOR,
        namespace=NAMESPACE, kubectl_timeout=5.0,
    )
    result = action.execute(OPERATOR, MagicMock(namespace=NAMESPACE, dry_run=True))

    assert result.success is False
    assert "OPERATOR_LAST_GOOD_IMAGE" in result.message
    assert result.command == ""
    assert calls == []  # no kubectl call without a declared target image


def test_execute_reports_kubectl_failure(monkeypatch):
    _patch_kubectl(
        monkeypatch, [],
        responses=lambda cmd: _FakeCompleted(1, "", "error: unable to set image"),
    )
    result = _action().execute(OPERATOR, MagicMock(namespace=NAMESPACE, dry_run=False))
    assert result.success is False
    assert "unable to set image" in result.message
    assert result.get_outcome() == RemediationOutcome.FAILED.value


def test_execute_survives_kubectl_absent(monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("kubectl")

    monkeypatch.setattr(
        "predictive_agent.actions.operator_rollback.subprocess.run", boom
    )
    result = _action().execute(OPERATOR, MagicMock(namespace=NAMESPACE, dry_run=True))
    assert result.success is False
    assert "kubectl" in result.message


# ─── (e) reconcile wiring: calibration drift → guard ───────────────────────


def _drift_ctx(rem, notifier=None):
    monitor = MagicMock()
    monitor.drift_detected.return_value = True
    monitor.brier.return_value = 0.4
    monitor.over_rate.return_value = 0.8
    monitor.status.return_value = "drift"
    rem.calibration_monitor = monitor
    rem.degraded = False
    return _build_ctx(remediation_manager=rem, notifier=notifier or MagicMock())


def test_calibration_drift_queues_operator_rollback():
    rem = _manager()
    ctx = _drift_ctx(rem)

    phases.apply_calibration_guardrail(ctx)

    assert rem.degraded is True
    assert rem.reviews_deferred == 1
    assert phases.self_rollback_status()["last_status"] == "review_required"
    pending = rem.list_reviews()
    assert len(pending) == 1
    assert pending[0]["signature"] == SIGNATURE


def test_calibration_drift_guard_disabled_is_a_noop(monkeypatch):
    monkeypatch.delenv("OPERATOR_ROLLBACK_ENABLED", raising=False)
    rem = _manager()
    ctx = _drift_ctx(rem, notifier=MagicMock())

    phases.apply_calibration_guardrail(ctx)

    assert rem.degraded is True
    assert rem.reviews_deferred == 0
    assert rem.review_queue == {}
    # the existing calibration_drift notification is untouched
    drift_calls = [c for c in ctx.notifier.notify.call_args_list
                   if c.kwargs.get("alert_type") == "calibration_drift"]
    assert len(drift_calls) == 1


def test_calibration_drift_keeps_existing_notification_and_decay():
    rem = _manager()
    ctx = _drift_ctx(rem)

    phases.apply_calibration_guardrail(ctx)

    drift_calls = [c for c in ctx.notifier.notify.call_args_list
                   if c.kwargs.get("alert_type") == "calibration_drift"]
    assert len(drift_calls) == 1
    assert drift_calls[0].kwargs["action_taken"] in ("rollback-to-reactive", "monitor-only")


def test_guard_failure_never_breaks_reconcile(caplog):
    rem = _manager()
    ctx = _drift_ctx(rem)
    phases._get_self_rollback_guard(ctx)  # build it, then break it
    phases._self_rollback_guard.check = MagicMock(side_effect=RuntimeError("guard boom"))

    with caplog.at_level("WARNING"):
        phases.apply_calibration_guardrail(ctx)  # must not raise

    assert rem.degraded is True  # the reactive fallback still applied
    assert "guard" in caplog.text.lower()


def test_no_drift_does_not_call_the_guard():
    rem = _manager()
    monitor = MagicMock()
    monitor.drift_detected.return_value = False
    monitor.status.return_value = "ok"
    rem.calibration_monitor = monitor
    rem.degraded = False
    ctx = _build_ctx(remediation_manager=rem, notifier=MagicMock())

    phases.apply_calibration_guardrail(ctx)

    assert rem.reviews_deferred == 0
    assert phases._self_rollback_guard is None
    assert phases.self_rollback_status()["status"] == "uninitialized"


def test_no_monitor_still_short_circuits():
    rem = _manager()
    rem.calibration_monitor = None
    ctx = _build_ctx(remediation_manager=rem, notifier=MagicMock())
    phases.apply_calibration_guardrail(ctx)
    assert rem.reviews_deferred == 0


def test_guard_is_rebuilt_for_a_new_manager():
    first, second = _manager(), _manager()
    ctx = _build_ctx(remediation_manager=first, notifier=None)
    assert phases._get_self_rollback_guard(ctx).manager is first
    ctx2 = _build_ctx(remediation_manager=second, notifier=None)
    assert phases._get_self_rollback_guard(ctx2).manager is second
