"""R1-T4: review-deferral Matrix round-trip + destructive-tier startup guard.

Closes the operational loop of bounded autonomy (P6):
- A deferred destructive/moderate action is pushed to the operator channel
  (``alert_type="review_required"``) with the review id and signature in the
  alert details, so an operator can approve straight from the alert channel.
- The gate itself is unaffected by the notifier: ``notifier=None`` (the
  default) and a raising notifier both still defer + log — a notify failure
  must never break the gate.
- Approval semantics are unchanged: a deferred rid can be approved by id.
- Startup guard: an operator must never silently boot with destructive
  remediation armed, the review gate disabled and dry-run off
  (``config.safety_warnings()``).
"""
import json
import logging
import time

import pytest

from predictive_agent import config
from predictive_agent.remediator import (
    RemediationAction,
    RemediationManager,
    RemediationOutcome,
    RemediationResult,
    create_remediation_manager_from_config,
)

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


class FakeAction(RemediationAction):
    def __init__(self, name="node_cordon", risk_tier="destructive", eligible=True):
        self.name = name
        self.risk_tier = risk_tier
        self._eligible = eligible
        self.executed = 0

    def should_execute(self, pod_state, prediction, risk_score):
        return self._eligible

    def execute(self, target, context):
        self.executed += 1
        return RemediationResult(
            action=self.name, target=target, success=True,
            dry_run=context.dry_run, message="ok",
        )


class FakePod:
    def __init__(self, name="pod-1", namespace="default", node="node-1"):
        self.name = name
        self.namespace = namespace
        self.node_name = node
        self.state = "CRITICAL"
        self.cpu_trend = 0.5
        self.memory_trend = 0.5


def _manager(actions, review_tier="moderate", notifier=None):
    rem = RemediationManager(
        dry_run=True, risk_threshold=0.1, review_tier=review_tier, notifier=notifier
    )
    for a in actions:
        rem.register_action(a)
    return rem


# ─── (a) deferral is round-tripped to the operator channel ────────────────

class TestReviewNotification:
    @pytest.mark.parametrize("review_tier", ["moderate", "destructive"])
    def test_deferral_notifies_operator_channel(self, review_tier):
        notifier = RecordingNotifier()
        action = FakeAction("node_cordon", "destructive")
        rem = _manager([action], review_tier=review_tier, notifier=notifier)

        results = rem.evaluate(FakePod(), None, risk_score=0.95)

        # the action was deferred, never executed
        assert action.executed == 0
        assert results[0].outcome == RemediationOutcome.REVIEW_REQUIRED.value
        assert rem.reviews_deferred > 0
        pending = rem.list_reviews()
        assert len(pending) == 1
        rid = pending[0]["id"]

        # and the deferral reached the alert channel
        assert len(notifier.review_calls) == 1
        call = notifier.review_calls[0]
        assert call["alert_type"] == "review_required"
        assert call["action_taken"] == "node_cordon"
        assert call["pod_name"] == "default/pod-1"
        assert call["risk_score"] == 0.95

        details = json.loads(call["details"])
        assert details["review_id"] == rid
        assert details["signature"] == "default/pod-1/node_cordon"
        assert details["tier"] == "destructive"
        assert details["risk_score"] == 0.95
        assert f"POST /review id={rid}" in details["approve"]

    def test_moderate_action_notifies_under_moderate_gate(self):
        notifier = RecordingNotifier()
        action = FakeAction("scale", "moderate")
        rem = _manager([action], review_tier="moderate", notifier=notifier)
        rem.evaluate(FakePod(), None, risk_score=0.9)
        assert len(notifier.review_calls) == 1
        details = json.loads(notifier.review_calls[0]["details"])
        assert details["signature"] == "default/pod-1/scale"

    def test_below_gate_never_notifies(self):
        notifier = RecordingNotifier()
        action = FakeAction("container_restart", "safe")
        rem = _manager([action], review_tier="destructive", notifier=notifier)
        rem.evaluate(FakePod(), None, risk_score=0.9)
        assert notifier.review_calls == []
        assert rem.reviews_deferred == 0


# ─── (b) notifier=None keeps the gate local-only ──────────────────────────

class TestNoNotifier:
    def test_gate_defers_and_logs_without_notifier(self, caplog):
        action = FakeAction("node_cordon", "destructive")
        rem = _manager([action], review_tier="moderate")
        assert rem.notifier is None

        with caplog.at_level(logging.WARNING):
            results = rem.evaluate(FakePod(), None, risk_score=0.95)

        assert action.executed == 0
        assert results[0].outcome == RemediationOutcome.REVIEW_REQUIRED.value
        assert rem.reviews_deferred == 1
        assert len(rem.list_reviews()) == 1
        assert any("review_required" in r.message for r in caplog.records)

    def test_default_constructor_wires_no_notifier(self):
        assert RemediationManager().notifier is None

    def test_notify_failure_never_breaks_the_gate(self, caplog):
        action = FakeAction("node_cordon", "destructive")
        rem = _manager([action], review_tier="moderate", notifier=ExplodingNotifier())

        with caplog.at_level(logging.WARNING):
            results = rem.evaluate(FakePod(), None, risk_score=0.95)

        assert action.executed == 0
        assert results[0].outcome == RemediationOutcome.REVIEW_REQUIRED.value
        assert rem.reviews_deferred == 1
        assert len(rem.list_reviews()) == 1
        assert any("could not notify" in r.message for r in caplog.records)


# ─── (c) startup guard: destructive armed + review off + dry-run off ──────

class TestSafetyWarnings:
    @pytest.fixture(autouse=True)
    def _baseline(self, monkeypatch):
        """Isolate the guard from the ambient environment."""
        monkeypatch.setattr(config, "NODE_GC_ENABLED", False)
        monkeypatch.setattr(config, "FIX_IMAGE_ENABLED", False)
        monkeypatch.setattr(config, "REMEDIATION_ENABLED", "false")
        monkeypatch.setattr(config, "REMEDIATION_REVIEW_TIER", "none")
        monkeypatch.setattr(config, "REMEDIATION_DRY_RUN", "true")

    def test_destructive_armed_without_review_warns(self, monkeypatch):
        monkeypatch.setattr(config, "NODE_GC_ENABLED", True)
        monkeypatch.setattr(config, "REMEDIATION_DRY_RUN", "false")
        warnings = config.safety_warnings()
        assert len(warnings) == 1
        assert "node_gc" in warnings[0]
        assert "REMEDIATION_REVIEW_TIER=none" in warnings[0]
        assert "without human approval" in warnings[0]

    def test_dry_run_on_silences_the_warning(self, monkeypatch):
        monkeypatch.setattr(config, "NODE_GC_ENABLED", True)
        monkeypatch.setattr(config, "REMEDIATION_DRY_RUN", "true")
        assert config.safety_warnings() == []

    def test_review_tier_armed_silences_the_warning(self, monkeypatch):
        monkeypatch.setattr(config, "NODE_GC_ENABLED", True)
        monkeypatch.setattr(config, "REMEDIATION_DRY_RUN", "false")
        monkeypatch.setattr(config, "REMEDIATION_REVIEW_TIER", "moderate")
        assert config.safety_warnings() == []

    def test_nothing_destructive_armed_is_quiet(self, monkeypatch):
        monkeypatch.setattr(config, "REMEDIATION_DRY_RUN", "false")
        assert config.safety_warnings() == []

    def test_every_destructive_flag_is_covered(self, monkeypatch):
        monkeypatch.setattr(config, "REMEDIATION_DRY_RUN", "false")
        for action_name in ("node_gc", "fix_image", "node_cordon"):
            for name, _flag in config.DESTRUCTIVE_ACTIONS:
                monkeypatch.setattr(config, _flag, name == action_name)
            warnings = config.safety_warnings()
            assert len(warnings) == 1, action_name
            assert action_name in warnings[0]

    def test_explicit_overrides_beat_config(self, monkeypatch):
        monkeypatch.setattr(config, "NODE_GC_ENABLED", True)
        assert config.safety_warnings(review_tier="moderate", dry_run=False) == []
        assert config.safety_warnings(review_tier="none", dry_run=True) == []
        assert len(config.safety_warnings(review_tier="none", dry_run=False)) == 1

    def test_manager_logs_the_guard_on_boot(self, monkeypatch, caplog):
        monkeypatch.setattr(config, "NODE_GC_ENABLED", True)
        with caplog.at_level(logging.WARNING):
            RemediationManager(dry_run=False, review_tier="none")
        assert any(
            "REMEDIATION_REVIEW_TIER=none" in r.message for r in caplog.records
        )

    def test_safe_manager_boot_is_quiet(self, monkeypatch, caplog):
        with caplog.at_level(logging.WARNING):
            RemediationManager(dry_run=True, review_tier="moderate")
        assert not any(
            "REMEDIATION_REVIEW_TIER=none" in r.message for r in caplog.records
        )


# ─── (d) approval flow unchanged after the refactor ──────────────────────

class TestApproveRoundTrip:
    def test_approve_by_review_id_releases_the_action(self):
        notifier = RecordingNotifier()
        action = FakeAction("node_cordon", "destructive")
        rem = _manager([action], review_tier="moderate", notifier=notifier)
        rem.evaluate(FakePod(), None, risk_score=0.95)

        rid = rem.list_reviews()[0]["id"]
        approved = rem.approve_review(review_id=rid)
        assert approved == {"signature": "default/pod-1/node_cordon", "released": 1}
        assert rem.list_reviews(include_resolved=True)[0]["status"] == "approved"
        assert rem.list_reviews() == []

        # the alert carried exactly the id the operator approved with
        details = json.loads(notifier.review_calls[0]["details"])
        assert details["review_id"] == rid

        # next reconcile executes
        results = rem.evaluate(FakePod(), None, risk_score=0.95)
        assert action.executed == 1
        assert results[0].success is True

    def test_approval_resolves_the_alert_in_the_channel(self):
        """Round-trip: the firing review alert is closed once approved."""
        notifier = RecordingNotifier()
        action = FakeAction("node_cordon", "destructive")
        rem = _manager([action], review_tier="moderate", notifier=notifier)
        rem.evaluate(FakePod(), None, risk_score=0.95)
        rid = rem.list_reviews()[0]["id"]

        rem.approve_review(review_id=rid)

        assert [c["alert_type"] for c in notifier.review_calls] == [
            "review_required", "review_required",
        ]
        resolved = notifier.review_calls[1]
        assert resolved["status"] == "resolved"
        assert resolved["pod_name"] == "default/pod-1"
        details = json.loads(resolved["details"])
        assert details["review_id"] == rid
        assert details["signature"] == "default/pod-1/node_cordon"
        assert details["released"] == 1

    def test_resolve_failure_never_breaks_the_approval(self):
        action = FakeAction("node_cordon", "destructive")
        rem = _manager([action], review_tier="moderate", notifier=ExplodingNotifier())
        rem.evaluate(FakePod(), None, risk_score=0.95)
        rid = rem.list_reviews()[0]["id"]

        assert rem.approve_review(review_id=rid)["released"] == 1
        assert rem.list_reviews() == []
        rem.evaluate(FakePod(), None, risk_score=0.95)
        assert action.executed == 1

    def test_approve_by_signature_from_the_alert(self):
        notifier = RecordingNotifier()
        action = FakeAction("scale", "moderate")
        rem = _manager([action], review_tier="moderate", notifier=notifier)
        rem.evaluate(FakePod(), None, risk_score=0.9)

        sig = json.loads(notifier.review_calls[0]["details"])["signature"]
        assert rem.approve_review(signature=sig)["released"] == 1
        rem.evaluate(FakePod(), None, risk_score=0.9)
        assert action.executed == 1

    def test_unknown_review_id_still_returns_none(self):
        rem = _manager([], review_tier="moderate", notifier=RecordingNotifier())
        assert rem.approve_review(review_id="rev-999") is None

    def test_approval_expires_after_ttl(self):
        action = FakeAction("node_cordon", "destructive")
        rem = RemediationManager(
            dry_run=True, risk_threshold=0.1, review_tier="moderate",
            review_ttl_s=0.05,
        )
        rem.register_action(action)
        rem.evaluate(FakePod(), None, risk_score=0.95)
        rem.approve_review(signature="default/pod-1/node_cordon")
        time.sleep(0.1)  # approval now older than the TTL
        results = rem.evaluate(FakePod(), None, risk_score=0.95)
        assert action.executed == 0
        assert results[0].outcome == RemediationOutcome.REVIEW_REQUIRED.value


# ─── factory wiring ────────────────────────────────────────────────────────

class TestFactoryWiring:
    def test_factory_passes_the_notifier_through(self):
        notifier = RecordingNotifier()
        rem = create_remediation_manager_from_config(notifier=notifier)
        assert rem.notifier is notifier

    def test_factory_defaults_to_no_notifier(self):
        assert create_remediation_manager_from_config().notifier is None
