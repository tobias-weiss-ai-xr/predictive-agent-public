"""R2-T1: blast-radius-aware remediation policy (fleet-impact review gate).

A remediation action on a pod whose knowledge-graph blast radius exceeds
``REMEDIATION_BLAST_RADIUS_MAX`` must never execute unattended: it is deferred
for human review exactly like the P6 tier gate (queued in the review queue,
counted in ``reviews_deferred``, and round-tripped to the operator channel so
approval is a single ``POST /review`` away).

The fleet limit is an *independent* policy:
- it gates even when the action's tier is below REMEDIATION_REVIEW_TIER, and
- it gates even when REMEDIATION_REVIEW_TIER=none.

A review already pending for the same signature is never queued twice, so
repeated reconcile cycles do not grow ``reviews_deferred``. Both executable
paths (reactive ``evaluate`` and planner ``_apply_named_action``) honour the
same gate.
"""
import json

import pytest

from predictive_agent import config
from predictive_agent.remediator import (
    RemediationAction,
    RemediationManager,
    RemediationOutcome,
    RemediationResult,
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


class FakePrediction:
    def __init__(self, blast_radius=0):
        self.blast_radius = blast_radius


def _manager(actions, review_tier="destructive", notifier=None):
    rem = RemediationManager(
        dry_run=True, risk_threshold=0.1, review_tier=review_tier, notifier=notifier
    )
    for a in actions:
        rem.register_action(a)
    return rem


@pytest.fixture(autouse=True)
def _blast_config(monkeypatch):
    """Default: fleet-impact gate armed with a cap of 10."""
    monkeypatch.setattr(config, "REMEDIATION_BLAST_RADIUS_MAX", 10)
    monkeypatch.setattr(config, "REMEDIATION_BLAST_RADIUS_REVIEW_HELD", True)


# ─── (a) over-limit blast radius defers + notifies, never executes ────────

class TestBlastRadiusGateDefers:
    def test_exceeding_blast_radius_defers_destructive_action(self):
        """blast_radius > max with a destructive action -> review_required."""
        notifier = RecordingNotifier()
        action = FakeAction("node_cordon", "destructive")
        rem = _manager([action], review_tier="destructive", notifier=notifier)

        results = rem.evaluate(FakePod(), FakePrediction(blast_radius=25), risk_score=0.95)

        # deferred, never executed
        assert action.executed == 0
        assert len(results) == 1
        assert results[0].outcome == RemediationOutcome.REVIEW_REQUIRED.value
        assert rem.reviews_deferred > 0

        # the review item carries the offending blast radius
        pending = rem.list_reviews()
        assert len(pending) == 1
        assert pending[0]["blast_radius"] == 25
        assert pending[0]["reason"] == "blast_radius_exceeded"
        assert pending[0]["signature"] == "default/pod-1/node_cordon"

        # the deferral reached the alert channel with the blast details
        assert len(notifier.review_calls) == 1
        call = notifier.review_calls[0]
        assert call["alert_type"] == "review_required"
        details = json.loads(call["details"])
        assert details["review_id"] == pending[0]["id"]
        assert details["signature"] == "default/pod-1/node_cordon"
        assert details["blast_radius"] == 25
        assert details["max"] == 10
        assert f"POST /review id={pending[0]['id']}" in details["approve"]

    def test_fleet_limit_is_independent_of_review_tier_none(self):
        """Gates even when REMEDIATION_REVIEW_TIER=none (independent policy)."""
        action = FakeAction("node_cordon", "destructive")
        rem = _manager([action], review_tier="none")

        results = rem.evaluate(FakePod(), FakePrediction(blast_radius=25), risk_score=0.95)

        assert action.executed == 0
        assert results[0].outcome == RemediationOutcome.REVIEW_REQUIRED.value
        assert rem.reviews_deferred == 1

    def test_fleet_limit_gates_below_review_tier(self):
        """Gates a safe action when the tier gate would let it through."""
        action = FakeAction("container_restart", "safe")
        rem = _manager([action], review_tier="destructive")

        results = rem.evaluate(FakePod(), FakePrediction(blast_radius=25), risk_score=0.9)

        assert action.executed == 0
        assert results[0].outcome == RemediationOutcome.REVIEW_REQUIRED.value
        assert rem.reviews_deferred == 1

    def test_planner_path_defers_too(self):
        """_apply_named_action honours the same blast-radius gate."""
        action = FakeAction("node_cordon", "destructive")
        rem = _manager([action], review_tier="none")

        result = rem._apply_named_action(
            "node_cordon", "pod-1", FakePod(), FakePrediction(blast_radius=25),
            risk_score=0.95, namespace="default", node_name="node-1",
        )

        assert action.executed == 0
        assert result is not None
        assert result.outcome == RemediationOutcome.REVIEW_REQUIRED.value
        item = rem.review_queue["rev-1"]
        assert item["blast_radius"] == 25
        assert item["reason"] == "blast_radius_exceeded"


# ─── (b) within-limit / disabled: normal path unchanged ───────────────────

class TestBlastRadiusGateDoesNotInterfere:
    def test_below_limit_delegates_to_tier_path(self):
        """blast_radius <= max: blast gate stays quiet; tier path still gates."""
        notifier = RecordingNotifier()
        action = FakeAction("node_cordon", "destructive")
        rem = _manager([action], review_tier="moderate", notifier=notifier)

        results = rem.evaluate(FakePod(), FakePrediction(blast_radius=5), risk_score=0.95)

        # deferred by the TIER gate (destructive >= moderate), not the blast gate
        assert action.executed == 0
        assert results[0].outcome == RemediationOutcome.REVIEW_REQUIRED.value
        pending = rem.list_reviews()
        assert len(pending) == 1
        assert "blast_radius" not in pending[0]
        assert "reason" not in pending[0]  # tier items keep the original shape

    def test_below_limit_and_below_tier_executes(self):
        """blast_radius <= max + safe action under a destructive gate -> runs."""
        action = FakeAction("container_restart", "safe")
        rem = _manager([action], review_tier="destructive")

        results = rem.evaluate(FakePod(), FakePrediction(blast_radius=5), risk_score=0.9)

        assert action.executed == 1
        assert rem.reviews_deferred == 0
        assert results[0].success is True

    def test_disabled_max_zero_never_defers(self, monkeypatch):
        """REMEDIATION_BLAST_RADIUS_MAX=0 disables the fleet-impact gate."""
        monkeypatch.setattr(config, "REMEDIATION_BLAST_RADIUS_MAX", 0)
        action = FakeAction("node_cordon", "destructive")
        rem = _manager([action], review_tier="none")
        results = rem.evaluate(
            FakePod(), FakePrediction(blast_radius=25), risk_score=0.95
        )
        assert action.executed == 1
        assert rem.reviews_deferred == 0
        assert results[0].success is True

    def test_review_held_false_logs_and_proceeds(self, monkeypatch):
        """Emergency kill switch: held=False lets over-limit actions proceed."""
        monkeypatch.setattr(config, "REMEDIATION_BLAST_RADIUS_REVIEW_HELD", False)
        action = FakeAction("node_cordon", "destructive")
        rem = _manager([action], review_tier="none")
        results = rem.evaluate(
            FakePod(), FakePrediction(blast_radius=25), risk_score=0.95
        )
        assert action.executed == 1
        assert rem.reviews_deferred == 0
        assert results[0].success is True


# ─── (c) duplicate pending review is not queued twice ─────────────────────

class TestNoDuplicatePendingReview:
    def test_second_cycle_does_not_grow_reviews_deferred(self):
        notifier = RecordingNotifier()
        action = FakeAction("node_cordon", "destructive")
        rem = _manager([action], review_tier="destructive", notifier=notifier)
        pod = FakePod()
        prediction = FakePrediction(blast_radius=25)

        first = rem.evaluate(pod, prediction, risk_score=0.95)
        assert action.executed == 0
        assert rem.reviews_deferred == 1
        assert len(rem.list_reviews()) == 1

        # second reconcile: same signature still pending -> defer, no duplicate
        second = rem.evaluate(pod, prediction, risk_score=0.95)
        assert action.executed == 0
        assert rem.reviews_deferred == 1  # did not grow
        assert len(rem.list_reviews()) == 1
        assert first[0].outcome == RemediationOutcome.REVIEW_REQUIRED.value
        assert second[0].outcome == RemediationOutcome.REVIEW_REQUIRED.value

        # and the operator was notified only once (no alert spam)
        assert len(notifier.review_calls) == 1

    def test_approved_sig_proceeds_after_approval(self):
        """Once approved and valid, the blast-limited action may execute."""
        action = FakeAction("node_cordon", "destructive")
        rem = _manager([action], review_tier="destructive")
        pod = FakePod()
        prediction = FakePrediction(blast_radius=25)

        rem.evaluate(pod, prediction, risk_score=0.95)
        rid = rem.list_reviews()[0]["id"]
        assert rem.approve_review(review_id=rid)["released"] == 1

        results = rem.evaluate(pod, prediction, risk_score=0.95)
        assert action.executed == 1
        assert results[0].success is True
