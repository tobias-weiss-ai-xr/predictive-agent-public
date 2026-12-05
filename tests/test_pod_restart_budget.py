"""P1 bounded pod_restart: per-deployment budget + verification-gated alerts.

Covers the ``R3-P1T3`` contract:

  * budget: the first delete in a ``(namespace, deployment)`` is allowed, the
    second one in the *same* deployment is held (never a second delete);
  * budget scope: two different deployments each get their own budget, and
    ``POD_RESTART_MAX_PER_DEPLOYMENT`` (default 1, 0 = disabled) configures it;
  * verify-before-alert: nothing is alerted right after the delete — the alert
    is emitted only when the post-action verification pass observes success;
  * durable remediation: a failed verification holds/escalates and never
    re-deletes; only a *verified* recovery (or an operator approval) re-arms
    the budget.

Hermetic: kubectl is mocked (deletes are counted, never executed), no network,
and the remediator clock is a fake monotonic clock.
"""

from types import SimpleNamespace

import pytest

from predictive_agent import config
from predictive_agent import remediator as rem_mod
from predictive_agent.actions.pod_restart import (
    DEFAULT_MAX_PER_DEPLOYMENT,
    POD_RESTART_BUDGET_ENV,
    PodRestartAction,
    max_restarts_per_deployment,
)
from predictive_agent.remediator import (
    RemediationManager,
    RemediationOutcome,
    SafetyPolicy,
)

RISK = 0.9  # above REMEDIATION_RISK_THRESHOLD (0.7)


# ── fixtures & helpers ───────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def budget_env(monkeypatch):
    """Default budget of one restart per deployment for every test."""
    monkeypatch.setenv(POD_RESTART_BUDGET_ENV, "1")
    monkeypatch.setattr(config, "VERIFY_ENABLED", True)
    monkeypatch.setattr(config, "VERIFY_SETTLING_S", 90.0)
    monkeypatch.setattr(config, "VERIFY_MIN_SIGNALS", 2)
    monkeypatch.setattr(config, "VERIFY_HOLD_S", 600.0)
    monkeypatch.setattr(config, "VERIFY_ESCALATE_AFTER", 2)


@pytest.fixture
def clock(monkeypatch):
    """Deterministic monotonic clock for remediator._now."""
    c = {"now": 1_000_000.0}
    monkeypatch.setattr(rem_mod, "_now", lambda: c["now"])
    return c


@pytest.fixture
def deletes(monkeypatch):
    """Count kubectl delete invocations (never runs a real kubectl)."""
    calls: list = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="pod deleted", stderr="")

    monkeypatch.setattr("predictive_agent.actions.pod_restart.subprocess.run", fake_run)
    return calls


def _pod(name="pod-a", deployment="api", namespace="default", **kw) -> SimpleNamespace:
    """A crashing pod: phase Failed + restart_count 10 → should_execute True."""
    base = dict(
        name=name,
        namespace=namespace,
        deployment=deployment,
        node_name="node-1",
        state="CRITICAL",
        phase="Failed",
        restart_count=10,
        memory_pct=92.0,
        cpu_pct=88.0,
        log_errors=12,
        node_pressure=False,
        node_disk_pressure=False,
        replicas=3,
        failing_pods_in_deployment=2,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def _recovered(pod: SimpleNamespace) -> SimpleNamespace:
    """Same pod after a durable recovery (>= VERIFY_MIN_SIGNALS improved)."""
    return SimpleNamespace(
        **{**vars(pod), "state": "DEGRADED", "memory_pct": 40.0, "cpu_pct": 30.0},
    )


def _still_failing(pod: SimpleNamespace) -> SimpleNamespace:
    """Same pod, unchanged (or worse) signals → verification fails."""
    return SimpleNamespace(
        **{**vars(pod), "state": "FAILED", "memory_pct": 97.0, "cpu_pct": 95.0},
    )


def _manager(**kw) -> RemediationManager:
    """Manager with no cooldowns/rate limits so only the budget can hold."""
    mgr = RemediationManager(
        dry_run=True,
        risk_threshold=0.7,
        safety_policy=SafetyPolicy(
            cooldown_seconds=0, max_per_minute=1000, max_per_hour=100_000,
        ),
        **kw,
    )
    mgr.register_action(PodRestartAction())
    return mgr


def _kinds(mgr: RemediationManager) -> list:
    return [a["kind"] for a in mgr.outcome_alerts]


# ── budget: first allowed, second held ───────────────────────────────────────

class TestPerDeploymentBudget:
    def test_first_restart_in_a_deployment_is_allowed(self, deletes):
        mgr = _manager()
        pod = _pod()

        results = mgr.evaluate(pod, None, RISK)

        assert len(deletes) == 1
        assert deletes[0][:3] == ["kubectl", "delete", "pod"]
        assert [r.outcome for r in results] == [RemediationOutcome.ACTED.value]
        assert results[0].success is True
        assert mgr.deployment_budget_usage() == {"default/api/pod_restart": 1}

    def test_second_restart_in_the_same_deployment_is_held(self, deletes, clock):
        mgr = _manager()
        assert mgr.evaluate(_pod("pod-a"), None, RISK)[0].success is True

        # A *different* pod of the same deployment: the per-target dedup window
        # and cooldown cannot help here — only the deployment budget can.
        clock["now"] += 10_000  # beyond REMEDIATION_DEDUP_WINDOW
        results = mgr.evaluate(_pod("pod-b"), None, RISK)

        assert len(deletes) == 1  # no second delete
        assert len(results) == 1
        assert results[0].outcome == RemediationOutcome.HELD.value
        assert results[0].success is False
        assert "budget exhausted" in results[0].message
        assert "default/api" in results[0].message
        assert mgr.deployment_budget_usage() == {"default/api/pod_restart": 1}
        assert mgr.get_stats()["budget_holds"] == 1
        # The hold is audited (never silent) and is not a notification.
        assert mgr.get_remediation_log()[-1]["lifecycle"] == RemediationOutcome.HELD.value
        assert _kinds(mgr) == []

    def test_same_pod_second_attempt_is_held_by_the_budget_too(self, deletes, clock):
        mgr = _manager(dedup_window=0)
        assert mgr.evaluate(_pod("pod-a"), None, RISK)[0].success is True

        clock["now"] += 10_000
        results = mgr.evaluate(_pod("pod-a"), None, RISK)

        assert len(deletes) == 1
        assert results[0].outcome == RemediationOutcome.HELD.value

    def test_two_deployments_each_get_their_own_budget(self, deletes, clock):
        mgr = _manager()
        assert mgr.evaluate(_pod("api-1", deployment="api"), None, RISK)[0].success is True
        assert mgr.evaluate(_pod("wk-1", deployment="workers"), None, RISK)[0].success is True

        clock["now"] += 10_000
        held_api = mgr.evaluate(_pod("api-2", deployment="api"), None, RISK)[0]
        held_wk = mgr.evaluate(_pod("wk-2", deployment="workers"), None, RISK)[0]

        assert len(deletes) == 2  # exactly one per deployment
        assert held_api.outcome == RemediationOutcome.HELD.value
        assert held_wk.outcome == RemediationOutcome.HELD.value
        assert mgr.deployment_budget_usage() == {
            "default/api/pod_restart": 1,
            "default/workers/pod_restart": 1,
        }

    def test_budget_is_scoped_per_namespace(self, deletes):
        mgr = _manager()
        assert mgr.evaluate(_pod("a", deployment="api", namespace="prod"), None, RISK)[0].success
        # Same deployment name in another namespace is a different workload.
        assert mgr.evaluate(_pod("b", deployment="api", namespace="staging"), None, RISK)[0].success
        assert len(deletes) == 2

    def test_unknown_deployment_falls_back_to_the_pod(self, deletes):
        mgr = _manager()
        # R3-P1T1 deployment field unknown (bare pod / Docker runtime): the
        # budget is still bounded, per pod instead of per deployment.
        assert mgr.evaluate(_pod("pod-a", deployment=""), None, RISK)[0].success is True
        assert mgr.evaluate(_pod("pod-b", deployment=""), None, RISK)[0].success is True
        assert mgr.deployment_budget_usage() == {
            "default/pod-a/pod_restart": 1,
            "default/pod-b/pod_restart": 1,
        }
        assert len(deletes) == 2


class TestBudgetConfiguration:
    def test_env_var_configures_the_budget(self, monkeypatch, deletes, clock):
        monkeypatch.setenv(POD_RESTART_BUDGET_ENV, "2")
        mgr = _manager()
        assert mgr.evaluate(_pod("p1"), None, RISK)[0].success is True
        clock["now"] += 10_000
        assert mgr.evaluate(_pod("p2"), None, RISK)[0].success is True
        clock["now"] += 10_000
        held = mgr.evaluate(_pod("p3"), None, RISK)[0]

        assert len(deletes) == 2
        assert held.outcome == RemediationOutcome.HELD.value

    def test_zero_disables_the_budget(self, monkeypatch, deletes, clock):
        monkeypatch.setenv(POD_RESTART_BUDGET_ENV, "0")
        mgr = _manager()
        for i in range(3):
            assert mgr.evaluate(_pod(f"p{i}"), None, RISK)[0].success is True
            clock["now"] += 10_000
        assert len(deletes) == 3
        assert mgr.deployment_budget_usage() == {}

    def test_default_is_one_and_garbage_falls_back_to_it(self, monkeypatch):
        monkeypatch.delenv(POD_RESTART_BUDGET_ENV, raising=False)
        assert max_restarts_per_deployment() == DEFAULT_MAX_PER_DEPLOYMENT == 1
        for raw, expected in (("", 1), ("abc", 1), (" 3 ", 3), ("-2", 0), ("0", 0)):
            monkeypatch.setenv(POD_RESTART_BUDGET_ENV, raw)
            assert max_restarts_per_deployment() == expected

    def test_action_declares_the_budget_from_the_environment(self, monkeypatch):
        monkeypatch.setenv(POD_RESTART_BUDGET_ENV, "4")
        assert PodRestartAction().per_deployment_budget() == 4

    def test_only_pod_restart_is_bounded(self):
        from predictive_agent.actions.container_restart import ContainerRestartAction
        from predictive_agent.actions.scale import DeploymentScaleAction
        from predictive_agent.remediator import RemediationAction, RemediationResult

        class _Unbounded(RemediationAction):
            name = "unbounded"

            def should_execute(self, pod_state, prediction, risk_score: float) -> bool:
                return True

            def execute(self, target: str, context) -> RemediationResult:
                return RemediationResult(
                    action=self.name, target=target, success=True,
                    dry_run=context.dry_run, message="ok",
                )

        assert _Unbounded().per_deployment_budget() == 0
        assert ContainerRestartAction().per_deployment_budget() == 0
        assert DeploymentScaleAction().per_deployment_budget() == 0
        assert PodRestartAction().per_deployment_budget() == 1

    def test_budget_state_is_surfaced_to_operators(self, deletes):
        mgr = _manager()
        mgr.evaluate(_pod("pod-a"), None, RISK)

        state = mgr.get_remediation_state()
        assert state["deployment_budgets"] == {"default/api/pod_restart": 1}
        assert state["budget_holds"] == 0

    def test_reset_rearms_the_budget(self, deletes, clock):
        mgr = _manager()
        mgr.evaluate(_pod("pod-a"), None, RISK)
        clock["now"] += 10_000
        assert mgr.evaluate(_pod("pod-b"), None, RISK)[0].outcome == "held"

        mgr.reset_deployment_budgets()
        assert mgr.deployment_budget_usage() == {}
        assert mgr.evaluate(_pod("pod-c"), None, RISK)[0].success is True
        assert len(deletes) == 2


# ── verify-before-alert ──────────────────────────────────────────────────────

class TestVerifyBeforeAlert:
    def test_no_alert_right_after_the_delete(self, deletes):
        mgr = _manager()
        results = mgr.evaluate(_pod(), None, RISK)

        assert _kinds(mgr) == []  # nothing to notify yet
        assert results[0].notify_after_verify is True  # the caller must wait

    def test_verification_success_leads_to_the_alert(self, deletes, clock):
        mgr = _manager()
        pod = _pod()
        mgr.evaluate(pod, None, RISK)
        assert _kinds(mgr) == []

        clock["now"] += config.VERIFY_SETTLING_S + 1
        mgr.verify_remediations(_recovered(pod))

        assert _kinds(mgr) == ["remediation_verified"]
        assert len(deletes) == 1  # verification never deletes
        state = mgr.get_remediation_state()
        assert state["entries"][0]["status"] == "verified"

    def test_not_yet_settled_verification_does_not_alert(self, deletes, clock):
        mgr = _manager()
        pod = _pod()
        mgr.evaluate(pod, None, RISK)

        clock["now"] += config.VERIFY_SETTLING_S - 1
        mgr.verify_remediations(_recovered(pod))

        assert _kinds(mgr) == []
        assert mgr.get_remediation_state()["entries"][0]["status"] == "pending"

    def test_verified_recovery_rearms_the_budget(self, deletes, clock):
        mgr = _manager()
        pod = _pod("pod-a")
        mgr.evaluate(pod, None, RISK)

        clock["now"] += config.VERIFY_SETTLING_S + 1
        mgr.verify_remediations(_recovered(pod))
        assert mgr.deployment_budget_usage() == {}

        # A fresh incident in the same deployment may act again …
        clock["now"] += config.VERIFY_SETTLING_S + 1
        assert mgr.evaluate(_pod("pod-b"), None, RISK)[0].success is True
        assert len(deletes) == 2


# ── durable remediation: hold/escalate instead of re-delete ──────────────────

class TestVerificationFailureNeverRedeletes:
    def test_verification_failure_holds_and_never_redeletes(self, deletes, clock):
        mgr = _manager()
        pod = _pod("pod-a")
        mgr.evaluate(pod, None, RISK)

        clock["now"] += config.VERIFY_SETTLING_S + 1
        mgr.verify_remediations(_still_failing(pod))
        assert _kinds(mgr) == ["remediation_held"]

        # Next cycles: held, never another delete — not for the same pod and
        # not for a replacement pod of the same deployment (its budget is spent).
        clock["now"] += 10_000
        same_pod = mgr.evaluate(_still_failing(pod), None, RISK)[0]
        other_pod = mgr.evaluate(_pod("pod-b"), None, RISK)[0]

        assert len(deletes) == 1
        assert same_pod.outcome == RemediationOutcome.HELD.value
        assert other_pod.outcome == RemediationOutcome.HELD.value
        assert "remediation_verified" not in _kinds(mgr)
        assert mgr.deployment_budget_usage() == {"default/api/pod_restart": 1}
        # Both holds are audited (never silent) and counted.
        assert mgr.get_stats()["budget_holds"] == 2
        assert [
            e["lifecycle"] for e in mgr.get_remediation_log(limit=10)
            if e["action"] == "pod_restart" and e["lifecycle"] == "held"
        ] == ["held", "held"]

    def test_budget_stays_spent_while_the_remediation_is_unverified(self, deletes, clock):
        mgr = _manager()
        mgr.evaluate(_pod("pod-a"), None, RISK)

        clock["now"] += config.VERIFY_SETTLING_S + 1
        mgr.verify_remediations(_still_failing(_pod("pod-a")))

        assert mgr.deployment_budget_usage() == {"default/api/pod_restart": 1}

    def test_repeated_verification_failures_escalate(self, monkeypatch, deletes, clock):
        """Two deletes (budget 2) that both fail verification → exhausted."""
        monkeypatch.setenv(POD_RESTART_BUDGET_ENV, "2")
        mgr = _manager(dedup_window=0)
        pod = _pod("pod-a")
        assert mgr.evaluate(pod, None, RISK)[0].success is True

        # 1st failed verification → hold.
        clock["now"] += config.VERIFY_SETTLING_S + 1
        mgr.verify_remediations(_still_failing(pod))
        assert _kinds(mgr) == ["remediation_held"]

        # Hold expired → the manager attempts again (budget still has 1 left).
        clock["now"] += config.VERIFY_HOLD_S + config.VERIFY_SETTLING_S + 1
        assert mgr.evaluate(_still_failing(pod), None, RISK)[0].success is True

        # 2nd failed verification → exhausted + operator approval required.
        clock["now"] += config.VERIFY_SETTLING_S + 1
        mgr.verify_remediations(_still_failing(pod))

        assert _kinds(mgr) == ["remediation_held", "remediation_exhausted"]
        assert len(deletes) == 2  # the budget cap — no third delete
        assert mgr.deployment_budget_usage() == {"default/api/pod_restart": 2}
        assert [i["reason"] for i in mgr.list_reviews()] == ["verification_failed"]
        assert mgr.list_reviews()[0]["deployment"] == "api"
        assert mgr.get_remediation_state()["entries"][0]["failures"] == 2

        # Budget spent: every further cycle is held.
        clock["now"] += config.VERIFY_HOLD_S + config.VERIFY_SETTLING_S + 1
        held = mgr.evaluate(_still_failing(pod), None, RISK)[0]
        assert held.outcome == RemediationOutcome.HELD.value
        assert len(deletes) == 2

    def test_operator_approval_rearms_the_budget(self, monkeypatch, deletes, clock):
        monkeypatch.setenv(POD_RESTART_BUDGET_ENV, "2")
        mgr = _manager(dedup_window=0)
        pod = _pod("pod-a")
        mgr.evaluate(pod, None, RISK)
        clock["now"] += config.VERIFY_SETTLING_S + 1
        mgr.verify_remediations(_still_failing(pod))
        clock["now"] += config.VERIFY_HOLD_S + config.VERIFY_SETTLING_S + 1
        mgr.evaluate(_still_failing(pod), None, RISK)
        clock["now"] += config.VERIFY_SETTLING_S + 1
        mgr.verify_remediations(_still_failing(pod))
        assert mgr.deployment_budget_usage() == {"default/api/pod_restart": 2}

        # Escalation queued a retry approval; approving it re-arms the budget.
        review = mgr.list_reviews()[0]
        assert mgr.approve_review(review_id=review["id"])["released"] == 1
        assert mgr.deployment_budget_usage() == {}

        clock["now"] += config.VERIFY_HOLD_S + config.VERIFY_SETTLING_S + 1
        assert mgr.evaluate(_pod("pod-b"), None, RISK)[0].success is True
        assert len(deletes) == 3

    def test_planner_path_respects_the_budget_too(self, deletes, clock):
        mgr = _manager()
        pod_a, pod_b = _pod("pod-a"), _pod("pod-b")

        first = mgr._apply_named_action(
            "pod_restart", "default/pod-a", pod_a, None, RISK, "default", "node-1",
        )
        clock["now"] += 10_000
        second = mgr._apply_named_action(
            "pod_restart", "default/pod-b", pod_b, None, RISK, "default", "node-1",
        )

        assert first.success is True
        assert second.success is False
        assert second.outcome == RemediationOutcome.HELD.value
        assert len(deletes) == 1
