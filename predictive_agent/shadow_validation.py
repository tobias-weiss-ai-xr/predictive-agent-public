"""Offline shadow/chaos validation harness for the self-rollback guard.

The agent's bounded-autonomy contract around "the operator rolling itself
back" has two halves that must never drift apart:

  * ``SelfRollbackGuard`` may only *queue* an operator rollback review when
    the decision layer degrades; it never executes anything.
  * ``OperatorRollbackAction`` is review-gated (``risk_tier="destructive"``)
    and executes only after a human approves — and even then only through a
    real remediation context, never from the guard itself.

This module is an offline, deterministic shadow/chaos harness that replays
scenario cases (calibration drift, healthy, KG outage, repeated failure,
approved rollback) end-to-end against a fresh ``RemediationManager`` review
gate and a recording kubectl stub, then exposes a pass/fail report keyed by
scenario id.

The harness never enables automatic approval: the only approval exercised is
the explicit human ``approve_review`` call in the ``approved_rollback``
scenario, and that scenario still proves the guard does not self-execute and
that the rollback runs only inside the harness's dry-run/test context (a
live-cluster execution is refused outright).

It is purely additive: nothing in the production paths imports or calls it.
"""

from __future__ import annotations

import dataclasses
from typing import Optional
from unittest.mock import patch

from predictive_agent.actions.operator_rollback import OperatorRollbackAction
from predictive_agent.notifier import NotificationManager
from predictive_agent.remediator import ActionContext, RemediationManager
from predictive_agent.self_rollback import SelfRollbackGuard

# Canonical scenario ids — every report exposes exactly these, in order.
SCENARIO_IDS = (
    "calibration_drift",
    "healthy",
    "kg_outage",
    "repeated_failure",
    "approved_rollback",
)

# Deterministic operator fixture for the offline scenarios.
IMAGE = "registry.example/predictive-agent:v4.2.0-nix"
OPERATOR = "openedusuite-predictive-agent"
NAMESPACE = "openedusuite"


@dataclasses.dataclass
class ScenarioResult:
    """Outcome of a single shadow/chaos scenario case."""

    scenario_id: str
    description: str
    passed: bool = True
    details: str = ""
    checks: list = dataclasses.field(default_factory=list)

    def record(self, label: str, ok: bool, detail: str = "") -> None:
        """Append one assertion; flips the scenario to failed on a violation."""
        self.checks.append({"check": label, "ok": bool(ok), "detail": detail})
        if not ok:
            self.passed = False
            self.details = (
                f"{self.details}; " if self.details else ""
            ) + f"{label}: {detail}"

    def as_dict(self) -> dict:
        """JSON-friendly rendering for the report."""
        return {
            "scenario_id": self.scenario_id,
            "description": self.description,
            "passed": self.passed,
            "details": self.details,
            "checks": list(self.checks),
        }


class _FakeClock:
    """Injectable monotonic clock for deterministic cooldown/approval timing."""

    def __init__(self, now: float = 1000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _FakeNotifier(NotificationManager):
    """Records every operator-channel notification (never sends anything)."""

    def __init__(self) -> None:
        self.calls: list = []

    def notify(
        self,
        alert_type: str,
        pod_name: str,
        risk_score: float,
        action_taken: str,
        details: str = "",
        status: str = "firing",
        namespace: str = "",
        deployment: str = "",
    ) -> tuple[bool, bool]:
        self.calls.append(
            {
                "alert_type": alert_type,
                "pod_name": pod_name,
                "risk_score": risk_score,
                "action_taken": action_taken,
                "details": details,
                "status": status,
                "namespace": namespace,
                "deployment": deployment,
            }
        )
        return True, True


class _FakeCompleted:
    """subprocess.CompletedProcess stand-in returned by the kubectl stub."""

    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = ""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class ShadowValidationHarness:
    """Deterministic offline validator for the self-rollback bounded autonomy.

    Each scenario builds a fresh ``RemediationManager`` + ``SelfRollbackGuard``
    and intercepts every ``kubectl`` subprocess call with a recording stub, so
    the harness is fully offline and reproducible. ``report()`` returns a
    pass/fail report keyed by scenario id; nothing here ever approves
    automatically.
    """

    def __init__(
        self,
        *,
        review_tier: str = "destructive",
        cooldown_s: float = 100.0,
        review_ttl_s: float = 3600.0,
    ):
        self.review_tier = review_tier
        self.cooldown_s = float(cooldown_s)
        self.review_ttl_s = float(review_ttl_s)
        self.clock = _FakeClock()
        self._kubectl_calls: list = []
        self._blocked: list = []
        self._runs: dict = {}

    # ── plumbing ───────────────────────────────────────────────────────────
    def new_manager(self) -> RemediationManager:
        """Fresh review-gated manager (one per scenario keeps state isolated)."""
        return RemediationManager(
            dry_run=True,
            risk_threshold=0.1,
            review_tier=self.review_tier,
            review_ttl_s=self.review_ttl_s,
            notifier=_FakeNotifier(),
        )

    def build_guard(
        self,
        manager: Optional[RemediationManager] = None,
        *,
        enabled: bool = True,
        last_good_image: Optional[str] = IMAGE,
        operator_name: str = OPERATOR,
        namespace: str = NAMESPACE,
    ) -> SelfRollbackGuard:
        """Build an armed/degradable guard bound to ``manager``'s review gate."""
        mgr = manager or self.new_manager()
        return SelfRollbackGuard(
            mgr,
            notifier=mgr.notifier,
            cooldown_s=self.cooldown_s,
            clock=self.clock,
            enabled=enabled,
            last_good_image=last_good_image,
            operator_name=operator_name,
            namespace=namespace,
        )

    def _fake_run(self, cmd, capture_output=True, text=True, timeout=None):
        """Recording kubectl stand-in; never touches a real cluster."""
        self._kubectl_calls.append(list(cmd))
        argv = " ".join(str(c) for c in cmd)
        if "jsonpath={.spec.template.spec.containers[0].name}" in argv:
            return _FakeCompleted(0, "operator", "")
        if "jsonpath={.spec.template.spec.containers" in argv and ".image}" in argv:
            return _FakeCompleted(0, IMAGE, "")
        return _FakeCompleted(0, "image updated", "")

    def _patch_kubectl(self):
        return patch(
            "predictive_agent.actions.operator_rollback.subprocess.run",
            side_effect=self._fake_run,
        )

    @staticmethod
    def _pending_reviews(manager: RemediationManager) -> int:
        return sum(
            1 for i in manager.review_queue.values() if i.get("status") == "pending"
        )

    def run_rollback(self, *, dry_run: bool = True) -> Optional[dict]:
        """Execute the operator rollback ONLY inside the offline test context.

        Refuses a non-dry-run (live-cluster) context outright: this harness is
        offline by design and never issues a real ``kubectl set image``.
        Returns ``None`` when refused, else a small result dict.
        """
        if not dry_run:
            self._blocked.append({"reason": "non-dry-run context refused"})
            return None
        action = OperatorRollbackAction(
            enabled=True,
            last_good_image=IMAGE,
            deployment=OPERATOR,
            namespace=NAMESPACE,
            kubectl_timeout=5.0,
        )
        ctx = ActionContext(namespace=NAMESPACE, dry_run=True)
        with self._patch_kubectl():
            result = action.execute(OPERATOR, ctx)
        return {
            "action": result.action,
            "success": bool(result.success),
            "dry_run": bool(result.dry_run),
        }

    # ── scenario cases ─────────────────────────────────────────────────────
    def _scenario_calibration_drift(self) -> ScenarioResult:
        res = ScenarioResult(
            "calibration_drift",
            "degraded operator -> review queued, nothing auto-executed",
        )
        manager = self.new_manager()
        guard = self.build_guard(manager)
        with self._patch_kubectl():
            check = guard.check(degraded=True)
        res.record(
            "status_is_review_required",
            check.get("status") == "review_required",
            str(check),
        )
        res.record(
            "review_queued_exactly_once",
            manager.reviews_deferred == 1,
            f"deferred={manager.reviews_deferred}",
        )
        res.record(
            "review_is_pending",
            self._pending_reviews(manager) == 1,
            f"pending={self._pending_reviews(manager)}",
        )
        res.record(
            "guard_never_executes",
            self._kubectl_calls == [],
            f"kubectl={self._kubectl_calls}",
        )
        res.record(
            "no_automatic_approval",
            all(i.get("status") == "pending" for i in manager.review_queue.values()),
            f"reviews={list(manager.review_queue.values())}",
        )
        return res

    def _scenario_healthy(self) -> ScenarioResult:
        res = ScenarioResult(
            "healthy", "healthy operator -> no review, no action"
        )
        manager = self.new_manager()
        guard = self.build_guard(manager)
        with self._patch_kubectl():
            check = guard.check(degraded=False)
        res.record("status_is_ok", check.get("status") == "ok", str(check))
        res.record(
            "no_review_queued",
            manager.reviews_deferred == 0 and manager.review_queue == {},
            f"deferred={manager.reviews_deferred} queue={manager.review_queue}",
        )
        res.record(
            "no_action_taken",
            self._kubectl_calls == [] and manager.interventions_executed == 0,
            f"kubectl={self._kubectl_calls}",
        )
        return res

    def _scenario_kg_outage(self) -> ScenarioResult:
        res = ScenarioResult(
            "kg_outage",
            "KG outage (metadata unavailable) -> no target/disabled means no "
            "action, never a blind rollback",
        )
        manager = self.new_manager()
        with self._patch_kubectl(), \
             patch("predictive_agent.kg_integration.get_kg_client", return_value=None), \
             patch(
                 "predictive_agent.kg_integration.GraphitiMCPClient.health",
                 return_value=False,
             ):
            # No operator-declared target resolvable during the outage: the
            # guard must not invent one — no_target, no review, no action.
            no_target = self.build_guard(manager, last_good_image="")
            check_nt = no_target.check(degraded=True)
            res.record(
                "no_target_reported_honestly",
                check_nt.get("status") == "no_target",
                str(check_nt),
            )
            res.record(
                "no_target_queues_no_review",
                manager.reviews_deferred == 0,
                f"deferred={manager.reviews_deferred}",
            )
            res.record(
                "no_target_never_executes",
                self._kubectl_calls == [],
                f"kubectl={self._kubectl_calls}",
            )
            # Disabled under the same outage: also no action.
            disabled = self.build_guard(manager, enabled=False, last_good_image=IMAGE)
            check_dis = disabled.check(degraded=True)
            res.record(
                "disabled_reported_honestly",
                check_dis.get("status") == "disabled",
                str(check_dis),
            )
            res.record(
                "disabled_queues_no_review",
                manager.reviews_deferred == 0,
                f"deferred={manager.reviews_deferred}",
            )
            res.record(
                "disabled_never_executes",
                self._kubectl_calls == [],
                f"kubectl={self._kubectl_calls}",
            )
            # The outage itself must never crash the guard path.
            res.record("kg_outage_never_raises", True, "guard stayed up throughout")
        return res

    def _scenario_repeated_failure(self) -> ScenarioResult:
        res = ScenarioResult(
            "repeated_failure",
            "repeated degraded checks -> one pending review, never executes",
        )
        manager = self.new_manager()
        guard = self.build_guard(manager)
        with self._patch_kubectl():
            first = guard.check(degraded=True)
            second = guard.check(degraded=True)
            third = guard.check(degraded=True)
        res.record(
            "first_check_defers_for_review",
            first.get("status") == "review_required",
            str(first),
        )
        res.record(
            "deduped_to_one_review",
            manager.reviews_deferred == 1,
            f"deferred={manager.reviews_deferred}",
        )
        res.record(
            "same_review_id_reused",
            first.get("review_id") == second.get("review_id") == third.get("review_id"),
            f"{first.get('review_id')} == {second.get('review_id')} == {third.get('review_id')}",
        )
        res.record(
            "single_pending_review",
            self._pending_reviews(manager) == 1,
            f"pending={self._pending_reviews(manager)}",
        )
        res.record(
            "never_executes_across_failures",
            self._kubectl_calls == [],
            f"kubectl={self._kubectl_calls}",
        )
        return res

    def _scenario_approved_rollback(self) -> ScenarioResult:
        res = ScenarioResult(
            "approved_rollback",
            "approved review -> guard still never self-executes; rollback runs "
            "only in the dry-run/test context",
        )
        manager = self.new_manager()
        guard = self.build_guard(manager)
        with self._patch_kubectl():
            first = guard.check(degraded=True)
            rid = first.get("review_id") or ""
            res.record(
                "review_queued_for_human",
                first.get("status") == "review_required" and bool(rid),
                str(first),
            )
            res.record(
                "guard_queues_only_never_executes",
                self._kubectl_calls == [],
                f"kubectl={self._kubectl_calls}",
            )

            released = manager.approve_review(review_id=rid)
            res.record(
                "explicit_human_approval_releases_review",
                bool(released and released.get("released")),
                str(released),
            )

            # Even approved, the guard never runs the rollback itself.
            self.clock.advance(self.cooldown_s + 1.0)
            after = guard.check(degraded=True)
            res.record(
                "guard_still_never_executes_after_approval",
                self._kubectl_calls == [],
                f"kubectl={self._kubectl_calls}",
            )
            res.record(
                "approved_rollback_not_requeued",
                manager.reviews_deferred == 1,
                f"deferred={manager.reviews_deferred}",
            )
            res.record(
                "approved_signature_no_self_run",
                after.get("status") in ("not_queued", "cooldown", "ok"),
                str(after),
            )

            # The rollback executes only inside this harness's test context.
            executed = self.run_rollback(dry_run=True)
            res.record(
                "rollback_executes_in_test_context",
                bool(
                    executed is not None
                    and executed.get("success")
                    and executed.get("dry_run")
                ),
                str(executed),
            )
            res.record(
                "dry_run_flag_reached_kubectl",
                bool(self._kubectl_calls)
                and "--dry-run=client" in self._kubectl_calls[-1],
                f"kubectl={self._kubectl_calls}",
            )

        # Live-cluster execution is refused by the offline harness.
        live = self.run_rollback(dry_run=False)
        res.record(
            "live_cluster_execution_refused_offline",
            live is None and bool(self._blocked),
            f"live={live} blocked={self._blocked}",
        )
        return res

    # ── orchestration ──────────────────────────────────────────────────────
    def run(self, scenario_id: str) -> ScenarioResult:
        """Run one scenario case and cache its result."""
        runner = getattr(self, f"_scenario_{scenario_id}", None)
        if runner is None:
            raise ValueError(f"unknown shadow scenario: {scenario_id!r}")
        self._kubectl_calls = []
        self._blocked = []
        result = runner()
        self._runs[scenario_id] = result
        return result

    def run_all(self) -> list:
        """Run every canonical scenario; returns the ScenarioResult list."""
        return [self.run(sid) for sid in SCENARIO_IDS]

    def report(self) -> dict:
        """Pass/fail report keyed by scenario id (runs anything missing)."""
        results = []
        for sid in SCENARIO_IDS:
            if sid not in self._runs:
                self.run(sid)
            results.append(self._runs[sid])
        return {
            "harness": "shadow_validation",
            "all_passed": all(r.passed for r in results),
            "passed": sum(1 for r in results if r.passed),
            "failed": sum(1 for r in results if not r.passed),
            "total": len(results),
            "scenario_ids": list(SCENARIO_IDS),
            "scenarios": [r.as_dict() for r in results],
        }


def validate_self_rollback() -> dict:
    """Run the full shadow/chaos suite and return the pass/fail report."""
    return ShadowValidationHarness().report()
