"""Pod restart action: delete unhealthy pods (CrashLoopBackOff, OOMKilled).

Deletes pods that are in CrashLoopBackOff or have excessive restart counts.
The pod's controller (Deployment, StatefulSet, DaemonSet) will recreate it.

P1 bounded pod_restart: the action is idempotent and safe-tier, so a reconcile
loop that keeps seeing a failing deployment can delete replacement pods
forever (each delete "works", the controller recreates a pod that crashes
again). :meth:`PodRestartAction.per_deployment_budget` therefore declares a
per-``(namespace, deployment)`` delete budget, enforced by the
:class:`~predictive_agent.remediator.RemediationManager` (which owns the
cross-pod, cross-cycle state): once the budget is spent the manager returns a
HELD result instead of another delete, and the budget is only re-armed by a
*verified* recovery or an operator approval — never by time alone.
"""

from __future__ import annotations

import logging
import os
import subprocess

from predictive_agent.remediator import ActionContext, RemediationAction, RemediationResult

logger = logging.getLogger(__name__)

# Thresholds
MIN_RESTART_COUNT = 5
RISK_THRESHOLD = 0.7

# P1 bounded pod_restart: environment variable and default for the
# per-(namespace, deployment) delete budget.
POD_RESTART_BUDGET_ENV = "POD_RESTART_MAX_PER_DEPLOYMENT"
DEFAULT_MAX_PER_DEPLOYMENT = 1


def max_restarts_per_deployment() -> int:
    """Return the per-(namespace, deployment) pod_restart delete budget.

    Read from ``POD_RESTART_MAX_PER_DEPLOYMENT`` at call time (so an operator
    can tune it without rebuilding) and clamped to ``>= 0``:

    * ``1`` (default) — one delete per deployment, then HELD until a
      verification pass observes recovery or an operator approves a retry;
    * ``0`` — budget disabled (unbounded restarts, the pre-P1 behaviour);
    * negative values clamp to ``0``;
    * an unset or unparseable value falls back to the default.
    """
    raw = os.environ.get(POD_RESTART_BUDGET_ENV, "")
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return DEFAULT_MAX_PER_DEPLOYMENT
    return max(0, value)


class PodRestartAction(RemediationAction):
    """Delete unhealthy pods to force controller recreation."""

    name = "pod_restart"
    # Deleting an unhealthy pod is safe to re-run — the controller converges to
    # the same desired state (P3 idempotent remediation).
    idempotent: bool = True
    # P6 bounded autonomy: risk tier of this action
    risk_tier: str = "safe"

    def per_deployment_budget(self) -> int:
        """Max deletes per ``(namespace, deployment)`` before the manager holds.

        P1 bounded pod_restart. The budget is enforced by the manager (exactly
        like cooldowns, rate limits and the dedup window) because it has to hold
        across pods of the same deployment and across reconcile cycles, and
        because only the manager knows when a verification pass re-arms it.
        """
        return max_restarts_per_deployment()

    def should_execute(self, pod_state, prediction, risk_score: float) -> bool:
        """Check if pod should be restarted.

        Returns True when:
        - Pod phase is Failed, or
        - Restart count >= 5, or
        - Pod is in CrashLoopBackOff/OOMKilled
        - AND risk_score > 0.7
        - AND pod is NOT in a protected namespace

        Eligibility only: the per-deployment delete budget is a manager-side
        bound (see :meth:`per_deployment_budget`), so this stays ``True`` for a
        genuinely unhealthy pod and the manager decides whether another delete
        is still allowed for its deployment.
        """
        if risk_score <= RISK_THRESHOLD:
            return False

        namespace = getattr(pod_state, "namespace", "")
        if namespace in {"kube-system", "predictive-agent"}:
            return False

        phase = getattr(pod_state, "phase", "Running")
        restart_count = getattr(pod_state, "restart_count", 0)

        if phase == "Failed":
            return True
        if restart_count >= MIN_RESTART_COUNT:
            return True

        return False

    def execute(self, target: str, context: ActionContext) -> RemediationResult:
        """Delete the pod via kubectl.

        In dry_run mode, uses --dry-run=server. The delete itself never alerts:
        the manager marks a verification-tracked result ``notify_after_verify``
        so the operator alert comes from the post-action verification pass
        (verified → alert, failed → hold/escalate) instead of firing right
        after the delete (P1 verify-before-alert).
        """
        # target may be namespace/name or just name; kubectl needs just the name
        pod_name = target.split("/")[-1]
        cmd = [
            "kubectl", "delete", "pod", pod_name,
            "-n", context.namespace,
        ]
        if context.dry_run:
            cmd.append("--dry-run=server")

        cmd_str = " ".join(cmd)

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30,
            )
            success = result.returncode == 0
            message = result.stdout.strip() if success else result.stderr.strip()
            if not message:
                message = "pod deleted" if success else "kubectl delete failed"

            return RemediationResult(
                action=self.name,
                target=target,
                success=success,
                dry_run=context.dry_run,
                message=message,
                command=cmd_str,
            )
        except subprocess.TimeoutExpired:
            return RemediationResult(
                action=self.name,
                target=target,
                success=False,
                dry_run=context.dry_run,
                message="kubectl delete pod timed out after 30s",
                command=cmd_str,
            )
        except Exception as e:
            return RemediationResult(
                action=self.name,
                target=target,
                success=False,
                dry_run=context.dry_run,
                message=f"error: {e}",
                command=cmd_str,
            )
