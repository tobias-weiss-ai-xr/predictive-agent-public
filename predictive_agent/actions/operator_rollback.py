"""OperatorRollbackAction — roll the operator's own deployment back.

Phase 5 (self-maintaining operator): when the decision layer degrades
(calibration drift / self-health degradation) the operator should be able to
bring itself back to a known-good build instead of continuing to act on a
model it no longer trusts.

Design constraints (bounded autonomy — the same contract as ``fix_image``):
  * The agent NEVER invents an image. The only image it will ever apply is the
    operator-declared ``OPERATOR_LAST_GOOD_IMAGE`` (a registry tag such as
    ``v4.2.0-nix``); with no target image configured the action refuses.
  * It is review-gated: ``risk_tier="destructive"`` means the
    RemediationManager's review gate (``REMEDIATION_REVIEW_TIER``) defers it
    for human approval — the guard in ``predictive_agent.self_rollback`` only
    ever *queues* the review, it never executes the rollback.
  * It is NOT registered in the per-pod action loop: rolling back the operator
    is not a per-pod remediation. The self-rollback guard constructs it and
    hands it to the review gate; execution happens only after approval.

``execute`` resolves the operator container of the deployment (so a
multi-container deployment rolls back the right container), records the
running image as ``prev_image`` for the audit trail, and applies
``kubectl set image deployment/<name> <container>=<last_good_image>``.
"""

from __future__ import annotations

import logging
import os
import subprocess
from typing import Optional

from predictive_agent import config
from predictive_agent.remediator import (
    ActionContext,
    RemediationAction,
    RemediationResult,
)

logger = logging.getLogger(__name__)

DEFAULT_CONTAINER = "operator"
DEFAULT_KUBECTL_TIMEOUT_S = 30.0


def _env(name: str, default: str = "") -> str:
    """Read a stripped env var (empty string when unset/blank)."""
    return (os.environ.get(name, default) or "").strip()


def _env_flag(name: str, default: bool = False) -> bool:
    """Parse a boolean env flag (true/1/yes/on)."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("true", "1", "yes", "on")


def _run(cmd, timeout: float):
    """subprocess helper returning (returncode, stdout, stderr); never raises."""
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return res.returncode, res.stdout.strip(), res.stderr.strip()
    except subprocess.TimeoutExpired:
        return -2, "", f"timeout after {timeout}s"
    except Exception as e:  # noqa: BLE001 - kubectl missing / not permitted
        return -1, "", str(e)


class OperatorRollbackAction(RemediationAction):
    """Roll the operator deployment back to the last known-good image."""

    name = "operator_rollback"
    # Re-applying the same last-good image converges to the same state.
    idempotent: bool = True
    # Rolling back the operator itself is cluster-impacting: at/above
    # REMEDIATION_REVIEW_TIER it waits for human approval (never auto-runs).
    risk_tier: str = "destructive"
    # A rollback drops the running build's image; restoring it means a new
    # rollout, so the manager must not auto-revert it.
    reversible: bool = False
    resolution_signals: tuple = ("state", "restart_count")

    def __init__(
        self,
        enabled: Optional[bool] = None,
        last_good_image: Optional[str] = None,
        deployment: Optional[str] = None,
        namespace: Optional[str] = None,
        kubectl_timeout: Optional[float] = None,
        container: Optional[str] = None,
    ):
        self.enabled = (
            _env_flag("OPERATOR_ROLLBACK_ENABLED", False) if enabled is None
            else bool(enabled)
        )
        self.last_good_image = (
            _env("OPERATOR_LAST_GOOD_IMAGE") if last_good_image is None
            else str(last_good_image or "").strip()
        )
        # OPERATOR_NAME / OPERATOR_NAMESPACE win over the import-time config
        # values so a redeploy with new env is picked up without a re-import.
        self.deployment = (
            (_env("OPERATOR_NAME") or config.OPERATOR_NAME)
            if deployment is None
            else str(deployment or "").strip()
        )
        self.namespace = (
            (_env("OPERATOR_NAMESPACE") or config.OPERATOR_NAMESPACE)
            if namespace is None
            else str(namespace or "").strip()
        )
        self.kubectl_timeout = (
            DEFAULT_KUBECTL_TIMEOUT_S if kubectl_timeout is None else float(kubectl_timeout)
        )
        # Container hint: resolved live from the deployment unless pinned.
        self.container = (container or "").strip()

    # ── helpers ─────────────────────────────────────────────────────────────
    def resolve_container(self, namespace: str = "", deployment: str = "") -> str:
        """Return the operator container name (default ``operator``).

        Querying the deployment matters for multi-container deployments: the
        image must be set on the operator container, not blindly on
        ``containers[0]``.
        """
        if self.container:
            return self.container
        ns = namespace or self.namespace
        dep = deployment or self.deployment
        cmd = [
            "kubectl", "get", "deployment", dep, "-n", ns,
            "-o", "jsonpath={.spec.template.spec.containers[0].name}",
        ]
        rc, out, _ = _run(cmd, self.kubectl_timeout)
        if rc == 0 and out:
            return out.split()[0]
        return DEFAULT_CONTAINER

    def current_image(
        self, namespace: str = "", deployment: str = "", container: str = ""
    ) -> str:
        """Return the currently running image of the operator container ('' unknown)."""
        ns = namespace or self.namespace
        dep = deployment or self.deployment
        ctr = container or DEFAULT_CONTAINER
        cmd = [
            "kubectl", "get", "deployment", dep, "-n", ns,
            "-o", f"jsonpath={{.spec.template.spec.containers[?(@.name=='{ctr}')].image}}",
        ]
        rc, out, _ = _run(cmd, self.kubectl_timeout)
        if rc != 0:
            return ""
        parts = [p for p in out.split() if p]
        return parts[0] if parts else ""

    # ── RemediationAction interface ─────────────────────────────────────────
    def should_execute(self, pod_state, prediction, risk_score: float) -> bool:
        """True only when armed AND an operator-declared target image exists.

        This action is deliberately NOT registered in the per-pod loop —
        rolling back the operator is not a workload remediation. The
        self-rollback guard (``predictive_agent.self_rollback``) builds it and
        routes it through the review gate instead.
        """
        return bool(self.enabled and self.last_good_image)

    def build_command(self, container: str, context: ActionContext) -> list:
        """Return the kubectl argv for the rollback (dry-run aware)."""
        ns = getattr(context, "namespace", "") or self.namespace
        cmd = [
            "kubectl", "set", "image",
            f"deployment/{self.deployment}",
            f"{container}={self.last_good_image}",
            "-n", ns,
        ]
        if context.dry_run:
            cmd.append("--dry-run=client")
        return cmd

    def execute(self, target: str, context: ActionContext) -> RemediationResult:
        """Apply ``kubectl set image`` for the last-good operator image.

        ``target`` is accepted for interface symmetry (the guard passes the
        operator name); the deployment/namespace come from the action config.
        Preconditions are re-checked here (defence in depth): a disabled
        action or a missing last-good image refuses rather than guessing.
        """
        ns = getattr(context, "namespace", "") or self.namespace
        if not self.enabled:
            return RemediationResult(
                action=self.name, target=self.deployment, success=False,
                dry_run=context.dry_run,
                message="operator_rollback not enabled (OPERATOR_ROLLBACK_ENABLED)",
            )
        image = (self.last_good_image or "").strip()
        if not image:
            return RemediationResult(
                action=self.name, target=self.deployment, success=False,
                dry_run=context.dry_run,
                message=("operator_rollback: no OPERATOR_LAST_GOOD_IMAGE configured "
                         "- refusing to guess an image"),
            )

        container = self.resolve_container(ns)
        prev_image = self.current_image(ns, container=container)
        cmd = self.build_command(container, context)
        cmd_str = " ".join(cmd)
        rc, out, err = _run(cmd, self.kubectl_timeout)
        success = rc == 0
        message = out or err or ("image updated" if success else "kubectl set image failed")
        if success:
            message += f" ({prev_image or 'unknown'} -> {image})"

        logger.info(
            "Operator rollback %s: deployment=%s ns=%s container=%s %s -> %s%s",
            "dry-run" if context.dry_run else "executed",
            self.deployment, ns, container, prev_image or "unknown", image,
            "" if success else f" FAILED ({message})",
        )
        return RemediationResult(
            action=self.name,
            target=self.deployment,
            success=success,
            dry_run=context.dry_run,
            message=message,
            command=cmd_str,
            desired_state={
                "prev_image": prev_image,
                "new_image": image,
                "container": container,
                "namespace": ns,
                "deployment": self.deployment,
            },
        )
