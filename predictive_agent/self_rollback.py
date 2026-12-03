"""Self-maintaining operator: canary rollback guard (Phase 5, review-gated).

The predictive agent already guards its *decisions* against calibration drift
(``reconcile_phases.apply_calibration_guardrail`` flips the planner to a
conservative reactive fallback and decays stale transitions). What it could
not do so far is guard *itself*: a canary build whose model has degraded keeps
running — degraded, reactive, and noisy — until a human notices.

``SelfRollbackGuard`` closes that loop in the bounded-autonomy contract:

  * It never executes anything. On sustained degradation it queues an
    ``OperatorRollbackAction`` through the RemediationManager's review gate
    (``_gate_reviews``), so the rollback appears in ``GET /review`` and in the
    operator channel exactly like any other destructive action.
  * A human approves it via ``POST /review``; only then can the approved
    rollback be executed (``OperatorRollbackAction.execute``).
  * It never invents an image: without ``OPERATOR_LAST_GOOD_IMAGE`` there is
    nothing to roll back to and the guard reports ``no_target``.
  * It is idempotent and rate-limited: one pending review per signature
    (``<ns>/<operator>/operator_rollback``), at most one new review per
    ``cooldown_s`` (default 1 h).
  * It never raises — a guard failure must not break the reconcile loop.

Typical wiring (see ``apply_calibration_guardrail``)::

    result = guard.check(degraded=True)
    # {"status": "review_required", "review_id": "rev-7", ...}
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable, Optional

from predictive_agent import config
from predictive_agent.actions.operator_rollback import OperatorRollbackAction

logger = logging.getLogger(__name__)

DEFAULT_COOLDOWN_S = 3600.0

# Review-queue signature of the operator rollback item:
# "<namespace>/<operator-name>/operator_rollback".
ACTION_NAME = OperatorRollbackAction.name


def _env_flag(name: str, default: bool = False) -> bool:
    """Parse a boolean env flag (true/1/yes/on)."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("true", "1", "yes", "on")


def _env(name: str, default: str = "") -> str:
    """Read a stripped env var (empty string when unset/blank)."""
    return (os.environ.get(name, default) or "").strip()


class SelfRollbackGuard:
    """Queue a review-gated rollback of the operator on self-degradation."""

    def __init__(
        self,
        manager: Any,
        notifier: Any = None,
        cooldown_s: float = DEFAULT_COOLDOWN_S,
        clock: Callable[[], float] = time.monotonic,
        enabled: Optional[bool] = None,
        last_good_image: Optional[str] = None,
        operator_name: Optional[str] = None,
        namespace: Optional[str] = None,
    ):
        """Create a guard bound to a RemediationManager.

        Args:
            manager: RemediationManager whose review gate queues the rollback.
            notifier: optional operator channel used only when the manager has
                no notifier of its own (the manager already round-trips review
                deferrals to its own channel — no duplicate alerts).
            cooldown_s: minimum seconds between two queued rollback reviews.
            clock: injectable monotonic clock for tests.
            enabled / last_good_image: explicit overrides; ``None`` (default)
                follows ``OPERATOR_ROLLBACK_ENABLED`` / ``OPERATOR_LAST_GOOD_IMAGE``
                read at check time, so env changes are picked up live.
            operator_name / namespace: override the operator deployment target;
                defaults to ``OPERATOR_NAME`` / ``OPERATOR_NAMESPACE`` (or the
                config values).
        """
        self.manager = manager
        self.notifier = notifier
        self.cooldown_s = float(cooldown_s)
        self._clock = clock
        self._explicit_enabled = enabled
        self._explicit_image = last_good_image
        self.operator_name = (
            (_env("OPERATOR_NAME") or config.OPERATOR_NAME)
            if operator_name is None
            else str(operator_name or "").strip()
        )
        self.namespace = (
            (_env("OPERATOR_NAMESPACE") or config.OPERATOR_NAMESPACE)
            if namespace is None
            else str(namespace or "").strip()
        )
        self.enabled = self._resolve_enabled()
        self.last_good_image = self._resolve_image()
        self.last_check: Optional[float] = None
        self.last_result: dict = {}
        self.checks = 0
        self._lock = threading.Lock()

    # ── configuration resolution ───────────────────────────────────────────
    def _resolve_enabled(self) -> bool:
        if self._explicit_enabled is not None:
            return bool(self._explicit_enabled)
        return _env_flag("OPERATOR_ROLLBACK_ENABLED", False)

    def _resolve_image(self) -> str:
        if self._explicit_image is not None:
            return str(self._explicit_image or "").strip()
        return _env("OPERATOR_LAST_GOOD_IMAGE")

    @property
    def signature(self) -> str:
        """Review signature of the operator rollback item."""
        sig_builder = getattr(self.manager, "_review_signature", None)
        if callable(sig_builder):
            try:
                return str(sig_builder(self.namespace, self.operator_name, ACTION_NAME))
            except Exception:  # noqa: BLE001 - fall through to the local format
                pass
        return f"{self.namespace or '-'}/{self.operator_name or '-'}/{ACTION_NAME}"

    # ── review-queue helpers ───────────────────────────────────────────────
    def pending_review_id(self) -> Optional[str]:
        """Return the id of a still-pending rollback review for this signature.

        Scanning the queue keeps the guard idempotent: a reconcile loop that
        sees drift every cycle must not file a new review each time.
        """
        queue = getattr(self.manager, "review_queue", None)
        if not isinstance(queue, dict):
            return None
        sig = self.signature
        found: Optional[str] = None
        for rid, item in queue.items():
            if not isinstance(item, dict):
                continue
            if item.get("signature") != sig or item.get("action", ACTION_NAME) != ACTION_NAME:
                continue
            if item.get("status", "pending") != "pending":
                continue
            found = str(rid)
        return found

    def _queue_review(self) -> Optional[str]:
        """Queue the rollback through the review gate; return the review id.

        The gate is the single authority on whether a review is needed: when
        it returns ``None`` (gate disabled, tier below REMEDIATION_REVIEW_TIER,
        or the signature is already approved) nothing was queued — and this
        guard still never executes the rollback itself.
        """
        action = OperatorRollbackAction(
            enabled=self.enabled,
            last_good_image=self.last_good_image,
            deployment=self.operator_name,
            namespace=self.namespace,
        )
        gated = self.manager._gate_reviews(
            action, self.operator_name, self.namespace, 1.0
        )
        if gated is None:
            return None
        return self.pending_review_id()

    # ── notification fallback ──────────────────────────────────────────────
    def _notify(self, result: dict) -> None:
        """Push the deferral to the guard's own channel (manager has none).

        Best effort by contract: a notify failure is logged and swallowed.
        """
        if self.notifier is None or getattr(self.manager, "notifier", None) is not None:
            return  # the manager already round-trips review deferrals
        try:
            self.notifier.notify(
                alert_type="review_required",
                pod_name=f"{self.namespace}/{self.operator_name}",
                risk_score=1.0,
                action_taken=ACTION_NAME,
                details=(
                    f"calibration drift: operator rollback to "
                    f"{self.last_good_image} queued for approval "
                    f"(review_id={result.get('review_id')} signature={self.signature})"
                ),
            )
        except Exception as e:  # noqa: BLE001 - never break the guard
            logger.warning("[self-rollback] could not notify operator channel: %s", e)

    # ── public API ─────────────────────────────────────────────────────────
    def check(self, degraded: bool) -> dict:
        """Evaluate the operator's self-health and maybe queue a rollback.

        Never raises. Returns a status dict:

          * ``disabled``       — ``OPERATOR_ROLLBACK_ENABLED`` is off.
          * ``no_target``      — no ``OPERATOR_LAST_GOOD_IMAGE`` to roll to.
          * ``ok``             — the operator is not degraded.
          * ``cooldown``       — degraded, but a review was queued recently.
          * ``review_required``— a rollback review is pending approval
                                 (``review_id`` + ``signature`` included).
          * ``not_queued``     — degraded, but the review gate did not queue
                                 it (gate disabled / already approved). The
                                 rollback is still never executed here.
          * ``error``          — the guard failed; reconcile continues.
        """
        self.checks += 1
        try:
            result = self._check(degraded)
        except Exception as e:  # noqa: BLE001 - a guard must not break reconcile
            logger.warning("[self-rollback] guard failed (ignored): %s", e)
            result = {
                "status": "error",
                "reason": f"guard error: {e}",
                "action": ACTION_NAME,
                "signature": _safe_signature(self),
                "target_image": self.last_good_image,
            }
        with self._lock:
            self.last_result = result
        return result

    def _check(self, degraded: bool) -> dict:
        # Env is re-read every check so an operator can arm/disarm the guard
        # (or fix the target image) without restarting the agent.
        self.enabled = self._resolve_enabled()
        self.last_good_image = self._resolve_image()
        base = {
            "action": ACTION_NAME,
            "target": self.operator_name,
            "namespace": self.namespace,
            "signature": self.signature,
            "target_image": self.last_good_image,
            "reason": "calibration_drift",
        }
        if not self.enabled:
            return {**base, "status": "disabled", "reason": "OPERATOR_ROLLBACK_ENABLED off"}
        if not self.last_good_image:
            return {**base, "status": "no_target",
                    "reason": "OPERATOR_LAST_GOOD_IMAGE empty"}
        if not degraded:
            # Recovered: re-arm the cooldown so the *next* degradation is
            # reported immediately instead of being swallowed by a window that
            # started during the previous incident.
            with self._lock:
                self.last_check = None
            return {**base, "status": "ok", "reason": "operator healthy"}

        # Idempotency first: one pending review per signature, ever.
        pending = self.pending_review_id()
        if pending:
            logger.info(
                "[self-rollback] operator rollback review already pending "
                "(review_id=%s signature=%s)", pending, self.signature,
            )
            return {**base, "status": "review_required", "review_id": pending,
                    "deduped": True}

        now = self._clock()
        with self._lock:
            last = self.last_check
            if last is not None and (now - last) < self.cooldown_s:
                return {**base, "status": "cooldown",
                        "reason": f"cooldown active ({int(self.cooldown_s - (now - last))}s left)"}
            self.last_check = now

        rid = self._queue_review()
        if rid is None:
            logger.warning(
                "[self-rollback] operator is degraded but the review gate queued "
                "no rollback review (gate disabled or signature approved); "
                "rollback NOT executed (target=%s)",
                self.last_good_image,
            )
            return {**base, "status": "not_queued", "review_id": None,
                    "reason": "review gate did not queue the rollback"}
        logger.warning(
            "[self-rollback] operator degraded: rollback to %s queued for human "
            "approval (review_id=%s signature=%s) - nothing executed",
            self.last_good_image, rid, self.signature,
        )
        result = {**base, "status": "review_required", "review_id": rid,
                  "deduped": False}
        self._notify(result)
        return result

    def status(self) -> dict:
        """Introspection for /status-style endpoints. Never raises."""
        try:
            with self._lock:
                last = self.last_check
                last_result = dict(self.last_result)
            elapsed = None if last is None else max(0.0, self._clock() - last)
            return {
                "enabled": bool(self.enabled),
                "last_good_image": self.last_good_image,
                "target": self.operator_name,
                "namespace": self.namespace,
                "signature": self.signature,
                "cooldown_s": self.cooldown_s,
                "last_check_age_s": None if elapsed is None else round(elapsed, 1),
                "checks": self.checks,
                "pending_review_id": self.pending_review_id(),
                "last_status": last_result.get("status"),
                "last_result": last_result,
            }
        except Exception as e:  # noqa: BLE001 - introspection must not raise
            logger.warning("[self-rollback] status() failed: %s", e)
            return {"error": str(e), "enabled": bool(getattr(self, "enabled", False))}


def _safe_signature(guard: SelfRollbackGuard) -> str:
    """Signature for the error path (empty when even that fails)."""
    try:
        return guard.signature
    except Exception:  # noqa: BLE001
        return ""


def rollback_enabled() -> bool:
    """True when the self-rollback guard is armed via env (cheap pre-check)."""
    return _env_flag("OPERATOR_ROLLBACK_ENABLED", False)
