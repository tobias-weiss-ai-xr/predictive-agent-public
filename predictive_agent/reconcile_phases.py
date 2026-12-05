"""Reconcile pipeline phases extracted from main.py (behavior preserved).

Each phase receives an explicit ``ReconcileContext`` holding the
component references and collection hooks that ``main`` resolves from
its module globals at reconcile time (late binding — patch targets such
as ``predictive_agent.main._get_pods_json`` or ``main.detect_runtime``
keep intercepting). Phases return result objects; ``main.reconcile()``
owns the module globals and applies the deltas.

The background LLM-analysis thread increments the main-module counters
(``_llm_calls`` / ``_llm_errors``) via a deferred main import — the same
runtime semantics as the original ``global`` declaration.
"""

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from predictive_agent import config, kg_integration, log_surfaces
from predictive_agent.collector import container_restarted_recently, docker_status_signals
from predictive_agent.pod_collection import (
    get_pod_deployment,
    kubectl_binary_missing,
)
from predictive_agent.self_health import DegradedCycleTracker, SelfHealthAlerter
from predictive_agent.self_rollback import SelfRollbackGuard, rollback_enabled

logger = logging.getLogger("predictive-agent")

# ── Self-health alerting (agent's OWN failure modes, rate-limited email) ──
# Lazily created per-notifier so tests that build ReconcileContext directly
# work unchanged; reset via reset_self_health().
_self_health: SelfHealthAlerter | None = None
_degraded_tracker: DegradedCycleTracker | None = None


def _get_self_health(ctx: "ReconcileContext") -> Tuple[SelfHealthAlerter, DegradedCycleTracker]:
    """Return the module-level (alerter, tracker), wiring ctx.notifier email."""
    global _self_health, _degraded_tracker
    if _self_health is None:
        notify = None
        email = getattr(ctx.notifier, "email", None) if ctx.notifier else None
        if email is not None:
            notify = email.send
        _self_health = SelfHealthAlerter(notify_fn=notify)
        _degraded_tracker = DegradedCycleTracker(_self_health)
    assert _self_health is not None and _degraded_tracker is not None
    return _self_health, _degraded_tracker


def reset_self_health() -> None:
    """Drop cached self-health state (tests / notifier re-wiring)."""
    global _self_health, _degraded_tracker
    _self_health = None
    _degraded_tracker = None

# One-shot diagnostics (avoid log spam).
_warned_top_failed = False

# ── Context and result types ────────────────────────────────────────────────


@dataclass(frozen=True)
class ReconcileContext:
    """Component references and hooks for one reconcile cycle.

    Built by ``main.reconcile()`` from its module globals at call time so
    tests patching ``predictive_agent.main.*`` keep working (late binding).
    """

    # Components
    state_model: Any
    predictor: Any
    state_store: Any
    remediation_manager: Any
    notifier: Any
    shadow_harness: Any
    policy_engine: Any
    llm_analyzer: Any
    kg_client: Any
    backtester: Any

    # Mutable module state (shared references — mutations are visible)
    llm_analysis_cache: Dict[str, float]
    llm_in_flight: Set[str]
    # pod_keys with a currently-firing risk alert (auto-resolve lifecycle).
    # A pod is added when it crosses the risk threshold and removed (with a
    # "resolved" notification) when it drops below or disappears, so the
    # matrix alertbridge sees the incident close instead of a new firing.
    risk_firing: Set[str]
    # Damping state for the fire/resolve lifecycle:
    #   risk_fired_at: pod_key -> epoch when the incident started firing.
    #   last_resolve_at: pod_key -> epoch of the last resolve (cooldown base).
    risk_fired_at: Dict[str, float]
    last_resolve_at: Dict[str, float]
    # Consecutive cycles a firing pod has been clearly below the threshold.
    risk_below_streak: Dict[str, int]
    # pod_keys whose fire actually emitted a notification. A resolve should
    # only *notify* for incidents we alerted on — closing a silent incident
    # with a Matrix message is orphan noise (observed live: every RESOLVED
    # in a 1h37m window had no preceding FIRING).
    risk_notified: Set[str]
    last_plan_notify: Dict[str, Tuple[str, float]]
    last_autonomy_notify: Dict[str, Tuple[str, float]]

    # Collection / status hooks (resolved from main's namespace)
    detect_runtime: Callable[[], str]
    discover_docker_containers: Callable[[], dict]
    collect_docker_metrics: Callable[[], dict]
    run_cmd: Callable
    collect_top_metrics: Callable[[str], dict]
    collect_top_nodes: Callable[[str], None]
    get_pods_json: Callable[[], dict]
    get_rs_json: Callable[[], dict]
    get_node_conditions: Callable[[dict], dict]
    get_pod_namespace: Callable[[dict], str]
    get_pod_name: Callable[[dict], str]
    get_pod_memory_limit: Callable[..., int]
    get_pod_restart_count: Callable[[dict], int]
    should_skip_namespace: Callable[[str], bool]
    is_pod_excluded: Callable[[dict], bool]
    is_pod_ghost: Callable[..., bool]
    get_node_pressure: Callable[[dict, str], Tuple[bool, bool]]
    matches_docker_selectors: Callable[[dict, dict], bool]
    get_container_memory_limit: Callable[[dict], int]
    get_watch_selectors: Callable[[], dict]
    get_pod_status_signals: Callable[[dict], dict]
    get_container_status_signals: Callable[[dict], dict]
    count_log_errors: Callable[[str], int]
    now_iso: Callable[[], str]
    get_collector_state: Callable[[], str]
    record_successful_collection: Callable[[], None]
    record_collection_failure: Callable[[], None]
    # Optional AlertWatch feed (Alertmanager/Prometheus correlation). None when
    # disabled — the per-pod loop and ceph drain guard on it.
    state_backup: Any = None
    alert_feed: Any = None
    # Optional LokiLogFeed (LogQL error sweep). None when disabled — the
    # per-pod loop and decision_context surface guard on it.
    loki_feed: Any = None
    # CPU limit extractor (summed container limits). Optional with a single-core
    # fallback so pre-existing ReconcileContext constructors keep working; the
    # real main()-wired callable normalizes cpu_pct against the pod's capacity.
    get_pod_cpu_limit: Callable[..., int] = lambda pod, container_name="": 1000


@dataclass
class CollectResult:
    """Outcome of the metric-collection phase."""

    runtime: str
    pod_items: List[dict] = field(default_factory=list)
    pod_metrics: Dict[str, dict] = field(default_factory=dict)
    node_conditions: Dict[str, dict] = field(default_factory=dict)
    current_keys: Set[str] = field(default_factory=set)
    collection_successful: bool = True
    collector_state: str = "HEALTHY"


@dataclass
class PreparedCycle:
    """State-model reconciliation before the per-pod loop."""

    current_keys: Set[str]
    pod_items: List[dict]


@dataclass
class PodLoopResult:
    """Counters produced by the per-pod evaluation loop."""

    pods_tracked: int = 0
    at_risk_count: int = 0
    cycle_plans: Dict[str, Any] = field(default_factory=dict)
    actions_executed: int = 0
    # R3-P3T1: per-source tally of the pods' blast-radius numbers
    # ({"kg": 12, "topology:replicas": 3, "none": 40}) — makes a dead KG or a
    # graph that holds no data visible instead of silently zero.
    blast_radius_sources: Dict[str, int] = field(default_factory=dict)


# ── Phase 1: runtime detection and metric collection ───────────────────────


def collect_metrics(ctx: ReconcileContext, cycle: int) -> CollectResult:
    """Detect the runtime and collect pod/container metrics."""
    global _warned_top_failed
    result = CollectResult(runtime=ctx.detect_runtime())
    logger.debug("Reconcile #%d: runtime=%s", cycle, result.runtime)

    current_keys: Set[str] = set()
    pod_metrics: Dict[str, dict] = {}
    node_conditions: Dict[str, dict] = {}
    pod_items: List[dict] = []

    try:
        if result.runtime == "docker":
            # Docker mode: discover containers and their metrics
            containers = ctx.discover_docker_containers()
            docker_metrics = ctx.collect_docker_metrics()

            pod_metrics = docker_metrics
            # For Docker, node_conditions is not applicable
            node_conditions = {}

            # An empty result is a *valid* result (no containers), not a
            # collection failure. Real failures (docker CLI unreachable) surface
            # as exceptions caught below -> DEGRADED -> keep last-known state.
            # Build list of container items with pod-like structure
            pod_items = []
            for container_id, info in containers.items():
                # Create a pod-like dict for processing
                # Use compose_project as namespace, or "docker" as default
                ns = info.get("compose_project", "docker") or "docker"
                name = info.get("name", container_id[:12])
                pod_key = f"{ns}/{name}"

                pod_items.append({
                    "metadata": {
                        "namespace": ns,
                        "name": name,
                        "creationTimestamp": info.get("created_at", ""),
                    },
                    "spec": {
                        "nodeName": "docker-host",
                    },
                    "status": {
                        "phase": "Running" if info.get("status") == "running" else "Succeeded" if info.get("status") == "exited" else "Unknown",
                        "containerStatuses": [{
                            "ready": info.get("healthy", True),
                            "restartCount": info.get("restart_count", 0),
                        }],
                    },
                    "_container_id": container_id,
                    "_docker_info": info,
                })
                current_keys.add(pod_key)
        else:
            # Kubernetes mode: use kubectl commands
            rc_pods, pods_output, _ = ctx.run_cmd(
                ["kubectl", "top", "pods", "-A", "--no-headers"], timeout=10
            )
            if rc_pods != 0 and not kubectl_binary_missing() and not _warned_top_failed:
                # kubectl exists but `kubectl top` fails: the resource metrics
                # API (metrics-server) is likely down/absent. Warn once so the
                # gap is visible — tracking still works via `get pods`.
                _warned_top_failed = True
                logger.warning(
                    "kubectl top pods failed (rc=%s) but kubectl is present — "
                    "metrics-server / resource metrics API likely unavailable; "
                    "per-pod CPU/memory telemetry is empty until it recovers.",
                    rc_pods,
                )
            pod_metrics = ctx.collect_top_metrics(pods_output) if rc_pods == 0 else {}

            rc_nodes, nodes_output, _ = ctx.run_cmd(
                ["kubectl", "top", "nodes", "--no-headers"], timeout=10
            )
            ctx.collect_top_nodes(nodes_output) if rc_nodes == 0 else {}

            pods_json = ctx.get_pods_json()

            rc_nodes_json, nodes_json_output, _ = ctx.run_cmd(
                ["kubectl", "get", "nodes", "-o", "json"], timeout=10
            )
            if rc_nodes_json == 0 and nodes_json_output:
                try:
                    node_conditions = ctx.get_node_conditions(json.loads(nodes_json_output))
                except json.JSONDecodeError:
                    pass

            pod_items = pods_json.get("items", [])

            # Ghost pods (Terminating / dead-RS leftovers) are removed from the
            # raw items BEFORE evaluation so they are never scored, remediated
            # or escalated. Detection uses the RS list (one kubectl call per
            # cycle); a failure to fetch RS degrades to "no ghosts" (safe: the
            # stuck-terminating signal still works without RS data).
            try:
                rs_json = ctx.get_rs_json()
            except Exception:  # noqa: BLE001 - ghost detection must not fail collect
                rs_json = {"items": []}
            if not isinstance(rs_json, dict):
                rs_json = {"items": []}
            # Derive the dead-RS set once for the whole batch: is_pod_ghost
            # would otherwise rescan the full RS list for every pod.
            from predictive_agent.pod_collection import get_ghost_replicasets

            ghost_rs = get_ghost_replicasets(rs_json)
            pod_items = [
                pod for pod in pod_items
                if not ctx.is_pod_ghost(pod, rs_json, ghost_rs)
            ]

            # An empty pod list is a valid collection result (no pods match
            # the selectors), not a failure. Real failures (kubectl unreachable)
            # surface as exceptions caught below -> DEGRADED -> keep last-known.
            # Track current pod keys for cleanup
            for pod in pod_items:
                ns = ctx.get_pod_namespace(pod)
                name = ctx.get_pod_name(pod)
                if not ctx.should_skip_namespace(ns):
                    # Don't track completed Job/CronJob pods — they don't need monitoring
                    phase = pod.get("status", {}).get("phase", "")
                    if phase == "Succeeded":
                        continue
                    owner_refs = pod.get("metadata", {}).get("ownerReferences", [])
                    if any(ref.get("kind") in ("Job", "CronJob") for ref in owner_refs):
                        continue
                    # Explicitly excluded pods (KubeVirt virt-launcher VM pods or
                    # annotations/labels opted out) are not tracked at all.
                    if ctx.is_pod_excluded(pod):
                        continue
                    current_keys.add(f"{ns}/{name}")
    except Exception as e:  # noqa: BLE001 - collection must degrade, not crash
        # Collection failed with exception
        logger.warning("Collection failed with exception: %s", e)
        result.collection_successful = False

    result.pod_items = pod_items
    result.pod_metrics = pod_metrics
    result.node_conditions = node_conditions
    result.current_keys = current_keys

    # Update collector state based on collection result (P4)
    if result.collection_successful:
        ctx.record_successful_collection()
        logger.debug("Reconcile #%d: collector state = HEALTHY", cycle)
    else:
        ctx.record_collection_failure()
        logger.debug("Reconcile #%d: collector state = %s", cycle, ctx.get_collector_state())
    result.collector_state = ctx.get_collector_state()
    # Self-health: sustained collector degradation emails once per streak
    # (single DEGRADED cycles are transient kubectl noise; /ready 503 does
    # not restart the pod, so nothing else would surface a long streak).
    _get_self_health(ctx)[1].cycle(result.collector_state)

    return result


# ── Phase 2: reconcile the state model with collected reality ───────────────


def prepare_state_model(
    ctx: ReconcileContext,
    cycle: int,
    collector_state: str,
    current_keys: Set[str],
    pod_items: List[dict],
) -> PreparedCycle:
    """Apply DEGRADED keep-last-known semantics and finalize removed pods."""
    # In degraded mode with no new data, don't remove pods - use last-known state
    if collector_state == "DEGRADED" and not current_keys:
        # Keep all existing pods, don't remove any
        logger.info("Reconcile #%d: DEGRADED mode - keeping %d last-known pods",
                    cycle, len(ctx.state_model.pods))
        current_keys = set(ctx.state_model.pods.keys())

    # Finalize removed containers/pods
    removed_keys = set(ctx.state_model.pods.keys()) - current_keys
    for pod_key in removed_keys:
        # Parse pod_key to get namespace and name
        parts = pod_key.split("/", 1)
        if len(parts) == 2:
            ns, name = parts
            tracker = ctx.state_model.pods.get(pod_key)
            if tracker and tracker.state != "FAILED":
                # Record final transition to FAILED
                ctx.state_model.markov.record_transition(tracker.state, "FAILED")
            logger.info("Finalizing removed container/pod: %s", pod_key)
            # Remove from state model
            if pod_key in ctx.state_model.pods:
                del ctx.state_model.pods[pod_key]
            if ctx.remediation_manager is not None:
                ctx.remediation_manager.clear_pending(pod_key)
            # Also remove stale prediction to prevent memory leak
            if ctx.predictor is not None and pod_key in ctx.predictor._predictions:
                del ctx.predictor._predictions[pod_key]
            # Auto-resolve: close any firing risk alert for the removed pod.
            if pod_key in ctx.risk_firing:
                ctx.risk_firing.discard(pod_key)
                ctx.risk_fired_at.pop(pod_key, None)
                ctx.risk_below_streak.pop(pod_key, None)
                ctx.last_resolve_at[pod_key] = time.time()
                # Close silently if we never alerted on the pod (orphan guard).
                notify_closed = pod_key in ctx.risk_notified
                ctx.risk_notified.discard(pod_key)
                if ctx.notifier is not None and notify_closed:
                    try:
                        ctx.notifier.notify(
                            alert_type="plan",
                            pod_name=pod_key,
                            risk_score=0.0,
                            action_taken="",
                            details="Pod no longer present — incident resolved",
                            status="resolved",
                        )
                    except Exception:  # noqa: BLE001
                        pass
            # Clean up LLM analysis cache entry for removed pod
            ctx.llm_analysis_cache.pop(pod_key, None)
            ctx.llm_in_flight.discard(pod_key)

    # In degraded mode with no new data, populate pod_items from existing state
    if collector_state == "DEGRADED" and not pod_items:
        logger.info("Reconcile #%d: DEGRADED mode - running predictions on %d last-known pods",
                    cycle, len(ctx.state_model.pods))
        for pod_key, tracker in ctx.state_model.pods.items():
            # Reconstruct a minimal pod dict for processing
            parts = pod_key.split("/", 1)
            if len(parts) == 2:
                ns, name = parts
                pod_items.append({
                    "metadata": {
                        "namespace": ns,
                        "name": name,
                        "creationTimestamp": "",
                    },
                    "spec": {
                        "nodeName": getattr(tracker, "node_name", "unknown"),
                    },
                    "status": {
                        "phase": "Unknown",
                        "containerStatuses": [{
                            "ready": getattr(tracker, "container_ready", True),
                            "restartCount": getattr(tracker, "restart_count", 0),
                        }],
                    },
                    "_degraded_mode": True,  # Marker for degraded mode processing
                })

    return PreparedCycle(current_keys=current_keys, pod_items=pod_items)


# ── Phase 3: per-pod evaluation loop ────────────────────────────────────────


def _node_pod_counts(pod_items: List[dict]) -> Dict[str, int]:
    """node name -> number of collected pods scheduled on it.

    Feeds the shared-node leg of the blast-radius topology fallback. Counted
    once per cycle from the pods already collected — no extra API call.
    """
    counts: Dict[str, int] = {}
    for pod in pod_items:
        node = (pod.get("spec", {}) or {}).get("nodeName", "")
        if node:
            counts[node] = counts.get(node, 0) + 1
    return counts


def _resolve_blast_radius(
    ctx: "ReconcileContext",
    pod_key: str,
    *,
    replicas: int = 0,
    node_name: str = "",
    node_pod_counts: Optional[Dict[str, int]] = None,
    workload: str = "",
) -> Tuple[int, str]:
    """Per-pod blast radius: KG first, observed cluster topology second.

    Returns ``(radius, source)`` where ``source`` is one of the
    ``kg_integration.SOURCE_*`` tags (``"kg"`` when the graph answered,
    ``"topology:replicas"`` / ``"topology:shared_node"`` /
    ``"topology:service_dependencies"`` for the fallback, ``"none"`` for a
    genuine zero). Tagging the source is the point: a 0 from a dead KG and a 0
    from a pod with no dependents are different facts and were previously
    indistinguishable — which is how the live graph's data never reached the
    risk score.

    Never raises: the KG query, the topology estimate and the env parse are all
    best-effort, and a failure degrades to ``(0, "none")`` — the reconcile loop
    must keep running whatever the graph does.
    """
    try:
        shared = 0
        if node_name and node_pod_counts:
            # minus one: the pod itself is not its own dependent.
            shared = max(0, int(node_pod_counts.get(node_name, 0)) - 1)
        resolved = kg_integration.resolve_blast_radius(
            pod_key,
            ctx.kg_client,
            replicas=replicas,
            shared_node_pods=shared,
            known_dependencies=kg_integration.get_known_service_dependencies(),
            workload=workload,
            node_name=node_name,
        )
        return int(resolved.radius), str(resolved.source)
    except Exception:  # noqa: BLE001 - impact signal must never break the loop
        logger.debug("Blast-radius resolution failed for %s", pod_key, exc_info=True)
        return 0, kg_integration.SOURCE_NONE


def _loki_log_error_count(ctx, ns: str, name: str) -> float:
    """Pod's log-error count from the Loki sweep for the decision_context.

    Returns 0.0 when the feed is disabled or the pod is absent from the
    sweep result; never raises so the audit trail cannot break reconcile.
    """
    loki_feed = getattr(ctx, "loki_feed", None)
    if loki_feed is None:
        return 0.0
    try:
        return float(loki_feed._pod_errors.get((ns, name), 0.0))
    except Exception:  # noqa: BLE001
        return 0.0


def _emit_decision_surfaces(
    pod_key: str,
    result: Any,
    threshold: float,
    action: str,
    rationale: str,
    markov_state: str,
    tracker: Any,
    restart_rate: float,
    log_error_rate: float,
    loki_log_errors: float = 0.0,
    blast_radius: int = 0,
    blast_radius_source: str = "",
) -> None:
    """Emit the P5 audit events for one remediation decision (best-effort).

    ``cog``/``risk_decision`` records WHY (score vs threshold, chosen action,
    short rationale); ``ctx``/``decision_context`` records ON WHAT STATE (the
    signals the decision consumed). Both go through
    :func:`predictive_agent.log_surfaces.record`, so they land on the package
    logger *and* in the ring buffer backing ``GET /trace/<pod_key>``. Every
    failure is swallowed here — the audit trail must never break reconcile.
    ``loki_log_errors`` is the pod's log-error count from the Loki sweep (0
    when the feed is disabled or the pod is absent from the result).
    ``blast_radius`` / ``blast_radius_source`` record the fleet-impact number
    the decision consumed *and where it came from* (``kg`` vs a
    ``topology:*`` fallback vs ``none``), so an operator reading /trace can tell
    an authoritative graph answer from an estimate.
    """
    try:
        log_surfaces.record(
            pod_key, "cog", "risk_decision",
            risk_score=float(getattr(result, "risk_score", 0.0)),
            threshold=float(threshold),
            action=action,
            rationale_short=str(rationale)[:160],
        )
    except Exception:  # noqa: BLE001
        pass
    try:
        log_surfaces.record(
            pod_key, "ctx", "decision_context",
            markov_state=markov_state,
            memory_pct=float(getattr(tracker, "memory_pct", 0.0)),
            cpu_pct=float(getattr(tracker, "cpu_pct", 0.0)),
            kalman_memory_trend=float(getattr(tracker, "memory_trend", 0.0)),
            restart_rate=float(restart_rate),
            log_error_rate=float(log_error_rate),
            log_errors=float(loki_log_errors),
            blast_radius=int(blast_radius),
            blast_radius_source=str(blast_radius_source),
        )
    except Exception:  # noqa: BLE001
        pass


def evaluate_pods(
    ctx: ReconcileContext,
    cycle: int,
    runtime: str,
    pod_items: List[dict],
    pod_metrics: Dict[str, dict],
    node_conditions: Dict[str, dict],
    current_keys: Set[str],
) -> PodLoopResult:
    """Run the per-pod OPA gate -> state update -> predict -> remediate loop."""
    del current_keys  # kept for signature symmetry; loop uses ctx state
    out = PodLoopResult()
    pods_tracked = 0
    at_risk_count = 0
    cycle_plans: dict = {}
    actions_executed_this_cycle = 0
    # RS list for ghost detection — fetched lazily on first use, then reused
    # for the whole cycle (see note at the loop). None = not fetched yet.
    ghost_rs_json: Optional[dict] = None
    ghost_rs: Set[str] = set()
    # Flood guard (2026-11-19): escalated pods are aggregated per reconcile
    # cycle and emitted as ONE remediation_exhausted summary, throttled 600s,
    # instead of one webhook per pod.
    escalated_this_cycle: list = []
    # Pod keys processed this cycle — used at the end to prune stale cached
    # predictions and notify-throttle stamps (bounded-memory hygiene).
    active_pod_keys: set = set()
    # Blast-radius topology fallback inputs (R3-P3T1), derived once per cycle
    # from data already collected — no extra kubectl/API call. Node co-tenancy
    # is a Kubernetes concept only: in docker mode every container reports the
    # same pseudo-node ("docker-host"), so counting it would invent a
    # relationship between unrelated containers.
    node_pod_counts: Dict[str, int] = (
        {} if runtime == "docker" else _node_pod_counts(pod_items)
    )
    # How many pods got their impact number from which source (observability:
    # a graph that holds no data shows up as zero "kg" entries here, and a
    # genuinely unimpacting fleet as "none").
    blast_radius_sources: Dict[str, int] = {}

    for pod in pod_items:
        # Ghost pods (Terminating / dead-RS leftovers) are excluded from the
        # evaluate loop entirely — defense-in-depth after collect filtering
        # (see collect_metrics). They are not actionable; scoring/escalating
        # them re-triggers escalations for leftovers from old revisions.
        # Explicit ReuseTask (2026-11-24): fetch the ReplicaSet list ONCE per
        # cycle, not per pod. get_rs_json re-parses the full RS JSON (9.47MB)
        # on every call (run_cmd only caches the raw stdout string), which
        # cost ~169ms/pod -> 82.9s of the 117s reconcile if called in the
        # loop. Hoisting mirrors the collect-phase pattern at line 255.
        if ghost_rs_json is None and pod_items:
            try:
                ghost_rs_json = ctx.get_rs_json()
            except Exception:  # noqa: BLE001 - ghost detection must not fail
                ghost_rs_json = {"items": []}
            # Derived once here as well (see the RS hoist above): recomputing
            # the dead-RS set per pod rescanned 764 entries 1,004x/cycle.
            from predictive_agent.pod_collection import get_ghost_replicasets

            ghost_rs = get_ghost_replicasets(ghost_rs_json)
        if ctx.is_pod_ghost(pod, ghost_rs_json, ghost_rs):
            continue
        # Handle degraded mode pods (use existing tracker data)
        if pod.get("_degraded_mode"):
            ns = pod.get("metadata", {}).get("namespace", "default")
            name = pod.get("metadata", {}).get("name", "unknown")
            pod_key = f"{ns}/{name}"
            active_pod_keys.add(pod_key)
            node_name = pod.get("spec", {}).get("nodeName", "unknown")

            # Get existing tracker to use its data
            tracker = ctx.state_model.pods.get(pod_key)
            if tracker is None:                # Skip if no tracker exists
                continue

            # Use existing tracker values (no new collection in degraded mode)
            restart_count = getattr(tracker, "restart_count", 0)
            cpu_m = getattr(tracker, "cpu_m", 0)
            memory_mib = getattr(tracker, "memory_mib", 0)
            memory_limit_mib = getattr(tracker, "memory_limit_mib", 0)
            cpu_limit_m = getattr(tracker, "cpu_limit_m", 1000)
            mem_pressure = False  # No node pressure info in degraded mode
            disk_pressure = False
            pod_phase = "Unknown"
            container_ready = getattr(tracker, "container_ready", True)
            wait_state = None
            terminated = False
            terminated_reason = None
            pod_scheduled = True
            log_errors = 0  # Can't collect logs in degraded mode
        elif runtime == "docker":
            # Docker: use _docker_info
            ns = pod.get("metadata", {}).get("namespace", "docker")
            name = pod.get("metadata", {}).get("name", "")
            container_id = pod.get("_container_id", "")
            docker_info = pod.get("_docker_info", {})

            # For Docker, skip namespace filtering
            # but respect watch selectors if configured
            selectors = ctx.get_watch_selectors()
            if selectors.get("runtime") == "docker":
                # Check if container matches selectors
                if not ctx.matches_docker_selectors(docker_info, selectors):
                    continue

            pod_key = f"{ns}/{name}"

            # Get restart count from Docker info
            restart_count = docker_info.get("restart_count", 0)

            # Get metrics from docker stats (keyed by container id)
            metrics = pod_metrics.get(container_id[:12], {})
            cpu_m = metrics.get("cpu_m", 0)
            memory_mib = metrics.get("memory_mib", 0)

            # Get memory limit from Docker inspect info
            memory_limit_mib = ctx.get_container_memory_limit(pod.get("_docker_info", {}))
            # CPU limit: docker pods carry no k8s-style resource limits; the
            # default single-core fallback applies via get_pod_cpu_limit.
            cpu_limit_m = ctx.get_pod_cpu_limit(pod)

            # Docker has no node pressure (single host)
            mem_pressure = False
            disk_pressure = False
            node_name = "docker-host"

            # Pod-style status signals derived from the rich container_info
            # dict (get_container_status_signals expects raw `docker inspect`
            # JSON and so saw every docker pod as Running/ready).
            status_signals = docker_status_signals(docker_info)
            pod_phase = status_signals["pod_phase"]
            container_ready = status_signals["container_ready"]
            wait_state = status_signals["wait_state"]
            terminated = status_signals["terminated"]
            terminated_reason = status_signals["terminated_reason"]
            pod_scheduled = True  # Docker containers are always scheduled

            # Collect log errors from Docker logs
            log_errors = 0
            if pod_phase not in config.SKIP_LOGS_STATUSES and name:
                # Try to get logs from the container
                rc_logs, logs_output, _ = ctx.run_cmd(
                    ["docker", "logs", name, "--tail=50"],
                    timeout=5,
                )
                if rc_logs == 0:
                    log_errors = ctx.count_log_errors(logs_output)
        else:
            # Kubernetes mode
            ns = ctx.get_pod_namespace(pod)
            name = ctx.get_pod_name(pod)

            if ctx.should_skip_namespace(ns):
                continue

            # Excluded pods (KubeVirt virt-launcher VM pods or opted-out pods)
            # must not enter evaluation either: the per-pod loop iterates the
            # raw pod_items, so the collect-phase current_keys exclusion alone
            # is insufficient — without this, excluded pods are still scored,
            # LLM-analyzed and escalated (see remediation_exhausted on hourly
            # VM restart cycles).
            if ctx.is_pod_excluded(pod):
                continue

            pod_key = f"{ns}/{name}"
            restart_count = ctx.get_pod_restart_count(pod)

            # Get metrics from kubectl top
            metrics = pod_metrics.get(pod_key, {})
            cpu_m = metrics.get("cpu_m", 0)
            memory_mib = metrics.get("memory_mib", 0)

            # Get memory limit from pod spec
            memory_limit_mib = ctx.get_pod_memory_limit(pod)

            # Get CPU limit from pod spec (summed across containers)
            cpu_limit_m = ctx.get_pod_cpu_limit(pod)

            # Get node pressure
            node_name = pod.get("spec", {}).get("nodeName", "")
            mem_pressure, disk_pressure = ctx.get_node_pressure(node_conditions, node_name)

            # Get pod status signals (phase, container ready, wait state, etc.)
            status_signals = ctx.get_pod_status_signals(pod)
            pod_phase = status_signals["pod_phase"]
            container_ready = status_signals["container_ready"]
            wait_state = status_signals["wait_state"]
            terminated = status_signals["terminated"]
            terminated_reason = status_signals["terminated_reason"]
            pod_scheduled = status_signals["pod_scheduled"]

            # Collect log errors (skip for certain statuses to save API calls).
            # Optimization (2026-11-24): only fetch logs when a container is
            # not-ready (live problem) or restarted within LOG_FETCH_WINDOW_MINUTES.
            # A pod with restartCount>0 from days ago (e.g. csi-nfs 26
            # restarts/66d) no longer triggers a kubectl logs subprocess every
            # cycle — stale restarts are captured by restart_rate already, and
            # fetching for all candidates (343 cluster-wide incl. 225 Succeeded
            # leftovers) pushed reconcile to 75s > 60s interval.
            log_errors = 0
            if pod_phase not in config.SKIP_LOGS_STATUSES:
                container_statuses = pod.get("status", {}).get("containerStatuses", [])
                for cs in container_statuses:
                    if cs.get("ready", False) is False or (
                        cs.get("restartCount", 0) > 0
                        and container_restarted_recently(
                            cs, window_minutes=config.LOG_FETCH_WINDOW_MINUTES
                        )
                    ):
                        rc_logs, logs_output, _ = ctx.run_cmd(
                            ["kubectl", "logs", "-n", ns, name, "--tail=50"],
                            timeout=5,
                        )
                        if rc_logs == 0:
                            log_errors = ctx.count_log_errors(logs_output)
                        break

        # Skip completed Job/CronJob pods and Succeeded pods — they don't need monitoring
        if pod_phase == "Succeeded":
            continue
        if runtime != "docker":
            owner_refs = pod.get("metadata", {}).get("ownerReferences", [])
            if any(ref.get("kind") in ("Job", "CronJob") for ref in owner_refs):
                continue

        # ─── OPA pod-security gate (fail-open) ────────────────────────────
        # Deny only on an explicit allow=False. Any error, unreachable OPA,
        # or policy_check_failed marker → allow (never break the reconcile loop).
        if ctx.policy_engine is not None:
            try:
                decision = ctx.policy_engine.check_pod_security(pod)
                if decision.get("result", {}).get("allow") is False:
                    logger.info("OPA denied pod %s: %s", pod_key,
                                 decision.get("violation"))
                    continue
            except Exception:  # noqa: BLE001
                logger.debug("OPA pod security check failed for %s", pod_key)

        # Update state model (skip for degraded mode - use existing tracker)
        if pod.get("_degraded_mode"):
            # In degraded mode, use existing tracker without updating
            tracker = ctx.state_model.pods.get(pod_key)
            if tracker is None:
                continue
        else:
            tracker = ctx.state_model.update_pod(
                namespace=ns,
                name=name,
                memory_mib=memory_mib,
                memory_limit_mib=memory_limit_mib,
                cpu_m=cpu_m,
                restart_count=restart_count,
                log_errors=log_errors,
                node_pressure=mem_pressure,
                node_disk_pressure=disk_pressure,
                node_name=node_name if runtime != "docker" else "docker-host",
                created_at=pod.get("metadata", {}).get("creationTimestamp", ""),
                cpu_limit_m=cpu_limit_m,
            )
        pods_tracked += 1

        # Deployment-aware pod state (P1): resolve the owning Deployment and its
        # replica count from the pod's ownerReferences + the RS JSON already
        # fetched this cycle for ghost detection. Fed back into the tracker so
        # RolloutRestartAction and the canary widening leg can see deployment
        # context without a second kubectl call. Docker pods / unknown owners
        # keep the backward-compatible defaults ("", 1).
        if runtime != "docker":
            tracker.deployment, tracker.replicas = get_pod_deployment(pod, ghost_rs_json)

        # Learn from last cycle's remediation: pair the (state, action) pairs
        # recorded then with this cycle's now-observed pod state, before this
        # cycle's remediation is itself recorded as new pending feedback.
        if ctx.remediation_manager is not None:
            ctx.remediation_manager.record_observations({pod_key: tracker.state})

        # Generate prediction
        if ctx.predictor is not None:
            markov_state = tracker.state
            markov_p_critical = 0.0
            markov_p_failed = 0.0
            if ctx.state_model.markov:
                transitions = ctx.state_model.markov.predict(markov_state, steps=1)
                markov_p_critical = transitions.get("CRITICAL", 0.0)
                markov_p_failed = transitions.get("FAILED", 0.0)

            # Calculate restart rate per hour from pod age (not raw count)
            ct = pod.get("metadata", {}).get("creationTimestamp", "")
            if ct:
                try:
                    pod_age_s = (datetime.now(timezone.utc) - datetime.fromisoformat(
                        ct.replace("Z", "+00:00")
                    )).total_seconds()
                except ValueError:
                    pod_age_s = 3600
            else:
                pod_age_s = 3600
            restart_rate = restart_count / max(pod_age_s / 3600, 1.0)  # restarts per hour
            log_error_rate = log_errors / 60.0  # Approximate per-minute rate

            # Blast radius (R3-P3T1): knowledge graph first, then a fallback
            # derived from observed cluster topology — the deployment's replica
            # scale (tracker.replicas, resolved from the RS JSON), pods
            # co-scheduled on the same node, and operator-declared service
            # dependencies. A nonzero KG answer always wins, so graph data is
            # never masked; the fallback keeps the impact signal from silently
            # degrading to 0 while the KG is down or holds no node for the pod.
            # Non-fatal by contract: any failure yields (0, "none").
            blast_radius, blast_radius_source = _resolve_blast_radius(
                ctx,
                pod_key,
                replicas=int(getattr(tracker, "replicas", 1) or 1),
                node_name=node_name,
                node_pod_counts=node_pod_counts,
                workload=str(getattr(tracker, "deployment", "") or ""),
            )
            # Tag the source on the tracker (and the audit surface below) so
            # the number is never an unexplained 0.
            tracker.blast_radius = blast_radius
            tracker.blast_radius_source = blast_radius_source
            blast_radius_sources[blast_radius_source] = (
                blast_radius_sources.get(blast_radius_source, 0) + 1
            )

            result = ctx.predictor.predict(
                pod_key=pod_key,
                memory_pct=tracker.memory_pct,
                memory_trend_mib_per_min=tracker.memory_trend,
                memory_limit_mib=memory_limit_mib,
                memory_mib=memory_mib,
                cpu_pct=tracker.cpu_pct,
                restart_rate_per_hr=restart_rate,
                log_error_rate_per_min=log_error_rate,
                node_memory_pressure=mem_pressure,
                node_disk_pressure=disk_pressure,
                markov_state=markov_state,
                markov_p_critical=markov_p_critical,
                markov_p_failed=markov_p_failed,
                cpu_trend_m_per_min=tracker.cpu_trend,
                cpu_limit_m=cpu_limit_m,
                # 0 from get_pod_cpu_limit means NO limit declared, not a
                # 0m ceiling; without this, risk.py and classify_state score
                # a legal burst against a synthetic 1000m core (live case:
                # prometheus, no requests/limits, 125% "of a fake core" ->
                # 0.71). Degraded-mode trackers keep their last-known truth.
                cpu_limit_known=bool(
                    cpu_limit_m and cpu_limit_m > 0
                ) if not pod.get("_degraded_mode")
                else getattr(tracker, "cpu_limit_known", True),
                memory_anomaly_score=tracker.memory_anomaly_score,
                cpu_anomaly_score=tracker.cpu_anomaly_score,
                blast_radius=blast_radius,
                pod_phase=pod_phase,
                container_ready=container_ready,
                wait_state=wait_state,
                terminated=terminated,
                terminated_reason=terminated_reason,
                pod_scheduled=pod_scheduled,
            )

            # AlertWatch: a firing cluster alert for this namespace nudges the
            # risk score up so per-pod signals and Alertmanager agree. The feed
            # is optional and never raises.
            #
            # Lifecycle notifications are gated on the *self-signal* score
            # (before the feed boost): a namespace-wide alert must not fabricate
            # a per-pod incident. Otherwise every pod in an alerting namespace
            # fires on the boost and later emits a "resolved" when the cluster
            # alert clears — the mass resolve flood observed live.
            self_score = result.risk_score
            alert_feed = getattr(ctx, "alert_feed", None)
            if alert_feed is not None:
                try:
                    boost = alert_feed.pod_boost(ns, name)
                    if boost > 0:
                        result.risk_score = min(1.0, result.risk_score + boost)
                except Exception:  # noqa: BLE001 - feed must never break the loop
                    pass

            # LokiLogFeed: a pod logging errors at/above the sweep threshold
            # nudges the risk score up so log-level signals (which the
            # resource model cannot see) agree with per-pod risk. Optional,
            # never raises.
            loki_feed = getattr(ctx, "loki_feed", None)
            if loki_feed is not None:
                try:
                    lboost = loki_feed.pod_boost(ns, name)
                    if lboost > 0:
                        result.risk_score = min(1.0, result.risk_score + lboost)
                except Exception:  # noqa: BLE001 - feed must never break the loop
                    pass

            now_ts = time.time()
            below_cutoff = self_score < (
                ctx.predictor.risk_threshold - config.RESOLVE_HYSTERESIS
            )
            if self_score >= ctx.predictor.risk_threshold:
                at_risk_count += 1
                ctx.risk_below_streak[pod_key] = 0
                # Cooldown: a pod that just resolved and re-crosses the
                # threshold within RESOLVE_COOLDOWN_S is threshold jitter, not a
                # new incident. Do not re-open the lifecycle — otherwise every
                # dip would emit a fresh "resolved", flooding room.
                in_cooldown = (
                    pod_key in ctx.last_resolve_at
                    and now_ts - ctx.last_resolve_at[pod_key] < config.RESOLVE_COOLDOWN_S
                )
                if not in_cooldown:
                    ctx.risk_firing.add(pod_key)
                    ctx.risk_fired_at.setdefault(pod_key, now_ts)
                # Surface the planned intervention sequence for operator visibility.
                # This only *plans* (no execution); the REM-8 block below executes
                # via plan_and_execute using the same model and pod state.
                if ctx.remediation_manager is not None:
                    try:
                        cycle_plans[pod_key] = ctx.remediation_manager.plan_remediation(
                            tracker.state, config.PLANNING_HORIZON
                        )
                    except Exception:  # noqa: BLE001
                        pass
                # Notify operators of the planned remediation (throttled per pod).
                if ctx.remediation_manager is not None and ctx.notifier is not None:
                    try:
                        plan = cycle_plans.get(pod_key)
                        if plan and not in_cooldown and any(s["action"] != "none" for s in plan["steps"]):
                            actions = [s["action"] for s in plan["steps"] if s["action"] != "none"]
                            sig = ",".join(actions)
                            last = ctx.last_plan_notify.get(pod_key)
                            now_ts = time.time()
                            if last is None or last[0] != sig or (now_ts - last[1]) > 300:
                                ctx.notifier.notify(
                                    alert_type="plan",
                                    pod_name=pod_key,
                                    risk_score=result.risk_score,
                                    action_taken=";".join(actions),
                                    details=(
                                        f"planned horizon={plan['horizon']}: {actions} | "
                                        + " ".join(
                                            s["rationale"]
                                            for s in plan["steps"]
                                            if s["action"] != "none" and s.get("rationale")
                                        )
                                    ),
                                )
                                ctx.last_plan_notify[pod_key] = (sig, now_ts)
                                # The incident lifecycle is now operator-visible:
                                # a later resolve closes exactly this alert.
                                ctx.risk_notified.add(pod_key)
                    except Exception:  # noqa: BLE001
                        pass
                # Use WARNING for high risk, INFO for moderate risk to reduce log spam
                if result.risk_score >= 0.7:
                    logger.warning(
                        "Pod %s at risk: score=%.2f ttf=%s state=%s mem=%.1f%% cpu=%.1f%%",
                        pod_key, result.risk_score, result.ttf_minutes, markov_state,
                        tracker.memory_pct, tracker.cpu_pct,
                    )
                else:
                    logger.info(
                        "Pod %s elevated risk: score=%.2f state=%s",
                        pod_key, result.risk_score, markov_state,
                    )

                # LLM analysis for high-risk pods — runs in a background
                # thread so a slow/unreachable LLM never blocks the reconcile
                # loop. Capped to MAX_PODS_PER_CYCLE concurrent analyses.
                if (ctx.llm_analyzer is not None
                        and result.risk_score >= config.LLM_ANALYSIS_THRESHOLD
                        and len(ctx.llm_in_flight) < config.MAX_PODS_PER_CYCLE):
                    now_ts = time.time()
                    last_analysis = ctx.llm_analysis_cache.get(pod_key, 0)
                    if (now_ts - last_analysis >= config.LLM_ANALYSIS_TTL
                            and pod_key not in ctx.llm_in_flight):
                        ctx.llm_analysis_cache[pod_key] = now_ts
                        ctx.llm_in_flight.add(pod_key)

                        _spawn_llm_analysis(ctx, pod_key, ns, restart_count,
                                            result, markov_state, tracker,
                                            pod_phase)

                # ─── Remediation (REM-8) ────────────────────────────────
                results: list = []
                if ctx.remediation_manager is not None:
                    # Circuit breaker: cap actions executed this reconcile cycle.
                    remaining = (
                        max(0, config.MAX_ACTIONS_PER_RECONCILE - actions_executed_this_cycle)
                        if config.MAX_ACTIONS_PER_RECONCILE > 0
                        else None
                    )
                    # pod_state already has cpu_trend/memory_trend via Kalman filters
                    try:
                        if config.PLANNING_ENABLED:
                            # Default decision path: POMDP planner selects the
                            # intervention sequence that minimises expected
                            # P(FAILED); each step is still gated by SafetyPolicy,
                            # dry_run, and the action's own should_execute() guard.
                            results = ctx.remediation_manager.plan_and_execute(
                                current_state=tracker.state,
                                target=pod_key,
                                pod_state=tracker,
                                prediction=result,
                                risk_score=result.risk_score,
                                horizon=config.PLANNING_HORIZON,
                                max_actions=remaining,
                            )
                        else:
                            # Fallback: per-action reactive remediation.
                            results = ctx.remediation_manager.evaluate(
                                tracker, result, result.risk_score
                            )
                        at_risk = result.risk_score >= (
                            getattr(ctx.remediation_manager, "effective_risk_threshold", None)
                            or config.REMEDIATION_RISK_THRESHOLD
                        )
                        all_none = bool(
                            results
                            and all(getattr(r, "action", "none") == "none" for r in results)
                        )
                        # Crash-loop policy (#watch): if the planner suppressed an
                        # at-risk pod and the operator prefers visible churn over
                        # silence, force the reactive restart path (still respects
                        # SafetyPolicy cooldown + dry_run).
                        if config.CRASHLOOP_POLICY == "persist_restart" and at_risk and all_none:
                            try:
                                results = ctx.remediation_manager.evaluate(
                                    tracker, result, result.risk_score
                                )
                            except Exception as e:  # noqa: BLE001
                                logger.error("Forced remediation failed for %s: %s", pod_key, e)
                        for rem_result in results:
                            logger.info(
                                "Remediation: %s on %s — %s",
                                rem_result.action,
                                rem_result.target,
                                rem_result.message,
                            )
                            # Send notification for each remediation action
                            if ctx.notifier is not None and rem_result.success:
                                ctx.notifier.notify(
                                    alert_type="remediation",
                                    pod_name=pod_key,
                                    risk_score=result.risk_score,
                                    action_taken=rem_result.action,
                                    details=rem_result.message,
                                )
                        # Futile-remediation / crash-loop escalation (#watch): a
                        # pod that stays at-risk while the planner decides 'none'
                        # every cycle is escalated to a human instead of going
                        # silent. CRASHLOOP_POLICY=persist_restart avoids this by
                        # keeping the reactive restart path active.
                        # Closed loop: verification-hold futility is accrued by
                        # the manager itself (hold → note_remediation_outcome →
                        # remediation_exhausted), so a pod with a held result
                        # this cycle is skipped here to avoid double-counting.
                        _verify_held = any(
                            getattr(r, "outcome", "") == "held" for r in results
                        )
                        escalated, futile_n = (False, 0)
                        if not _verify_held:
                            escalated, futile_n = ctx.remediation_manager.note_remediation_outcome(
                                pod_key, at_risk, [getattr(r, "action", "none") for r in results]
                            )
                        if escalated:
                            logger.warning(
                                "Remediation exhausted for %s: %d consecutive at-risk "
                                "cycles with no beneficial action (likely a "
                                "deterministic crash-loop). Escalating to human.",
                                pod_key, futile_n,
                            )
                            # Aggregated + throttled: after an operator restart the
                            # in-memory futile counters reset, so a whole fleet can
                            # re-escalate at once. Emitting one webhook per pod there
                            # floods the alert channel (observed 2026-11-19: 85+ Matrix
                            # messages in minutes). Collect per cycle and flush a single
                            # summary notify below (throttled 600s).
                            escalated_this_cycle.append((pod_key, futile_n,
                                                         float(result.risk_score)))
                    except Exception as e:  # noqa: BLE001
                        logger.error("Remediation evaluation failed for %s: %s", pod_key, e)
                    # A1 natural-incident learning: a pod that WORSENED into
                    # CRITICAL/FAILED while no action was executed is a missed
                    # detection even when it was predicted — teach the decision
                    # model + calibration monitor the implicit "none" outcome.
                    # Before this, the learning loop only saw outcomes of
                    # executed actions, so an intervention-light steady state
                    # fed ZERO calibration samples / transitions back (both
                    # counters stayed at 0). Held/dedup results carry a real
                    # action name, so "action == none" keeps those pods out.
                    _no_action_taken = not results or all(
                        getattr(r, "action", "none") == "none" for r in results
                    )
                    if (
                        getattr(tracker, "state", None) != getattr(tracker, "prev_state", None)
                        and _no_action_taken
                    ):
                        try:
                            ctx.remediation_manager.note_inaction_outcome(
                                pod_key,
                                tracker.prev_state,
                                tracker.state,
                                float(getattr(result, "risk_score", 0.0)),
                            )
                        except Exception as e:  # noqa: BLE001
                            logger.debug(
                                "Inaction-outcome learning failed for %s: %s", pod_key, e
                            )

                # Shadow-mode validation: log the planner's recommendation
                # vs the actions that actually executed. Purely additive —
                # no execution, no state change. Only runs if a harness is set.
                if ctx.shadow_harness is not None:
                    try:
                        ctx.shadow_harness.observe(
                            pod_key,
                            tracker.state,
                            [r.action for r in results],
                            risk_score=result.risk_score,
                            prediction=result,
                        )
                    except Exception as e:  # noqa: BLE001
                        logger.debug("Shadow observe failed for %s: %s", pod_key, e)

                # Track executed actions for the circuit breaker.
                actions_executed_this_cycle += sum(
                    1 for r in results if getattr(r, "success", False)
                )

                # P6 bounded autonomy: destructive executions and review
                # deferrals are emitted to the notification channel (throttled
                # per pod), never silent.
                if ctx.notifier is not None:
                    for r in results:
                        kind = None
                        if getattr(r, "outcome", "") == "review_required":
                            kind = "review_required"
                        elif getattr(r, "action", "") == "node_cordon" and getattr(r, "success", False):
                            kind = "destructive_action"
                        if kind is None:
                            continue
                        try:
                            ts = time.time()
                            last = ctx.last_autonomy_notify.get(pod_key)
                            if last is None or last[0] != kind or (ts - last[1]) > 600:
                                ctx.notifier.notify(
                                    alert_type=kind,
                                    pod_name=pod_key,
                                    risk_score=result.risk_score,
                                    action_taken=getattr(r, "action", ""),
                                    details=(getattr(r, "message", "") or kind)[:400],
                                )
                                ctx.last_autonomy_notify[pod_key] = (kind, ts)
                        except Exception as e:  # noqa: BLE001
                            logger.debug("Autonomy notify failed for %s: %s", pod_key, e)

                # Closed loop: drain verification/hold/revert/canary outcome
                # alerts queued by the remediation manager (throttled per
                # target+kind like the autonomy alerts above; suppressed
                # repeats are dropped, not re-queued).
                if ctx.notifier is not None and getattr(
                    ctx.remediation_manager, "outcome_alerts", None
                ):
                    for ev in ctx.remediation_manager.outcome_alerts:
                        try:
                            ts = time.time()
                            throttle_key = f"{ev.get('target', '')}|{ev.get('kind', '')}"
                            last = ctx.last_autonomy_notify.get(throttle_key)
                            if last is None or (ts - last[1]) > 600:
                                ctx.notifier.notify(
                                    alert_type=ev.get("kind", "remediation"),
                                    pod_name=ev.get("target", pod_key),
                                    risk_score=ev.get("risk_score"),
                                    action_taken=ev.get("action", ""),
                                    details=(ev.get("details", "") or "")[:400],
                                )
                                ctx.last_autonomy_notify[throttle_key] = (
                                    ev.get("kind", ""), ts,
                                )
                        except Exception as e:  # noqa: BLE001
                            logger.debug(
                                "Outcome notify failed for %s: %s", ev.get("kind"), e
                            )
                    ctx.remediation_manager.outcome_alerts.clear()

                # P5 audit surfaces — cognitive (why) + contextual (state)
                # for the remediation decision just made. Best-effort: a
                # logging failure must never break the reconcile loop.
                _audit_action = "none"
                _audit_rationale = "planner returned no action"
                for _rem in results:
                    _rem_action = getattr(_rem, "action", "none")
                    if _rem_action and _rem_action != "none":
                        _audit_action = _rem_action
                        _audit_rationale = getattr(_rem, "message", "") or ""
                        break
                _emit_decision_surfaces(
                    pod_key, result,
                    getattr(ctx.predictor, "risk_threshold",
                            config.REMEDIATION_RISK_THRESHOLD),
                    _audit_action, _audit_rationale, markov_state, tracker,
                    restart_rate, log_error_rate,
                    loki_log_errors=_loki_log_error_count(ctx, ns, name),
                    blast_radius=blast_radius,
                    blast_radius_source=blast_radius_source,
                )

            # Auto-resolve (P0 lifecycle): a pod that previously fired a risk
            # alert and is now below the threshold closes the incident with a
            # "resolved" Alertmanager notification instead of leaving it
            # permanently firing. Only pods that actually fired are resolved.
            elif pod_key in ctx.risk_firing:
                # Sustained-recovery dwell: require the score to be clearly
                # below the threshold for RESOLVE_DWELL_CYCLES consecutive
                # cycles (a pod hovering/flapping around the boundary must
                # not emit a "resolved" on every dip).
                streak = ctx.risk_below_streak.get(pod_key, 0)
                streak = streak + 1 if below_cutoff else 0
                ctx.risk_below_streak[pod_key] = streak
                fired_at = ctx.risk_fired_at.get(pod_key, now_ts)
                long_enough = (now_ts - fired_at) >= config.RESOLVE_MIN_FIRING_S
                resolved = streak >= config.RESOLVE_DWELL_CYCLES and long_enough
                # Only close what we opened: an incident we never alerted on
                # (fire plan notify skipped) closes its lifecycle silently —
                # emitting a resolve for it is orphan Matrix noise.
                was_notified = pod_key in ctx.risk_notified
                if resolved:
                    ctx.risk_firing.discard(pod_key)
                    ctx.risk_fired_at.pop(pod_key, None)
                    ctx.risk_below_streak.pop(pod_key, None)
                    ctx.last_resolve_at[pod_key] = now_ts
                    ctx.risk_notified.discard(pod_key)
                notify_closed = resolved and was_notified
                if ctx.notifier is not None and notify_closed:
                    try:
                        ctx.notifier.notify(
                            alert_type="plan",
                            pod_name=pod_key,
                            risk_score=result.risk_score,
                            action_taken="",
                            details=(
                                f"Risk back below threshold ({ctx.predictor.risk_threshold:.2f}): "
                                f"score={result.risk_score:.2f} state={markov_state} — incident resolved"
                            ),
                            status="resolved",
                        )
                    except Exception:  # noqa: BLE001
                        pass
                # P5 audit surfaces for the below-threshold decision (nothing
                # to do / incident resolve path): action is "none" by design.
                _emit_decision_surfaces(
                    pod_key, result,
                    getattr(ctx.predictor, "risk_threshold",
                            config.REMEDIATION_RISK_THRESHOLD),
                    "none", "risk below threshold — no action",
                    markov_state, tracker, restart_rate, log_error_rate,
                    loki_log_errors=_loki_log_error_count(ctx, ns, name),
                    blast_radius=blast_radius,
                    blast_radius_source=blast_radius_source,
                )
    # ─── Deployment-aware failing-pod counts (P1) ──────────────────────────
    # Count, per deployment, the pods currently failing (state CRITICAL/FAILED
    # or restart_rate > 1.0) and write the tally onto every tracker of that
    # deployment. This runs AFTER the per-pod loop so a pod's own update
    # (update_pod -> state/restart_rate) is reflected before it is counted;
    # rollout_restart then requires failing_pods_in_deployment >= 2 to fire.
    if runtime != "docker":
        _set_deployment_failing_counts(ctx.state_model)

    # ─── Aggregated escalation notify (flood control) ───────────────────────
    # One remediation_exhausted summary per 600s window listing every pod that
    # escalated this cycle. An operator restart resets the (in-memory) futile
    # counters and makes the whole fleet re-escalate; without aggregation that
    # is N webhooks -> the Matrix room floods. Consumers still get the full
    # list, but as a single throttled message.
    if escalated_this_cycle and ctx.notifier is not None:
        try:
            ts = time.time()
            agg_key = "remediation_exhausted|aggregate"
            last = ctx.last_autonomy_notify.get(agg_key)
            if last is None or (ts - last[1]) > 600:
                pods_list = ", ".join(pk for pk, _, _ in escalated_this_cycle)
                max_risk = max((rs for _, _, rs in escalated_this_cycle), default=0.0)
                ctx.notifier.notify(
                    alert_type="remediation_exhausted",
                    pod_name=f"{len(escalated_this_cycle)} pods",
                    risk_score=max_risk,
                    action_taken="escalate",
                    details=(
                        f"{len(escalated_this_cycle)} pod(s) escalated: {pods_list}. "
                        "Consecutive at-risk cycles with no beneficial action "
                        "(likely deterministic crash-loops); restart yields no "
                        "durable P(FAILED) reduction."
                    ),
                )
                ctx.last_autonomy_notify[agg_key] = ("remediation_exhausted", ts)
        except Exception as e:  # noqa: BLE001
            logger.debug("Aggregated escalation notify failed: %s", e)

    # ─── Bounded-memory hygiene -------------------------------------------
    # Prune cached predictions and notify-throttle stamps for pods not seen
    # this cycle (removed/ghost). Without this both dicts grow unbounded on a
    # long-running operator and dead pods keep polluting the mean-confidence
    # metric. Throttle stamps older than an hour are always safe to drop.
    if ctx.predictor is not None and active_pod_keys:
        ctx.predictor.prune_predictions(active_pod_keys)
    _prune_autonomy_notify(ctx.last_autonomy_notify, time.time(), 3600)

    out.pods_tracked = pods_tracked
    out.at_risk_count = at_risk_count
    out.cycle_plans = cycle_plans
    out.actions_executed = actions_executed_this_cycle
    out.blast_radius_sources = blast_radius_sources
    if blast_radius_sources:
        logger.debug("Blast-radius sources this cycle: %s", blast_radius_sources)
    return out


def _set_deployment_failing_counts(state_model) -> None:
    """Write ``failing_pods_in_deployment`` on every tracked Deployment pod.

    A deployment's failing count is the number of its currently-tracked pods
    whose state is CRITICAL/FAILED or whose restart_rate exceeds 1.0. Trackers
    not owned by a Deployment (``deployment == ""``) keep their default count
    (1) so RolloutRestartAction stays inert without real deployment context.
    """
    counts: Dict[str, int] = {}
    for tracker in state_model.pods.values():
        if not tracker.deployment:
            continue
        if tracker.state in ("CRITICAL", "FAILED") or tracker.restart_rate > 1.0:
            counts[tracker.deployment] = counts.get(tracker.deployment, 0) + 1
    for tracker in state_model.pods.values():
        if tracker.deployment:
            tracker.failing_pods_in_deployment = counts.get(tracker.deployment, 0)


def _prune_autonomy_notify(
    stamps: dict, now: float, ttl_s: float = 3600
) -> None:
    """Drop notify-throttle stamps older than ttl_s.

    last_autonomy_notify is a module-level dict that lives for the operator's
    whole uptime; without pruning, stale keys for departed pods accumulate
    forever. Called once per reconcile.
    """
    for key in [k for k, _ in stamps.items()]:
        if now - stamps[key][1] > ttl_s:
            del stamps[key]


def _spawn_llm_analysis(
    ctx: ReconcileContext,
    pod_key: str,
    ns: str,
    restart_count: int,
    result: Any,
    markov_state: str,
    tracker: Any,
    pod_phase: str,
) -> None:
    """Spawn the background LLM-analysis thread for one at-risk pod."""
    # Capture loop-local values for the thread
    _risk = result.risk_score
    _ttf = result.ttf_minutes
    _conf = result.confidence
    _mstate = markov_state
    _mempct = tracker.memory_pct
    _cpupct = tracker.cpu_pct
    _memtrend = tracker.memory_trend
    _cputrend = tracker.cpu_trend
    _nsc = ns
    _rest = restart_count
    _phase = pod_phase
    _policy_engine = ctx.policy_engine
    _llm_analyzer = ctx.llm_analyzer
    _llm_in_flight = ctx.llm_in_flight

    def _run_llm_analysis(
        _pk=pod_key, _risk=_risk, _ttf=_ttf, _conf=_conf,
        _mstate=_mstate, _mempct=_mempct, _cpupct=_cpupct,
        _memtrend=_memtrend, _cputrend=_cputrend,
        _nsc=_nsc, _rest=_rest, _phase=_phase,
    ) -> None:
        # Counters live on the main module (tests assert on them after
        # reconcile returns) — resolve via a deferred import, which keeps
        # the original ``global _llm_calls`` runtime semantics.
        from predictive_agent import main as _main
        try:
            # OPA LLM-usage gate (fail-open): deny only on
            # explicit allow_llm=False; errors/OPA-down → allow.
            if _policy_engine is not None:
                llm_request = {"model": config.OLLAMA_MODEL,
                               "pod_key": _pk,
                               "risk_score": _risk}
                try:
                    decision = _policy_engine.check_llm_usage(llm_request)
                    if decision.get("result", {}).get("allow_llm") is False:
                        logger.info("OPA denied LLM analysis for %s: %s",
                                     _pk, decision.get("violation"))
                        return
                except Exception as e:  # noqa: BLE001
                    logger.debug("OPA LLM gate failed for %s: %s", _pk, e)
            analysis = _llm_analyzer.analyze(
                issue=(
                    f"Pod {_pk} at risk "
                    f"(score={_risk:.2f}, state={_mstate})"
                ),
                context=(
                    f"namespace={_nsc}, memory={_mempct:.1f}%, "
                    f"cpu={_cpupct:.1f}%, "
                    f"memory_trend={_memtrend:.2f} MiB/min, "
                    f"cpu_trend={_cputrend:.2f} m/min, "
                    f"restarts={_rest}, "
                    f"ttf={_ttf}min, "
                    f"phase={_phase}"
                ),
                prediction={
                    "risk_score": _risk,
                    "ttf_minutes": _ttf,
                    "confidence": _conf,
                    "markov_state": _mstate,
                    "memory_trend": _memtrend,
                },
            )
            with _main._llm_lock:
                _main._llm_calls += 1
            logger.info(
                "LLM analysis for %s: severity=%s action=%s",
                _pk,
                analysis.get("severity", "unknown"),
                analysis.get("action", "none"),
            )
        except Exception as e:  # noqa: BLE001
            with _main._llm_lock:
                _main._llm_errors += 1
            logger.debug("LLM analysis failed for %s: %s", _pk, e)
        finally:
            _llm_in_flight.discard(_pk)

    threading.Thread(
        target=_run_llm_analysis, daemon=True
    ).start()


# ── Phase 5: self-maintaining operator (review-gated canary rollback) ──────
# Lazily created per remediation-manager so tests that build ReconcileContext
# directly work unchanged; reset via reset_self_rollback().
_self_rollback_guard: SelfRollbackGuard | None = None


def _get_self_rollback_guard(ctx: "ReconcileContext") -> SelfRollbackGuard | None:
    """Return the module-level self-rollback guard for ctx's remediation manager.

    Rebuilt when the manager instance changes (tests re-wire components) or the
    notifier is swapped. ``None`` when there is no remediation manager — the
    guard needs its review gate.
    """
    global _self_rollback_guard
    manager = ctx.remediation_manager
    if manager is None:
        return None
    if (
        _self_rollback_guard is None
        or _self_rollback_guard.manager is not manager
        or _self_rollback_guard.notifier is not ctx.notifier
    ):
        _self_rollback_guard = SelfRollbackGuard(manager, notifier=ctx.notifier)
    return _self_rollback_guard


def reset_self_rollback() -> None:
    """Drop cached self-rollback state (tests / component re-wiring)."""
    global _self_rollback_guard
    _self_rollback_guard = None


def self_rollback_status() -> dict:
    """Guard status for /status-style introspection."""
    guard = _self_rollback_guard
    if guard is None:
        return {"enabled": rollback_enabled(), "status": "uninitialized"}
    return guard.status()


def apply_self_rollback_guard(ctx: "ReconcileContext") -> None:
    """Queue a review-gated operator rollback when the agent itself degrades.

    Bounded autonomy: this only ever *files a review* — the rollback is
    executed by a human-approved ``OperatorRollbackAction``, never here.
    Disabled (env ``OPERATOR_ROLLBACK_ENABLED``) it is a pure no-op, and any
    guard failure is logged and swallowed: a broken guard must never break the
    reconcile loop.
    """
    try:
        if not rollback_enabled():
            return
        guard = _get_self_rollback_guard(ctx)
        if guard is None:
            return
        result = guard.check(degraded=True)
        status = result.get("status", "error")
        if status == "review_required":
            logger.warning(
                "Self-rollback guard: status=%s review_id=%s signature=%s target_image=%s "
                "(approve via POST /review; nothing executed)",
                status, result.get("review_id"), result.get("signature"),
                result.get("target_image"),
            )
        else:
            logger.info(
                "Self-rollback guard: status=%s reason=%s", status, result.get("reason"),
            )
    except Exception as e:  # noqa: BLE001 - never break reconcile
        logger.warning("Self-rollback guard failed (ignored): %s", e)


# ── Phase 4: calibration drift guardrail ────────────────────────────────────


def apply_calibration_guardrail(ctx: ReconcileContext) -> None:
    """Flip the planner to reactive fallback on calibration drift (and back)."""
    if ctx.remediation_manager is None or ctx.remediation_manager.calibration_monitor is None:
        return
    monitor = ctx.remediation_manager.calibration_monitor
    drift = monitor.drift_detected()
    was_degraded = getattr(ctx.remediation_manager, "degraded", False)
    ctx.remediation_manager.degraded = drift
    if drift:
        # Phase 5 (self-maintaining operator): the degraded build may be the
        # problem — offer a review-gated rollback of the operator itself to
        # the last-good image. Never executes, never breaks reconcile.
        apply_self_rollback_guard(ctx)
        # Drift-aware reweighting (#10): unlearn potentially stale/misleading
        # transitions so the planner stops acting on outdated dynamics.
        try:
            removed = ctx.remediation_manager.decision_model.decay(config.DRIFT_DECAY_FACTOR)
            logger.info("Calibration drift: decayed %.1f transition-weight", removed)
        except Exception as e:  # noqa: BLE001
            logger.warning("Drift decay failed: %s", e)
        if not was_degraded and ctx.notifier is not None:
            ctx.notifier.notify(
                alert_type="calibration_drift",
                pod_name="decision-layer",
                risk_score=monitor.brier(),
                action_taken="rollback-to-reactive" if config.AUTO_ROLLBACK_ON_DRIFT else "monitor-only",
                details=(
                    f"calibration drift: brier={monitor.brier():.3f} "
                    f"over_rate={monitor.over_rate():.2f} status={monitor.status()}"
                ),
            )
    elif not drift and was_degraded:
        logger.info("Calibration recovered (status=%s); re-enabling planner", monitor.status())


# ── Phase 5: continual learning (decay + Markov transition recording) ──────


def apply_continual_learning(ctx: ReconcileContext, decay_counter: int) -> int:
    """Apply periodic model decay and record Markov transitions.

    Returns the updated decay counter (caller stores it back on main).
    """
    if ctx.remediation_manager is not None and config.MODEL_DECAY_INTERVAL > 0:
        decay_counter += 1
        if decay_counter >= config.MODEL_DECAY_INTERVAL:
            try:
                removed = ctx.remediation_manager.decision_model.decay(config.MODEL_DECAY_FACTOR)
                logger.info("Continual-learning decay removed %.1f transition-weight", removed)
            except Exception as e:  # noqa: BLE001
                logger.warning("Model decay failed: %s", e)
            decay_counter = 0

    # Update Markov chain
    if ctx.state_model.markov:
        for pod_key, tracker in ctx.state_model.pods.items():
            ctx.state_model.markov.record_transition(tracker.prev_state, tracker.state)

    return decay_counter


# ── Phase 6: persist state ──────────────────────────────────────────────────


def _persist_seasonal(ctx: ReconcileContext, cycle: int) -> None:
    """Persist seasonal warm-up/fitted state on a slow cadence.

    A daily fit needs ~30h of samples, but the buffers live in memory, so a
    redeploy used to reset the clock. Writing on every cycle would be wasteful
    (the blob is far larger than state-model.json), hence SEASONAL_PERSIST_EVERY.
    Only currently-tracked pods are written, so removed pods are evicted and
    the file cannot grow without bound. Never raises.
    """
    if ctx.state_store is None:
        return
    if not getattr(config, "SEASONAL_PERSIST_ENABLED", False):
        return
    every = max(1, int(getattr(config, "SEASONAL_PERSIST_EVERY", 20)))
    if cycle % every != 0:
        return
    try:
        payload = {}
        for pod_key, tracker in ctx.state_model.pods.items():
            if getattr(tracker, "seasonal_mode", "off") == "off":
                continue
            try:
                payload[pod_key] = tracker.seasonal_to_dict()
            except Exception:  # noqa: BLE001 - one bad tracker must not lose all
                continue
        ctx.state_store.save_seasonal(payload)
    except Exception as e:  # noqa: BLE001 - persistence must never break reconcile
        logger.warning("Failed to persist seasonal state: %s", e)


def persist_state(ctx: ReconcileContext, state_saves: int) -> int:
    """Persist Markov/decision/Q-table/prediction state.

    Returns the updated save counter (caller stores it back on main).
    """
    if ctx.state_store is None:
        return state_saves
    try:
        ctx.state_store.save_markov(ctx.state_model.markov)
        state_saves += 1
        if ctx.remediation_manager is not None:
            try:
                ctx.state_store.save_decision_model(
                    ctx.remediation_manager.decision_model.to_action_dict()
                )
            except Exception as e:  # noqa: BLE001
                logger.error("Failed to persist decision model: %s", e)
                _get_self_health(ctx)[0].report(
                    "persistence",
                    "decision model not persisted",
                    f"save_decision_model failed: {e}",
                )
            try:
                if ctx.remediation_manager.rl_policy is not None:
                    ctx.state_store.save_q_table(ctx.remediation_manager.rl_policy.to_dict())
            except Exception as e:  # noqa: BLE001
                logger.warning("Failed to persist Q-table: %s", e)
                _get_self_health(ctx)[0].report(
                    "persistence",
                    "Q-table not persisted",
                    f"save_q_table failed: {e}",
                )
        if ctx.predictor is not None:
            predictions_data = [
                {
                    "pod_key": p.pod_key,
                    "risk_score": p.risk_score,
                    "ttf_minutes": p.ttf_minutes,
                    "confidence": p.confidence,
                    "markov_state": p.markov_state,
                    "memory_trend": p.memory_trend,
                    "cpu_trend": p.cpu_trend,
                    "memory_pct": p.memory_pct,
                    "cpu_pct": p.cpu_pct,
                }
                for p in ctx.predictor._predictions.values()
            ]
            ctx.state_store.save_predictions(predictions_data)
        # Persist a bounded structured action audit history so /actions and
        # /remediation-log survive operator restarts. The in-memory log is
        # trimmed on load to ACTION_HISTORY_MAX.
        if ctx.remediation_manager is not None:
            try:
                action_history = ctx.remediation_manager.get_remediation_log(
                    limit=config.ACTION_HISTORY_MAX
                )
                ctx.state_store.save_action_history(action_history)
                # Keep the in-memory log bounded too, not only the file.
                ctx.remediation_manager.context.remediation_log = action_history
                if ctx.state_backup is not None:
                    try:
                        backup = ctx.state_backup.maybe_backup()
                        if backup:
                            logger.info("State backup result: %s", json.dumps(backup))
                    except Exception as e:  # noqa: BLE001 - backup must not break reconcile
                        logger.error("State backup failed: %s", e)
                        _get_self_health(ctx)[0].report(
                            "persistence", "state backup failed", str(e),
                        )
                # Persist per-deployment pod_restart budget usage/holds so the
                # bounded-restart policy survives restarts and redeploys.
                ctx.state_store.save_remediation_budget({
                    "deployment_budgets": ctx.remediation_manager.deployment_budget_usage(),
                    "budget_holds": ctx.remediation_manager.budget_holds,
                })
            except Exception as e:  # noqa: BLE001
                logger.error("Failed to persist action history: %s", e)
                _get_self_health(ctx)[0].report(
                    "persistence",
                    "action history not persisted",
                    f"save_action_history failed: {e} "
                    f"(file={config.ACTION_HISTORY_FILE})",
                )
    except Exception as e:  # noqa: BLE001
        logger.error("Failed to persist state: %s", e)
        _get_self_health(ctx)[0].report(
            "persistence",
            "state not persisted",
            f"save_state/save_predictions failed: {e} "
            f"(file={config.STATE_MODEL_FILE})",
        )
    return state_saves


# ── Phase 7: backtest recording ─────────────────────────────────────────────


def record_backtest_predictions(ctx: ReconcileContext) -> None:
    """Pair this cycle's predictions with observed pod states for the backtester."""
    if ctx.backtester is None or ctx.predictor is None:
        return
    for pod_key, tracker in ctx.state_model.pods.items():
        pred = ctx.predictor._predictions.get(pod_key)
        if pred is not None:
            try:
                ctx.backtester.record_prediction(
                    pod_key=pod_key,
                    risk_score=pred.risk_score,
                    ttf_minutes=pred.ttf_minutes,
                    confidence=pred.confidence,
                    markov_state=pred.markov_state,
                    memory_pct=pred.memory_pct,
                    cpu_pct=pred.cpu_pct,
                    memory_trend=pred.memory_trend,
                    cpu_trend=pred.cpu_trend,
                )
                # Record outcome: failure if the pod is unhealthy RIGHT NOW.
                # Do NOT use restart_count > 0: that counter is cumulative for
                # the pod's lifetime, so it permanently labelled every pod that
                # ever restarted as a failure (live measurement: 3,582 of
                # 10,000 pairs counted as false negatives in a healthy
                # cluster, poisoning the /backtest Brier score). Use the
                # age-normalised restart rate instead, matching how risk.py and
                # classify_state judge a restart signal.
                actual_failure = (
                    tracker.state in ("CRITICAL", "FAILED")
                    or getattr(tracker, "restart_rate", 0.0) > 1.0
                )
                ctx.backtester.record_outcome(
                    pod_key=pod_key,
                    actual_failure=actual_failure,
                    restart_count=tracker.restart_count,
                    state=tracker.state,
                )
            except Exception as e:  # noqa: BLE001
                logger.debug("Backtester recording failed for %s: %s", pod_key, e)


# ── Phase 8: summary finalization + server context sync ────────────────────


def finalize_summary(
    ctx: ReconcileContext,
    cycle: int,
    pods_tracked: int,
    at_risk_count: int,
    cycle_plans: Dict[str, Any],
    timestamp: str,
    reconcile_duration: float,
    llm_calls: int,
    llm_errors: int,
    state_saves: int,
) -> Dict[str, Any]:
    """Assemble the reconcile summary and sync the server context."""
    summary = {
        "predictions": [
            {
                "pod_key": p.pod_key,
                "risk_score": p.risk_score,
                "ttf_minutes": p.ttf_minutes,
            }
            for p in (ctx.predictor._predictions.values() if ctx.predictor else [])
        ],
        "state": ctx.state_model.to_dict() if ctx.state_model else {},
        "timestamp": timestamp,
        "pods_tracked": pods_tracked,
        "at_risk_count": at_risk_count,
        "reconcile_count": cycle,
    }

    # ─── Add remediation stats to summary ─────────────────────────────
    if ctx.remediation_manager is not None:
        summary["remediation"] = ctx.remediation_manager.get_stats()

    if at_risk_count > 0:
        logger.warning("Reconcile #%d: %d pods at risk", cycle, at_risk_count)
    else:
        logger.info("Reconcile #%d: %d pods tracked, 0 at risk", cycle, pods_tracked)

    # ─── Update server context for Prometheus metrics ─────────────────
    try:
        from predictive_agent.server import _context as _server_context
        _server_context.reconcile_count = cycle
        _server_context.reconcile_duration = round(reconcile_duration, 3)
        _server_context.at_risk_count = at_risk_count
        _server_context.llm_calls = llm_calls
        _server_context.llm_errors = llm_errors
        _server_context.state_saves = state_saves
        _server_context.remediation_plans = cycle_plans
    except Exception:  # noqa: BLE001 - server may not be running
        pass

    return summary
