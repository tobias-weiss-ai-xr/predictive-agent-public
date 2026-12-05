"""Live blast-radius behaviour: KG-first with an observed-topology fallback.

R3-P3T1. Live ``/posture`` showed ``blast_radius=0`` for every pod although the
knowledge graph held dependency data, so ``REMEDIATION_BLAST_RADIUS_MAX`` was an
idle gate: the reconcile loop collapsed the KG answer to a bare int and
defaulted to 0 on any failure, with no way to tell "no dependents" from "no
data" and no second source when the graph was down.

These tests pin the contract:

* a nonzero KG answer reaches the prediction (a populated graph is never
  masked by the fallback) and is tagged ``kg``;
* when the KG is unavailable/empty the value comes from observed cluster
  topology (deployment replicas, node co-tenants, declared service
  dependencies) and is tagged with the leg that produced it;
* the fallback never invents relationships — no replicas > 1, no co-tenants and
  nothing declared means a genuine 0 tagged ``none``;
* every failure stays non-fatal: the reconcile loop keeps running and the
  prediction is still produced.
"""

from unittest.mock import MagicMock

import pytest

from predictive_agent import kg_integration
from predictive_agent import reconcile_phases as phases
from predictive_agent.predictor import Predictor

# ── helpers ────────────────────────────────────────────────────────────────


class _RecordingPredictor:
    """Real :class:`Predictor` that also keeps the last result per pod.

    ``evaluate_pods`` only ever calls ``predict``/``prune_predictions`` and
    reads ``risk_threshold``; this wrapper forwards to the real engine so the
    assertions cover the actual risk path, not a stub.
    """

    def __init__(self, risk_threshold: float = 0.5):
        self._inner = Predictor(risk_threshold=risk_threshold)
        self.risk_threshold = risk_threshold
        self.results = {}

    def predict(self, **kwargs):
        result = self._inner.predict(**kwargs)
        self.results[kwargs["pod_key"]] = result
        return result

    def prune_predictions(self, active_keys):
        self._inner.prune_predictions(active_keys)


class _FakeKG:
    """KG client stub: fixed radius, or an exploding one."""

    def __init__(self, radius=0, explode=False):
        self.radius = radius
        self.explode = explode
        self.calls = []

    def get_blast_radius(self, pod_key):
        self.calls.append(pod_key)
        if self.explode:
            raise RuntimeError("graphiti mcp unreachable")
        return self.radius


def _pod(name, ns="default", rs_name=None, node="n1"):
    meta = {"name": name, "namespace": ns, "creationTimestamp": "2024-01-01T00:00:00Z"}
    if rs_name:
        meta["ownerReferences"] = [{"kind": "ReplicaSet", "name": rs_name}]
    return {
        "metadata": meta,
        "status": {
            "phase": "Running",
            "containerStatuses": [{"ready": True, "restartCount": 0}],
        },
        "spec": {"nodeName": node},
    }


def _rs(name, deployment, replicas):
    meta = {"name": name, "namespace": "default"}
    if deployment:
        meta["ownerReferences"] = [{"kind": "Deployment", "name": deployment}]
    return {"metadata": meta, "spec": {"replicas": replicas}, "status": {}}


def _build_ctx(state_model, kg_client, rs_items=()):
    """Minimal ReconcileContext wired for kubernetes evaluate_pods."""
    hooks = dict(
        detect_runtime=lambda: "kubernetes",
        discover_docker_containers=lambda: {},
        collect_docker_metrics=lambda: {},
        run_cmd=lambda *a, **k: (0, "", ""),
        collect_top_metrics=lambda out: {},
        collect_top_nodes=lambda out: None,
        get_pods_json=lambda: {"items": []},
        get_rs_json=lambda: {"items": list(rs_items)},
        get_node_conditions=lambda d: {},
        get_pod_namespace=lambda p: p.get("metadata", {}).get("namespace", "default"),
        get_pod_name=lambda p: p.get("metadata", {}).get("name", "x"),
        get_pod_memory_limit=lambda p, cn="": 0,
        get_pod_restart_count=lambda p: sum(
            cs.get("restartCount", 0) for cs in p.get("status", {}).get("containerStatuses", [])
        ),
        should_skip_namespace=lambda ns: False,
        is_pod_excluded=lambda p: False,
        is_pod_ghost=lambda p, rs=None, ghost_rs=None: False,
        get_node_pressure=lambda conds, node: (False, False),
        matches_docker_selectors=lambda info, sel: True,
        get_container_memory_limit=lambda info: 0,
        get_watch_selectors=lambda: {},
        get_pod_status_signals=lambda p: {
            "pod_phase": "Running",
            "container_ready": True,
            "wait_state": None,
            "terminated": False,
            "terminated_reason": None,
            "pod_scheduled": True,
        },
        get_container_status_signals=lambda p: {
            "pod_phase": "Running",
            "container_ready": True,
            "wait_state": None,
            "terminated": False,
            "terminated_reason": None,
        },
        count_log_errors=lambda s: 0,
        now_iso=lambda: "2024-01-01T00:00:00Z",
        get_collector_state=lambda: "HEALTHY",
        record_successful_collection=lambda: None,
        record_collection_failure=lambda: None,
    )
    return phases.ReconcileContext(
        state_model=state_model,
        predictor=_RecordingPredictor(),
        state_store=MagicMock(),
        remediation_manager=None,
        notifier=None,
        shadow_harness=None,
        policy_engine=None,
        llm_analyzer=None,
        kg_client=kg_client,
        backtester=None,
        llm_analysis_cache={},
        llm_in_flight=set(),
        risk_firing=set(),
        risk_fired_at={},
        last_resolve_at={},
        risk_below_streak={},
        risk_notified=set(),
        last_plan_notify={},
        last_autonomy_notify={},
        **hooks,
    )


def _run_cycle(ctx, pods):
    return phases.evaluate_pods(ctx, 1, "kubernetes", pods, {}, {}, set())


# ── 1. a nonzero KG answer reaches the prediction ──────────────────────────


def test_kg_nonzero_radius_is_carried_by_the_prediction():
    """KG reports 7 dependents -> prediction carries 7, tagged 'kg'."""
    from predictive_agent.state_model import StateModel

    kg = _FakeKG(radius=7)
    # replicas=4 would also yield a fallback — the graph answer must win.
    ctx = _build_ctx(StateModel(), kg, rs_items=[_rs("web-rs", "web", 4)])
    pods = [_pod("web-abc1", rs_name="web-rs")]

    _run_cycle(ctx, pods)

    assert kg.calls == ["default/web-abc1"]
    prediction = ctx.predictor.results["default/web-abc1"]
    assert prediction.blast_radius == 7
    tracker = ctx.state_model.pods["default/web-abc1"]
    assert tracker.blast_radius == 7
    assert tracker.blast_radius_source == kg_integration.SOURCE_KG
    assert ctx.predictor.results  # sanity: a real prediction was produced


def test_kg_zero_falls_back_to_topology_instead_of_reporting_zero():
    """KG reachable but returning 0 must not mask a provable topology impact."""
    from predictive_agent.state_model import StateModel

    kg = _FakeKG(radius=0)
    ctx = _build_ctx(StateModel(), kg, rs_items=[_rs("api-rs", "api", 5)])
    _run_cycle(ctx, [_pod("api-abc1", rs_name="api-rs")])

    prediction = ctx.predictor.results["default/api-abc1"]
    assert prediction.blast_radius == 4  # 4 sibling replicas of the Deployment
    assert ctx.state_model.pods["default/api-abc1"].blast_radius_source == (
        kg_integration.SOURCE_TOPOLOGY_REPLICAS
    )


# ── 2. KG unavailable + replicas > 1 -> fallback nonzero ────────────────────


def test_kg_unavailable_with_replicas_gt_one_yields_nonzero_fallback():
    """No KG client, Deployment scaled to 3 -> nonzero radius, tagged."""
    from predictive_agent.state_model import StateModel

    ctx = _build_ctx(StateModel(), None, rs_items=[_rs("web-rs", "web", 3)])
    _run_cycle(ctx, [_pod("web-abc1", rs_name="web-rs")])

    prediction = ctx.predictor.results["default/web-abc1"]
    assert prediction.blast_radius > 0
    assert prediction.blast_radius == 2  # the two sibling replicas
    assert ctx.state_model.pods["default/web-abc1"].blast_radius_source == (
        kg_integration.SOURCE_TOPOLOGY_REPLICAS
    )


def test_kg_unavailable_counts_node_cotenants():
    """Pods co-scheduled on the node are a real (shared-fate) relationship."""
    from predictive_agent.state_model import StateModel

    ctx = _build_ctx(StateModel(), None, rs_items=[_rs("web-rs", "web", 1)])
    pods = [
        _pod("web-abc1", rs_name="web-rs", node="node-a"),
        _pod("side-car", node="node-a"),
        _pod("other", node="node-b"),
    ]
    _run_cycle(ctx, pods)

    prediction = ctx.predictor.results["default/web-abc1"]
    assert prediction.blast_radius == 1  # exactly one co-tenant on node-a
    assert ctx.state_model.pods["default/web-abc1"].blast_radius_source == (
        kg_integration.SOURCE_TOPOLOGY_SHARED_NODE
    )


def test_kg_unavailable_uses_declared_service_dependencies(monkeypatch):
    """Operator-declared dependents are honoured — and only for that pod."""
    from predictive_agent.state_model import StateModel

    # Declared per *workload* (pod names carry a random suffix) and per
    # namespace/service; an entry for another workload must not leak in.
    monkeypatch.setenv(
        kg_integration.KNOWN_DEPENDENCIES_ENV,
        "default/api=9,prod/postgres=40",
    )
    ctx = _build_ctx(StateModel(), None, rs_items=[_rs("api-rs", "api", 1)])
    _run_cycle(ctx, [_pod("api-abc1", rs_name="api-rs", node="node-a")])

    prediction = ctx.predictor.results["default/api-abc1"]
    assert prediction.blast_radius == 9
    assert ctx.state_model.pods["default/api-abc1"].blast_radius_source == (
        kg_integration.SOURCE_TOPOLOGY_SERVICE_DEPS
    )


# ── 3. the fallback never invents relationships ─────────────────────────────


def test_fallback_does_not_invent_relationships(monkeypatch):
    """Single replica, alone on its node, nothing declared -> genuine 0/'none'."""
    from predictive_agent.state_model import StateModel

    monkeypatch.delenv(kg_integration.KNOWN_DEPENDENCIES_ENV, raising=False)
    ctx = _build_ctx(StateModel(), None, rs_items=[_rs("lonely-rs", "lonely", 1)])
    _run_cycle(ctx, [_pod("lonely-abc1", rs_name="lonely-rs", node="node-a")])

    prediction = ctx.predictor.results["default/lonely-abc1"]
    assert prediction.blast_radius == 0
    assert ctx.state_model.pods["default/lonely-abc1"].blast_radius_source == (
        kg_integration.SOURCE_NONE
    )


def test_fallback_does_not_count_the_pod_as_its_own_dependent():
    """A pod alone on a node has 0 co-tenants — not 1 (itself)."""
    resolved = kg_integration.topology_blast_radius(
        "default/pod-1", replicas=1, shared_node_pods=0
    )
    assert resolved.radius == 0
    assert resolved.source == kg_integration.SOURCE_NONE


def test_fallback_ignores_dependencies_declared_for_other_workloads(monkeypatch):
    """A dependency entry for another workload must not leak into this pod."""
    monkeypatch.setenv(
        kg_integration.KNOWN_DEPENDENCIES_ENV, "prod/postgres=40,other-service=3"
    )
    resolved = kg_integration.resolve_blast_radius(
        "default/api-abc1",
        None,
        replicas=1,
        shared_node_pods=0,
        workload="api",
        known_dependencies=kg_integration.get_known_service_dependencies(),
    )
    assert resolved.radius == 0
    assert resolved.source == kg_integration.SOURCE_NONE


def test_declared_dependencies_match_pod_key_or_workload():
    """Exact pod key, bare pod name and owning workload are all accepted."""
    deps = {"default/api-abc1": 4, "api": 7}
    by_key = kg_integration.topology_blast_radius(
        "default/api-abc1", known_dependencies=deps
    )
    by_workload = kg_integration.topology_blast_radius(
        "default/api-abc2", known_dependencies=deps, workload="api"
    )
    assert (by_key.radius, by_key.source) == (
        4, kg_integration.SOURCE_TOPOLOGY_SERVICE_DEPS
    )
    assert (by_workload.radius, by_workload.source) == (
        7, kg_integration.SOURCE_TOPOLOGY_SERVICE_DEPS
    )


def test_malformed_declared_dependencies_are_dropped(monkeypatch):
    """Unparsable/zero entries contribute nothing instead of a guessed edge."""
    assert kg_integration._parse_known_dependencies("a=b, c=0, , d=5") == {"d": 5}


def test_fallback_does_not_invent_cotenancy_in_docker_mode():
    """Docker containers all report the same pseudo-node — no shared-node leg.

    Counting them would claim every container on the host depends on this one.
    """
    from predictive_agent.state_model import StateModel

    ctx = _build_ctx(StateModel(), None)
    containers = [
        {
            "metadata": {"namespace": "docker", "name": f"c{i}"},
            "status": {"phase": "Running", "containerStatuses": [{"ready": True}]},
            "spec": {"nodeName": "docker-host"},
            "_container_id": f"deadbeef{i:04d}",
            "_docker_info": {"name": f"c{i}", "status": "running"},
        }
        for i in range(4)
    ]
    phases.evaluate_pods(ctx, 1, "docker", containers, {}, {}, set())

    assert all(p.blast_radius == 0 for p in ctx.predictor.results.values())
    assert all(
        ctx.state_model.pods[k].blast_radius_source == kg_integration.SOURCE_NONE
        for k in ctx.state_model.pods
    )


def test_shared_node_contribution_is_bounded(monkeypatch):
    """A dense node must not push every pod it hosts into the gate band."""
    monkeypatch.setattr(kg_integration, "TOPOLOGY_SHARED_NODE_MAX", 5)
    resolved = kg_integration.topology_blast_radius(
        "default/pod-1", replicas=1, shared_node_pods=60
    )
    assert resolved.radius == 5


def test_topology_source_tag_describes_the_winning_signal():
    """The tag names the leg that produced the number (strongest signal wins)."""
    resolved = kg_integration.topology_blast_radius(
        "default/pod-1",
        replicas=3,              # -> 2
        shared_node_pods=1,      # -> 1
        known_dependencies={"default/pod-1": 12},  # -> 12 (wins)
    )
    assert (resolved.radius, resolved.source) == (
        12, kg_integration.SOURCE_TOPOLOGY_SERVICE_DEPS
    )


# ── 4. failures stay non-fatal ─────────────────────────────────────────────


def test_reconcile_tolerates_kg_exceptions():
    """An exploding KG client must not break the loop; the fallback takes over."""
    from predictive_agent.state_model import StateModel

    ctx = _build_ctx(
        StateModel(), _FakeKG(explode=True), rs_items=[_rs("web-rs", "web", 3)]
    )
    result = _run_cycle(ctx, [_pod("web-abc1", rs_name="web-rs")])

    assert result.pods_tracked == 1
    prediction = ctx.predictor.results["default/web-abc1"]
    assert prediction.blast_radius == 2
    assert ctx.state_model.pods["default/web-abc1"].blast_radius_source == (
        kg_integration.SOURCE_TOPOLOGY_REPLICAS
    )


def test_reconcile_tolerates_a_broken_topology_path(monkeypatch):
    """Even a raising resolver degrades to (0, 'none') — never an exception."""
    from predictive_agent.state_model import StateModel

    def _boom(*a, **k):
        raise RuntimeError("topology exploded")

    monkeypatch.setattr(kg_integration, "resolve_blast_radius", _boom)
    ctx = _build_ctx(StateModel(), None, rs_items=[_rs("web-rs", "web", 3)])
    result = _run_cycle(ctx, [_pod("web-abc1", rs_name="web-rs")])

    assert result.pods_tracked == 1
    assert ctx.predictor.results["default/web-abc1"].blast_radius == 0
    assert ctx.state_model.pods["default/web-abc1"].blast_radius_source == (
        kg_integration.SOURCE_NONE
    )
    # The blast-radius source of the raising path is reported, not swallowed.
    assert result.blast_radius_sources == {kg_integration.SOURCE_NONE: 1}


def test_resolve_blast_radius_never_raises_on_kg_error():
    resolved = kg_integration.resolve_blast_radius("ns/pod-1", _FakeKG(explode=True))
    assert (resolved.radius, resolved.source) == (0, kg_integration.SOURCE_NONE)


def test_blast_radius_sources_tally_is_reported():
    """Per-source counts make a dead/empty graph visible instead of silent 0s."""
    from predictive_agent.state_model import StateModel

    ctx = _build_ctx(
        StateModel(),
        _FakeKG(radius=3),
        rs_items=[_rs("web-rs", "web", 2)],
    )
    result = _run_cycle(
        ctx,
        [
            _pod("web-abc1", rs_name="web-rs"),
            _pod("web-abc2", rs_name="web-rs"),
        ],
    )
    assert result.blast_radius_sources == {kg_integration.SOURCE_KG: 2}


# ── policy invariants ──────────────────────────────────────────────────────


def test_blast_radius_policy_threshold_is_untouched():
    """R3-P3T1 changes the *source* of the number, never the gate's threshold."""
    import os

    from predictive_agent import config

    expected = int(os.environ.get("REMEDIATION_BLAST_RADIUS_MAX", "0"))
    assert expected == config.REMEDIATION_BLAST_RADIUS_MAX


def _risk_with_blast(radius):
    from predictive_agent.risk import calculate_risk

    metrics = {
        "memory_pct": 50.0,
        "cpu_pct": 50.0,
        "restart_rate": 0.0,
        "memory_trend": 0.0,
        "blast_radius": radius,
    }
    return calculate_risk(metrics, "HEALTHY", 0.01, 0.001)


def test_risk_tiers_are_unchanged():
    """risk.py keeps its published blast-radius tiers (>5 / >10 / >20).

    The tiers are stepped likelihood-ratio multipliers, so risk must be flat
    inside a band and strictly higher at each published boundary.
    """
    assert _risk_with_blast(0) == pytest.approx(_risk_with_blast(5))
    assert _risk_with_blast(6) > _risk_with_blast(5)
    assert _risk_with_blast(10) == pytest.approx(_risk_with_blast(6))
    assert _risk_with_blast(11) > _risk_with_blast(10)
    assert _risk_with_blast(20) == pytest.approx(_risk_with_blast(11))
    assert _risk_with_blast(21) > _risk_with_blast(20)


def test_kg_equal_to_topology_is_not_tagged_kg():
    """Graph topology duplicates local topology; only larger KG values win."""
    kg = _FakeKG(radius=3)
    resolved = kg_integration.resolve_blast_radius(
        "default/api-abc1", kg, replicas=4
    )
    assert resolved.radius == 3
    assert resolved.source == kg_integration.SOURCE_TOPOLOGY_REPLICAS
