"""Tests for deployment-aware pod state (R3-P1T1).

PodTracker gains explicit ``deployment`` / ``replicas`` /
``failing_pods_in_deployment`` fields, populated per reconcile cycle from the
pod's ownerReferences chain against the already-fetched ReplicaSet JSON. These
tests assert the resolution, the failing-pod tally, the RolloutRestart gate
(which needs ``failing_pods_in_deployment >= 2``), serialization, and that the
backward-compatible defaults stay safe.
"""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

from predictive_agent import reconcile_phases as phases
from predictive_agent.actions.rollout_restart import RolloutRestartAction
from predictive_agent.pod_collection import get_pod_deployment
from predictive_agent.state_model import PodTracker, StateModel


def _pod(name, ns="default", rs_name=None, restart_count=0, created_ts="2024-01-01T00:00:00Z"):
    """Build a Running pod whose ownerReferences point at a ReplicaSet."""
    meta = {"name": name, "namespace": ns, "creationTimestamp": created_ts}
    if rs_name:
        meta["ownerReferences"] = [{"kind": "ReplicaSet", "name": rs_name}]
    return {
        "metadata": meta,
        "status": {
            "phase": "Running",
            "containerStatuses": [{"ready": True, "restartCount": restart_count}],
        },
        "spec": {"nodeName": "n1"},
    }


def _rs(name, deployment, replicas):
    meta = {"name": name, "namespace": "default"}
    if deployment:
        meta["ownerReferences"] = [{"kind": "Deployment", "name": deployment}]
    return {"metadata": meta, "spec": {"replicas": replicas}, "status": {}}


def _build_ctx(state_model, rs_items):
    """Minimal ReconcileContext wired for k8s evaluate_pods."""
    hooks = dict(
        detect_runtime=lambda: "kubernetes",
        discover_docker_containers=lambda: {},
        collect_docker_metrics=lambda: {},
        run_cmd=lambda *a, **k: (0, "", ""),
        collect_top_metrics=lambda out: {},
        collect_top_nodes=lambda out: None,
        get_pods_json=lambda: {"items": []},
        get_rs_json=lambda: {"items": rs_items},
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
        predictor=None,
        state_store=MagicMock(),
        remediation_manager=None,
        notifier=None,
        shadow_harness=None,
        policy_engine=None,
        llm_analyzer=None,
        kg_client=None,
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


def _recent_ts():
    """A creation timestamp recent enough that restart_rate > 1.0 holds."""
    return (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()


class TestDeploymentStateDefaults:
    """A directly-constructed PodTracker must keep safe backward-compatible
    defaults so RolloutRestart never fires without real deployment data."""

    def test_pod_tracker_defaults_are_safe(self):
        tracker = PodTracker("ns", "p1")
        assert tracker.deployment == ""
        assert tracker.replicas == 1
        assert tracker.failing_pods_in_deployment == 1

    def test_rollout_restart_does_not_fire_with_defaults(self):
        """A tracker without deployment context must not trigger rollout."""
        action = RolloutRestartAction()
        tracker = PodTracker("ns", "p1")
        tracker.restart_count = 5
        # Default failing_pods_in_deployment == 1 < MIN_FAILING_PODS (2).
        assert action.should_execute(tracker, None, 0.8) is False


class TestGetPodDeployment:
    """Deployment resolution from the pod -> RS -> Deployment chain."""

    def test_resolves_deployment_and_replicas(self):
        rs_json = {
            "items": [
                _rs("web-rs", "web", 3),
                {"metadata": {"name": "other-rs"}, "spec": {"replicas": 1}, "status": {}},
            ]
        }
        pod = _pod("web-abc", "default", rs_name="web-rs")
        assert get_pod_deployment(pod, rs_json) == ("web", 3)

    def test_pod_without_rs_owner_keeps_defaults(self):
        assert get_pod_deployment(_pod("bare", "default"), {"items": []}) == ("", 1)

    def test_unknown_rs_keeps_defaults(self):
        pod = _pod("bare", "default", rs_name="missing-rs")
        assert get_pod_deployment(pod, {"items": [_rs("web-rs", "web", 2)]}) == ("", 1)

    def test_rs_without_deployment_still_reports_replicas(self):
        pod = _pod("foo", "default", rs_name="standalone-rs")
        rs_json = {"items": [_rs("standalone-rs", None, 4)]}
        assert get_pod_deployment(pod, rs_json) == ("", 4)


class TestDeploymentStateInReconcile:
    """Populated fields flow through a reconcile cycle (evaluate_pods)."""

    def test_pod_owned_by_replicaset_gets_deployment_and_replicas(self):
        model = StateModel()
        ctx = _build_ctx(model, [_rs("web-rs", "web", 2)])
        pods = [_pod("web-abc1", "default", rs_name="web-rs")]
        phases.evaluate_pods(ctx, 1, "kubernetes", pods, {}, {}, set())

        tracker = model.pods["default/web-abc1"]
        assert tracker.deployment == "web"
        assert tracker.replicas == 2

    def test_two_failing_pods_trigger_rollout_restart(self):
        """Two failing pods in one deployment produce failing_pods_in_deployment
        == 2 and RolloutRestartAction.should_execute() is True."""
        model = StateModel()
        ctx = _build_ctx(model, [_rs("web-rs", "web", 2)])
        ts = _recent_ts()
        pods = [
            _pod("web-abc1", "default", rs_name="web-rs", restart_count=5, created_ts=ts),
            _pod("web-abc2", "default", rs_name="web-rs", restart_count=5, created_ts=ts),
        ]
        phases.evaluate_pods(ctx, 1, "kubernetes", pods, {}, {}, set())

        t1 = model.pods["default/web-abc1"]
        t2 = model.pods["default/web-abc2"]
        assert t1.deployment == "web"
        assert t2.deployment == "web"
        assert t1.replicas == 2
        # recent creation + 5 restarts -> restart_rate > 1.0
        assert t1.restart_rate > 1.0
        assert t1.failing_pods_in_deployment == 2
        assert t2.failing_pods_in_deployment == 2

        action = RolloutRestartAction()
        assert action.should_execute(t1, None, 0.8) is True

    def test_one_failing_pod_does_not_trigger_rollout(self):
        """One failing pod in a 2-replica deployment produces a count of 1 and
        RolloutRestartAction.should_execute() is False."""
        model = StateModel()
        ctx = _build_ctx(model, [_rs("web-rs", "web", 2)])
        ts = _recent_ts()
        pods = [
            # Failing: recent + heavy restarts -> restart_rate > 1.0
            _pod("web-abc1", "default", rs_name="web-rs", restart_count=5, created_ts=ts),
            # Healthy: no restarts, old -> restart_rate ~ 0
            _pod("web-abc2", "default", rs_name="web-rs", restart_count=0),
        ]
        phases.evaluate_pods(ctx, 1, "kubernetes", pods, {}, {}, set())

        t1 = model.pods["default/web-abc1"]
        t2 = model.pods["default/web-abc2"]
        assert t1.failing_pods_in_deployment == 1
        assert t2.failing_pods_in_deployment == 1

        action = RolloutRestartAction()
        assert action.should_execute(t1, None, 0.8) is False


class TestDeploymentStateSerialization:
    """The new fields serialize in to_dict and survive from_dict."""

    def test_to_dict_serializes_deployment_fields(self):
        model = StateModel()
        tracker = PodTracker("ns", "p1")
        tracker.deployment = "web"
        tracker.replicas = 3
        tracker.failing_pods_in_deployment = 2
        model.pods[tracker.pod_key] = tracker

        payload = model.to_dict()["pods"][tracker.pod_key]
        assert payload["deployment"] == "web"
        assert payload["replicas"] == 3
        assert payload["failing_pods_in_deployment"] == 2

    def test_from_dict_roundtrip(self):
        model = StateModel()
        tracker = PodTracker("ns", "p1")
        tracker.deployment = "web"
        tracker.replicas = 3
        tracker.failing_pods_in_deployment = 2
        model.pods[tracker.pod_key] = tracker

        restored = StateModel.from_dict(model.to_dict())
        rt = restored.pods["ns/p1"]
        assert rt.deployment == "web"
        assert rt.replicas == 3
        assert rt.failing_pods_in_deployment == 2

    def test_from_dict_backward_compatible_defaults(self):
        # A payload written before the fields existed must restore the defaults.
        state = StateModel()
        tracker = PodTracker("ns", "p1")
        state.pods[tracker.pod_key] = tracker
        payload = state.to_dict()
        for p in payload["pods"].values():
            p.pop("deployment", None)
            p.pop("replicas", None)
            p.pop("failing_pods_in_deployment", None)
        restored = StateModel.from_dict(payload)
        rt = restored.pods["ns/p1"]
        assert rt.deployment == ""
        assert rt.replicas == 1
        assert rt.failing_pods_in_deployment == 1
