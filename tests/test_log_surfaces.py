"""P5 three-surface structured logging: emit/record/trace + /trace endpoint.

Covers the ``predictive_agent.log_surfaces`` contract (env-driven surface
filtering, JSON/text formats, never-raise, bounded per-pod ring buffer), the
``/trace/<pod_key>`` HTTP route, and the reconcile-loop instrumentation that
feeds the cognitive/contextual surfaces.
"""

import json
import logging
import urllib.request
from unittest.mock import MagicMock

import pytest

import predictive_agent.reconcile_phases as phases
from predictive_agent import log_surfaces
from predictive_agent.predictor import Predictor
from predictive_agent.server import start_server
from predictive_agent.state_model import StateModel
from tests.test_reconcile_phases import (
    FakeRemediationManager,
    MockPolicy,
    _build_ctx,
    _healthy_pod,
)


@pytest.fixture(autouse=True)
def _isolated_log_surfaces(monkeypatch):
    """Fresh env + ring buffer for every test in this module."""
    monkeypatch.delenv("LOG_FORMAT", raising=False)
    monkeypatch.delenv("LOG_SURFACES", raising=False)
    log_surfaces.reset()
    yield
    log_surfaces.reset()


def _records(caplog):
    return [r for r in caplog.records if r.name == "predictive-agent"]


# ── (a) LOG_SURFACES filtering ──────────────────────────────────────────────

def test_disabled_surface_is_skipped(caplog, monkeypatch):
    """A surface outside LOG_SURFACES produces no log line; enabled ones do."""
    monkeypatch.setenv("LOG_SURFACES", "cog")
    with caplog.at_level(logging.INFO, logger="predictive-agent"):
        log_surfaces.emit("ctx", "decision_context", pod_key="ns/p", risk_score=0.1)
        log_surfaces.emit("cog", "risk_decision", pod_key="ns/p", risk_score=0.9)
    msgs = [r.getMessage() for r in _records(caplog)]
    assert not any("decision_context" in m for m in msgs), msgs
    assert any("risk_decision" in m for m in msgs), msgs


def test_surfaces_helper_parses_env(monkeypatch):
    monkeypatch.setenv("LOG_SURFACES", "op, ctx")  # spaces tolerated
    assert log_surfaces.surfaces() == ("op", "ctx")
    monkeypatch.delenv("LOG_SURFACES")
    assert log_surfaces.surfaces() == ("op", "cog", "ctx")  # default: all three
    monkeypatch.setenv("LOG_SURFACES", "bogus")
    assert log_surfaces.surfaces() == ()


def test_unknown_surface_is_ignored_silently(caplog):
    with caplog.at_level(logging.INFO, logger="predictive-agent"):
        log_surfaces.emit("bogus", "nope", x=1)
    assert _records(caplog) == []


# ── (b) LOG_FORMAT json / text ──────────────────────────────────────────────

def test_json_format_is_parseable_with_fields(caplog, monkeypatch):
    monkeypatch.setenv("LOG_FORMAT", "json")
    with caplog.at_level(logging.INFO, logger="predictive-agent"):
        log_surfaces.emit("op", "reconcile_cycle", cycle=7, risk_score=0.42)
    recs = _records(caplog)
    assert len(recs) == 1
    payload = json.loads(recs[0].getMessage())  # one json.dumps line, no noise
    assert payload["surface"] == "op"
    assert payload["event"] == "reconcile_cycle"
    assert payload["cycle"] == 7
    assert payload["risk_score"] == 0.42
    assert "ts" in payload


def test_json_format_includes_pod_key_from_record(caplog, monkeypatch):
    monkeypatch.setenv("LOG_FORMAT", "json")
    with caplog.at_level(logging.INFO, logger="predictive-agent"):
        log_surfaces.record("ns/pod-1", "cog", "risk_decision", action="none")
    payload = json.loads(_records(caplog)[0].getMessage())
    assert payload["pod_key"] == "ns/pod-1"
    assert payload["action"] == "none"


def test_text_format_is_compact_single_line(caplog):
    with caplog.at_level(logging.INFO, logger="predictive-agent"):
        log_surfaces.emit(
            "cog", "risk_decision", pod_key="ns/p",
            rationale_short="line1\nline2\ttabbed",
        )
    recs = _records(caplog)
    assert len(recs) == 1
    msg = recs[0].getMessage()
    assert "\n" not in msg and "\t" not in msg  # whitespace collapsed: 1 line
    assert "risk_decision" in msg and "pod_key=ns/p" in msg


# ── never-raise guarantee ───────────────────────────────────────────────────

def test_emit_and_record_never_raise(monkeypatch, caplog):
    def _boom(entry):
        raise RuntimeError("log sink exploded")

    monkeypatch.setattr(log_surfaces, "_log_entry", _boom)
    with caplog.at_level(logging.INFO, logger="predictive-agent"):
        log_surfaces.emit("op", "event", x=1)  # must not raise
        log_surfaces.record("ns/p", "op", "event", x=2)  # must not raise
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING
                and "suppressed" in r.getMessage()]
    assert warnings, "the first sink failure should be reported once"


def test_second_sink_failure_stays_quiet(monkeypatch, caplog):
    def _boom(entry):
        raise RuntimeError("log sink exploded")

    monkeypatch.setattr(log_surfaces, "_log_entry", _boom)
    log_surfaces.emit("op", "event")
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="predictive-agent"):
        log_surfaces.emit("op", "event")
        log_surfaces.emit("op", "event")
    assert not [r for r in caplog.records if "suppressed" in r.getMessage()]


# ── (c) ring buffer: record / trace ─────────────────────────────────────────

def test_trace_returns_newest_first_per_pod():
    for i in range(5):
        log_surfaces.record("ns/a", "cog", "risk_decision", seq=i)
    log_surfaces.record("ns/b", "ctx", "decision_context", seq=100)

    events = log_surfaces.trace("ns/a")
    assert [e["seq"] for e in events] == [4, 3, 2, 1, 0]  # newest first
    assert all(e["pod_key"] == "ns/a" for e in events)
    assert all(e["surface"] == "cog" and e["event"] == "risk_decision"
               for e in events)
    assert [e["seq"] for e in log_surfaces.trace("ns/b")] == [100]
    assert log_surfaces.trace("ns/unknown") == []  # unknown pod -> empty


def test_trace_respects_limit():
    for i in range(10):
        log_surfaces.record("ns/a", "op", "tick", seq=i)
    events = log_surfaces.trace("ns/a", limit=3)
    assert [e["seq"] for e in events] == [9, 8, 7]
    assert log_surfaces.trace("ns/a", limit=0) == []
    assert len(log_surfaces.trace("ns/a")) == 10  # default limit=100


def test_trace_returns_copies_and_is_bounded():
    log_surfaces.record("ns/a", "op", "tick", seq=1)
    events = log_surfaces.trace("ns/a")
    events[0]["seq"] = 999  # caller mutation must not touch the buffer
    assert log_surfaces.trace("ns/a")[0]["seq"] == 1

    for i in range(log_surfaces.RING_SIZE + 10):
        log_surfaces.record("ns/cap", "op", "tick", seq=i)
    capped = log_surfaces.trace("ns/cap", limit=log_surfaces.RING_SIZE * 2)
    assert len(capped) == log_surfaces.RING_SIZE
    assert capped[0]["seq"] == log_surfaces.RING_SIZE + 9  # oldest evicted


# ── (d) server /trace/<pod_key> route ───────────────────────────────────────

def test_server_trace_route_returns_recorded_events():
    log_surfaces.record("ns/pod-1", "cog", "risk_decision",
                        risk_score=0.9, action="restart_pod")
    log_surfaces.record("ns/pod-1", "ctx", "decision_context",
                        markov_state="WARNING")
    log_surfaces.record("ns/other", "op", "tick")

    server = start_server(18500, 18501)
    try:
        url = "http://localhost:18500/trace/ns%2Fpod-1"
        with urllib.request.urlopen(url) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode())
        assert data["pod_key"] == "ns/pod-1"
        # newest first: the ctx event was recorded last
        assert [e["event"] for e in data["events"]] == [
            "decision_context", "risk_decision",
        ]
        assert data["events"][0]["markov_state"] == "WARNING"
        assert data["events"][1]["action"] == "restart_pod"

        # Unknown pod -> 200 with empty events, not 404.
        with urllib.request.urlopen(
            "http://localhost:18500/trace/ns%2Fghost"
        ) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode())
        assert data == {"pod_key": "ns/ghost", "events": []}

        # /trace without a pod key stays a 404.
        try:
            urllib.request.urlopen("http://localhost:18500/trace")
            raise AssertionError("expected 404")
        except urllib.error.HTTPError as err:
            assert err.code == 404
    finally:
        server.shutdown()


# ── reconcile-loop instrumentation ──────────────────────────────────────────

def test_evaluate_pods_emits_cog_and_ctx_for_at_risk_pod():
    model = StateModel()
    predictor = Predictor(risk_threshold=0.0)
    remediation = FakeRemediationManager()
    remediation.plan_and_execute.return_value = [
        MagicMock(action="restart_pod", message="memory pressure",
                  success=True, outcome="executed"),
    ]
    ctx = _build_ctx(state_model=model, predictor=predictor,
                     remediation_manager=remediation, policy_engine=MockPolicy())
    res = phases.evaluate_pods(ctx, 1, "kubernetes", [_healthy_pod()], {}, {},
                               set())
    assert res.pods_tracked == 1
    events = log_surfaces.trace("default/p1")
    cog = [e for e in events if e["event"] == "risk_decision"]
    ctx_events = [e for e in events if e["event"] == "decision_context"]
    assert len(cog) == 1 and len(ctx_events) == 1
    assert cog[0]["surface"] == "cog" and cog[0]["action"] == "restart_pod"
    assert cog[0]["rationale_short"] == "memory pressure"
    assert cog[0]["threshold"] == pytest.approx(0.0)
    assert 0.0 <= cog[0]["risk_score"] <= 1.0
    assert ctx_events[0]["surface"] == "ctx"
    for field in ("markov_state", "memory_pct", "cpu_pct",
                  "kalman_memory_trend", "restart_rate", "log_error_rate"):
        assert field in ctx_events[0]


def test_evaluate_pods_emits_none_action_below_threshold():
    model = StateModel()
    predictor = Predictor(risk_threshold=1.1)  # nothing can cross it
    ctx = _build_ctx(state_model=model, predictor=predictor)
    ctx.risk_firing.add("default/p1")  # route the pod into the resolve branch
    phases.evaluate_pods(ctx, 1, "kubernetes", [_healthy_pod()], {}, {}, set())
    cog = [e for e in log_surfaces.trace("default/p1")
           if e["event"] == "risk_decision"]
    assert len(cog) == 1
    assert cog[0]["action"] == "none"
    assert cog[0]["threshold"] == pytest.approx(1.1)


def test_reconcile_survives_logging_failure(monkeypatch):
    """The audit trail must never break the reconcile loop."""
    def _boom(*args, **kwargs):
        raise RuntimeError("sink exploded")

    monkeypatch.setattr(log_surfaces, "record", _boom)
    model = StateModel()
    predictor = Predictor(risk_threshold=0.0)
    ctx = _build_ctx(state_model=model, predictor=predictor,
                     remediation_manager=FakeRemediationManager(),
                     policy_engine=MockPolicy())
    res = phases.evaluate_pods(ctx, 1, "kubernetes", [_healthy_pod()], {}, {},
                               set())
    assert res.pods_tracked == 1
