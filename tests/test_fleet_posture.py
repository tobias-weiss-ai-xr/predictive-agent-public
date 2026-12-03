"""Fleet posture endpoint and MCP tool (GET /posture, MCP ``get_posture``).

The per-pod endpoints answer "is *this* pod in trouble?"; the posture view
answers the operator's fleet-level questions instead: where is risk
concentrated, which namespaces carry the widest blast radius, and which pods
should be looked at first. These tests pin that aggregation contract.
"""
import json
import urllib.error
import urllib.request
from datetime import datetime
from unittest.mock import MagicMock

import pytest

from predictive_agent import server as server_mod
from predictive_agent.predictor import PredictionResult
from predictive_agent.server import start_server

THRESHOLD = 0.5


def _row(pod_key, risk_score, blast_radius=0, markov_state="WARNING"):
    """Build a minimal PredictionResult (only the posture-relevant fields vary)."""
    return PredictionResult(
        pod_key=pod_key,
        risk_score=risk_score,
        ttf_minutes=None,
        confidence=0.8,
        markov_state=markov_state,
        memory_trend=0.0,
        cpu_trend=0.0,
        memory_pct=50.0,
        cpu_pct=40.0,
        blast_radius=blast_radius,
    )


ROWS = [
    _row("prod/api-1", 0.90, blast_radius=5, markov_state="CRITICAL"),
    _row("prod/db-1", 0.75, blast_radius=12, markov_state="CRITICAL"),
    _row("prod/web-1", 0.20, blast_radius=0, markov_state="HEALTHY"),
    _row("staging/api-1", 0.60, blast_radius=2, markov_state="DEGRADED"),
    # Blast radius > 0 but healthy: counted in the namespace aggregation,
    # excluded from the at-risk hotspot list.
    _row("staging/web-1", 0.30, blast_radius=3, markov_state="HEALTHY"),
]


@pytest.fixture
def fleet_server():
    """Start the API server on an ephemeral port with a seeded fake predictor."""
    srv = start_server(0, 0)
    predictor = MagicMock()
    predictor._predictions = {row.pod_key: row for row in ROWS}
    predictor.risk_threshold = THRESHOLD
    server_mod._context.predictor = predictor
    try:
        yield f"http://localhost:{srv.server_address[1]}", srv
    finally:
        server_mod._context.predictor = None
        srv.shutdown()


def _get(url):
    with urllib.request.urlopen(url) as resp:
        return json.loads(resp.read().decode())


def _post_mcp(base, body):
    req = urllib.request.Request(
        base + "/mcp",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode())


# ── HTTP endpoint ───────────────────────────────────────────────────────────


def test_posture_namespace_aggregation(fleet_server):
    base, _ = fleet_server
    payload = _get(base + "/posture")

    assert payload["total_pods"] == 5
    assert payload["at_risk_count"] == 3
    assert payload["threshold"] == THRESHOLD

    by_ns = payload["by_namespace"]
    assert set(by_ns) == {"prod", "staging"}
    # prod: 3 pods, 2 at/above threshold, widest blast radius 12 (db-1).
    assert by_ns["prod"]["pods"] == 3
    assert by_ns["prod"]["at_risk"] == 2
    assert by_ns["prod"]["max_risk"] == pytest.approx(0.90)
    assert by_ns["prod"]["mean_risk"] == pytest.approx(
        (0.90 + 0.75 + 0.20) / 3, abs=1e-3)
    assert by_ns["prod"]["max_blast_radius"] == 12
    # staging: the healthy web-1 pod is still counted, and its blast radius
    # still shows up in the namespace maximum.
    assert by_ns["staging"]["pods"] == 2
    assert by_ns["staging"]["at_risk"] == 1
    assert by_ns["staging"]["max_blast_radius"] == 3
    assert by_ns["staging"]["mean_risk"] == pytest.approx(0.45)


def test_posture_hotspots_sorted_by_blast_radius(fleet_server):
    base, _ = fleet_server
    hotspots = _get(base + "/posture")["blast_radius_hotspots"]

    assert [h["pod_key"] for h in hotspots] == [
        "prod/db-1", "prod/api-1", "staging/api-1"]
    assert [h["blast_radius"] for h in hotspots] == [12, 5, 2]
    # blast_radius == 0 pods never appear, even when at risk.
    assert all(h["blast_radius"] > 0 for h in hotspots)
    assert set(hotspots[0]) == {"pod_key", "risk_score", "blast_radius", "markov_state"}
    assert hotspots[0]["markov_state"] == "CRITICAL"


def test_posture_top_risk_sorted_by_risk_score(fleet_server):
    base, _ = fleet_server
    payload = _get(base + "/posture")

    assert [p["pod_key"] for p in payload["top_risk"]] == [
        "prod/api-1", "prod/db-1", "staging/api-1"]
    assert [p["risk_score"] for p in payload["top_risk"]] == [0.90, 0.75, 0.60]
    # top_actions is the same shortlist an operator works through first.
    assert payload["top_actions"] == payload["top_risk"]


def test_posture_limit_bounds_top_lists(fleet_server):
    base, _ = fleet_server
    payload = _get(base + "/posture?limit=2")
    assert len(payload["top_risk"]) == 2
    assert len(payload["blast_radius_hotspots"]) == 2
    # Nonsense limits fall back to the default instead of blowing up.
    assert len(_get(base + "/posture?limit=bogus")["top_risk"]) == 3


def test_posture_generated_at_is_utc_iso(fleet_server):
    base, _ = fleet_server
    stamp = _get(base + "/posture")["generated_at"]
    parsed = datetime.fromisoformat(stamp)
    assert parsed.utcoffset() is not None and parsed.utcoffset().total_seconds() == 0


def test_posture_without_predictor_returns_zeros(fleet_server):
    base, _ = fleet_server
    server_mod._context.predictor = None
    payload = _get(base + "/posture")

    assert payload["total_pods"] == 0
    assert payload["at_risk_count"] == 0
    assert payload["threshold"] == 0.5
    assert payload["by_namespace"] == {}
    assert payload["blast_radius_hotspots"] == []
    assert payload["top_risk"] == []
    assert payload["top_actions"] == []
    assert payload["generated_at"]


def test_posture_is_routed_not_404(fleet_server):
    base, _ = fleet_server
    try:
        _get(base + "/posture")
    except urllib.error.HTTPError as exc:
        pytest.fail(f"/posture returned HTTP {exc.code}")


# ── MCP tool ────────────────────────────────────────────────────────────────


def test_mcp_posture_tool_matches_http_payload(fleet_server):
    base, _ = fleet_server
    resp = _post_mcp(base, {
        "jsonrpc": "2.0", "id": 7, "method": "tools/call",
        "params": {"name": "get_posture", "arguments": {}},
    })
    result = resp["result"]
    assert result["isError"] is False
    mcp_payload = json.loads(result["content"][0]["text"])
    http_payload = _get(base + "/posture")
    # generated_at is a fresh timestamp per call; everything else is identical.
    mcp_payload.pop("generated_at")
    http_payload.pop("generated_at")
    assert mcp_payload == http_payload
    assert mcp_payload["by_namespace"]["prod"]["max_blast_radius"] == 12


def test_mcp_posture_tool_is_listed(fleet_server):
    base, _ = fleet_server
    resp = _post_mcp(base, {"jsonrpc": "2.0", "id": 8, "method": "tools/list"})
    tools = {t["name"]: t for t in resp["result"]["tools"]}
    assert "get_posture" in tools
    assert "namespace risk concentration" in tools["get_posture"]["description"]
    assert tools["get_posture"]["inputSchema"]["type"] == "object"
