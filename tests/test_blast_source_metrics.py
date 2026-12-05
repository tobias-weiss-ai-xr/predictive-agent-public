"""Blast-radius provenance and KG availability in /metrics and /posture."""

import json
import urllib.request
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from predictive_agent import server as server_mod
from predictive_agent.server import start_server


@pytest.fixture
def source_server():
    srv = start_server(0, 0)
    sm = MagicMock()
    sm.pods = {
        "prod/api-1": SimpleNamespace(blast_radius_source="kg"),
        "prod/db-1": SimpleNamespace(blast_radius_source="kg"),
        "prod/web-1": SimpleNamespace(blast_radius_source="topology:shared_node"),
        "staging/api-1": SimpleNamespace(blast_radius_source="none"),
    }
    sm.get_pods_snapshot = lambda: dict(sm.pods)
    server_mod._context.state_model = sm
    server_mod._context.kg_client = object()
    base = f"http://localhost:{srv.server_address[1]}"
    try:
        yield base, srv
    finally:
        server_mod._context.state_model = None
        server_mod._context.kg_client = None
        srv.shutdown()


def _get(url):
    with urllib.request.urlopen(url) as resp:
        return resp.read().decode()


def test_metrics_emit_blast_radius_sources_and_kg_available(source_server):
    base, _ = source_server
    text = _get(base + "/metrics")
    assert "predictive_agent_kg_available 1" in text
    assert 'predictive_agent_blast_radius_sources{source="kg"} 2' in text
    assert 'predictive_agent_blast_radius_sources{source="topology:shared_node"} 1' in text
    assert 'predictive_agent_blast_radius_sources{source="none"} 1' in text


def test_posture_aggregates_blast_radius_sources(source_server):
    base, _ = source_server
    payload = json.loads(_get(base + "/posture"))
    assert payload["blast_radius_sources"] == {
        "kg": 2,
        "topology:shared_node": 1,
        "none": 1,
    }
