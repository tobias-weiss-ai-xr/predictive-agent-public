"""Graphiti fact-edge blast radius tests (cluster-internal KG integration)."""

from predictive_agent.kg_integration import GraphitiMCPClient


def _client(facts_by_query=None):
    client = GraphitiMCPClient(url="http://localhost:9999", timeout=5)
    client._initialized = True
    facts_by_query = facts_by_query or {}
    client.search_facts = lambda query, limit=100, group_ids=None: {
        "facts": facts_by_query.get(query, [])
    }
    return client


def test_workload_facts_count_replicas_minus_self():
    facts = [
        {"source_node_uuid": "pod-a", "target_node_uuid": "dep"},
        {"source_node_uuid": "pod-b", "target_node_uuid": "dep"},
        {"source_node_uuid": "pod-c", "target_node_uuid": "dep"},
    ]
    client = _client({"intercom-service": facts})
    assert client.get_blast_radius_from_facts(
        "openedusuite/intercom-service-abc", workload="intercom-service"
    ) == 2


def test_node_facts_count_cotenants_minus_self():
    facts = [
        {"source_node_uuid": "pod-a", "target_node_uuid": "node"},
        {"source_node_uuid": "pod-b", "target_node_uuid": "node"},
    ]
    client = _client({"clrz14-08": facts})
    assert client.get_blast_radius_from_facts(
        "openedusuite/pod-a", node_name="clrz14-08"
    ) == 1


def test_max_of_node_and_workload():
    client = _client({
        "clrz14-08": [
            {"source_node_uuid": "p1"},
            {"source_node_uuid": "p2"},
            {"source_node_uuid": "p3"},
        ],
        "intercom-service": [
            {"source_node_uuid": "p1"},
            {"source_node_uuid": "p2"},
        ],
    })
    assert client.get_blast_radius_from_facts(
        "openedusuite/p1", workload="intercom-service", node_name="clrz14-08"
    ) == 2


def test_no_facts_returns_zero():
    client = _client({})
    assert client.get_blast_radius_from_facts(
        "openedusuite/p1", workload="missing", node_name="missing"
    ) == 0


def test_unreachable_search_returns_zero():
    client = GraphitiMCPClient(url="http://localhost:9999", timeout=1)
    assert client.get_blast_radius_from_facts(
        "openedusuite/p1", workload="intercom-service", node_name="clrz14-08"
    ) == 0


def test_cache_key_includes_workload_and_node():
    client = _client({"intercom-service": [{"source_node_uuid": "a"}]})
    assert client.get_blast_radius_from_facts(
        "openedusuite/a", workload="intercom-service"
    ) == 0
    assert ("openedusuite/a", "intercom-service", "") in client._facts_cache
    assert client.get_blast_radius_from_facts(
        "openedusuite/a", workload="intercom-service", node_name="clrz14-08"
    ) == 0
    assert ("openedusuite/a", "intercom-service", "clrz14-08") in client._facts_cache


def test_search_facts_uses_host_header(monkeypatch):
    import json
    from unittest.mock import Mock, patch

    import predictive_agent.kg_integration as kg

    monkeypatch.setattr(kg, "GRAPHITI_HOST_HEADER", "localhost:8000")
    response = Mock()
    response.status = 200
    response.read.return_value = b'{"facts": []}'
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)

    with patch("urllib.request.urlopen", return_value=response) as mock_urlopen:
        client = kg.GraphitiMCPClient(url="http://localhost:9999", timeout=5)
        client._initialized = True
        client.search_facts("intercom-service")
        req = mock_urlopen.call_args[0][0]
        headers = {k.lower(): v for k, v in req.headers.items()}
        assert headers.get("host") == "localhost:8000"
        body = json.loads(req.data.decode())
        assert body["params"]["name"] == "search_memory_facts"


def test_node_facts_capped_to_topology_max():
    from predictive_agent.kg_integration import TOPOLOGY_SHARED_NODE_MAX

    facts = [
        {"source_node_uuid": f"p{i}"} for i in range(TOPOLOGY_SHARED_NODE_MAX + 5)
    ]
    client = _client({"clrz14-08": facts})
    assert client.get_blast_radius_from_facts(
        "openedusuite/p1", node_name="clrz14-08"
    ) == TOPOLOGY_SHARED_NODE_MAX


def test_fact_search_filters_noisy_matches():
    facts = [
        {"source_node_uuid": "p1", "fact": "openedusuite/p1 belongs to deployment openedusuite/intercom-service"},
        {"source_node_uuid": "p2", "fact": "openedusuite/p2 belongs to deployment openedusuite/intercom-service"},
        {"source_node_uuid": "noise", "fact": "openedusuite/noise belongs to deployment openedusuite/unrelated"},
    ]
    client = _client({"intercom-service": facts})
    assert client.get_blast_radius_from_facts(
        "openedusuite/p1", workload="intercom-service"
    ) == 1


def test_deployment_and_node_radius_cache_across_pods():
    facts = {
        "intercom-service": [
            {"source_node_uuid": "p1", "fact": "openedusuite/p1 belongs to deployment openedusuite/intercom-service"},
            {"source_node_uuid": "p2", "fact": "openedusuite/p2 belongs to deployment openedusuite/intercom-service"},
        ],
        "clrz14-08": [
            {"source_node_uuid": "p1", "fact": "openedusuite/p1 runs on node clrz14-08"},
            {"source_node_uuid": "p2", "fact": "openedusuite/p2 runs on node clrz14-08"},
            {"source_node_uuid": "p3", "fact": "openedusuite/p3 runs on node clrz14-08"},
        ],
    }
    client = _client(facts)
    calls = []
    original = client.search_facts
    def counting(query, limit=100, group_ids=None):
        calls.append(query)
        return original(query, limit=limit, group_ids=group_ids)
    client.search_facts = counting

    assert client.get_blast_radius_from_facts("openedusuite/p1", workload="intercom-service", node_name="clrz14-08") == 2
    assert client.get_blast_radius_from_facts("openedusuite/p2", workload="intercom-service", node_name="clrz14-08") == 2
    assert calls.count("intercom-service") == 1
    assert calls.count("clrz14-08") == 1


def test_topology_snapshot_uses_two_broad_queries():
    facts = {
        "belongs to deployment": [
            {"source_node_uuid": "p1", "fact": "openedusuite/p1 belongs to deployment openedusuite/intercom-service"},
            {"source_node_uuid": "p2", "fact": "openedusuite/p2 belongs to deployment openedusuite/intercom-service"},
            {"source_node_uuid": "p3", "fact": "openedusuite/p3 belongs to deployment openedusuite/intercom-service"},
        ],
        "runs on node": [
            {"source_node_uuid": "p1", "fact": "openedusuite/p1 runs on node clrz14-08"},
            {"source_node_uuid": "p2", "fact": "openedusuite/p2 runs on node clrz14-08"},
            {"source_node_uuid": "p3", "fact": "openedusuite/p3 runs on node clrz14-08"},
        ],
    }
    client = _client(facts)
    calls = []
    original = client.search_facts
    def counting(query, limit=100, group_ids=None):
        calls.append(query)
        return original(query, limit=limit, group_ids=group_ids)
    client.search_facts = counting

    assert client.get_blast_radius_from_facts(
        "openedusuite/p1", workload="intercom-service", node_name="clrz14-08"
    ) == 2
    assert client.get_blast_radius_from_facts(
        "openedusuite/p2", workload="intercom-service", node_name="clrz14-08"
    ) == 2
    assert calls.count("belongs to deployment") == 1
    assert calls.count("runs on node") == 1


def test_dependency_snapshot_adds_service_dependents():
    facts = {
        "depends on deployment": [
            {"source_node_uuid": "dep-a", "fact": "openedusuite/dep-a depends on deployment openedusuite/keycloak"},
            {"source_node_uuid": "dep-b", "fact": "openedusuite/dep-b depends on deployment openedusuite/keycloak"},
        ]
    }
    client = _client(facts)
    assert client.get_blast_radius_from_facts(
        "openedusuite/keycloak-abc", workload="keycloak"
    ) == 2


def test_dependency_snapshot_is_cached_and_queried_once():
    facts = {
        "depends on deployment": [
            {"source_node_uuid": "dep-a", "fact": "openedusuite/dep-a depends on deployment openedusuite/keycloak"},
            {"source_node_uuid": "dep-b", "fact": "openedusuite/dep-b depends on deployment openedusuite/keycloak"},
        ]
    }
    client = _client(facts)
    calls = []
    original = client.search_facts
    def counting(query, limit=100, group_ids=None):
        calls.append(query)
        return original(query, limit=limit, group_ids=group_ids)
    client.search_facts = counting

    assert client.get_blast_radius_from_facts(
        "openedusuite/keycloak-a", workload="keycloak"
    ) == 2
    assert client.get_blast_radius_from_facts(
        "openedusuite/keycloak-b", workload="keycloak"
    ) == 2
    assert calls.count("depends on deployment") == 1
