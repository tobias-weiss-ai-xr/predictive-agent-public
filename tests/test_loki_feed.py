"""Tests for LokiLogFeed — LogQL error sweep + per-pod risk boost (REM-LOKIWATCH).

Covers:
- parse_loki_result: realistic Loki instant-query payload, empty result,
  malformed payload (None so callers keep last data), streams missing
  namespace/pod keys, non-numeric counts
- refresh(): never raises on HTTP/parse failure, keeps last good data
- pod_boost(): threshold boundary (at threshold -> boost, below -> 0),
  unknown pod -> 0.0, boost<=0 disables
- top_errors(): sorted desc, k cap, empty state
- config keys exist and query assembly embeds the pattern + window

All tests mock the HTTP layer — no network access.
"""

from __future__ import annotations

import json
from unittest.mock import patch

from predictive_agent import config
from predictive_agent.loki_feed import (
    DEFAULT_ERROR_PATTERN,
    LokiLogFeed,
    parse_loki_result,
)


def _loki_payload(pairs, ts=1796295253):
    """Build a Loki instant-query response body from (ns, pod, count) triples."""
    return {
        "status": "success",
        "data": {
            "resultType": "vector",
            "result": [
                {
                    "metric": {"namespace": ns, "pod": pod},
                    "value": [str(ts), str(count)],
                }
                for ns, pod, count in pairs
            ],
        },
    }


class _FakeResponse:
    def __init__(self, body: bytes, status: int = 200):
        self._body = body
        self.status = status

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


# ── parse_loki_result ────────────────────────────────────────────────────────


def test_parse_loki_result_realistic_payload():
    payload = _loki_payload(
        [
            ("openedusuite", "mariadb-galera-0", 620),
            ("openedusuite", "sogo6-server-6db9d667b5-pcjgt", 42),
        ]
    )
    errors = parse_loki_result(payload)
    assert errors == {
        ("openedusuite", "mariadb-galera-0"): 620.0,
        ("openedusuite", "sogo6-server-6db9d667b5-pcjgt"): 42.0,
    }


def test_parse_loki_result_empty_is_clean():
    assert parse_loki_result({"status": "success", "data": {"result": []}}) == {}


def test_parse_loki_result_malformed_returns_none():
    # Callers keep their last data when the payload is unusable.
    assert parse_loki_result(None) is None
    assert parse_loki_result({}) is None
    assert parse_loki_result({"status": "success"}) is None
    assert parse_loki_result({"status": "success", "data": {"result": "no"}}) is None


def test_parse_loki_result_skips_streams_without_ns_or_pod():
    payload = {
        "status": "success",
        "data": {
            "result": [
                {"metric": {"pod": "orphan"}, "value": ["1", "10"]},
                {"metric": {"namespace": "ns"}, "value": ["1", "10"]},
                {"metric": {"namespace": "ok", "pod": "p"}, "value": ["1", "3"]},
                "not-a-dict",
            ]
        },
    }
    assert parse_loki_result(payload) == {("ok", "p"): 3.0}


def test_parse_loki_result_non_numeric_count_becomes_zero():
    payload = {
        "status": "success",
        "data": {
            "result": [
                {"metric": {"namespace": "ns", "pod": "p"}, "value": ["1", "abc"]},
            ]
        },
    }
    assert parse_loki_result(payload) == {("ns", "p"): 0.0}


# ── refresh() resilience ─────────────────────────────────────────────────────


def test_refresh_keeps_last_data_on_http_error():
    feed = LokiLogFeed(loki_url="http://loki:3100", threshold=10, boost=0.2)
    good = _loki_payload([("ns", "pod-a", 50)])
    with patch(
        "predictive_agent.loki_feed.urlopen",
        return_value=_FakeResponse(json.dumps(good).encode()),
    ):
        feed.refresh()
    assert feed.pod_boost("ns", "pod-a") == 0.2

    # Next fetch fails (HTTP 500) -> last data survives, never raises.
    with patch(
        "predictive_agent.loki_feed.urlopen",
        return_value=_FakeResponse(b"boom", status=500),
    ):
        feed.refresh()
    assert feed.pod_boost("ns", "pod-a") == 0.2

    # Garbage body -> same.
    with patch(
        "predictive_agent.loki_feed.urlopen",
        return_value=_FakeResponse(b"not json"),
    ):
        feed.refresh()
    assert feed.pod_boost("ns", "pod-a") == 0.2


def test_refresh_never_raises_on_transport_exception():
    feed = LokiLogFeed(loki_url="http://loki:3100")

    def _explode(*a, **kw):
        raise TimeoutError("global")

    with patch("predictive_agent.loki_feed.urlopen", side_effect=_explode):
        feed.refresh()  # must not raise
    assert feed.pod_boost("ns", "pod") == 0.0


def test_refresh_disabled_feed_is_noop():
    feed = LokiLogFeed(loki_url="")
    feed.refresh()  # no URL -> no fetch, no raise
    assert feed.top_errors() == []


def test_refresh_updates_data_on_success():
    feed = LokiLogFeed(loki_url="http://loki:3100", threshold=10)
    first = _loki_payload([("ns", "pod-a", 500)])
    second = _loki_payload([("ns", "pod-b", 5)])
    with patch(
        "predictive_agent.loki_feed.urlopen",
        return_value=_FakeResponse(json.dumps(first).encode()),
    ):
        feed.refresh()
    with patch(
        "predictive_agent.loki_feed.urlopen",
        return_value=_FakeResponse(json.dumps(second).encode()),
    ):
        feed.refresh()
    assert feed.pod_boost("ns", "pod-a") == 0.0  # stale entry replaced
    assert feed.pod_boost("ns", "pod-b") == 0.0  # below threshold
    assert feed._pod_errors == {("ns", "pod-b"): 5.0}


# ── pod_boost threshold semantics ────────────────────────────────────────────


def test_pod_boost_threshold_boundary():
    feed = LokiLogFeed(loki_url="http://loki:3100", threshold=100, boost=0.2)
    feed._pod_errors = {
        ("ns", "at-threshold"): 100,
        ("ns", "below"): 99,
        ("ns", "way-below"): 5,
    }
    assert feed.pod_boost("ns", "at-threshold") == 0.2
    assert feed.pod_boost("ns", "below") == 0.0
    assert feed.pod_boost("ns", "way-below") == 0.0
    assert feed.pod_boost("ns", "unknown") == 0.0
    assert feed.pod_boost("other-ns", "at-threshold") == 0.0


def test_pod_boost_zero_disables():
    feed = LokiLogFeed(loki_url="http://loki:3100", threshold=1, boost=0.0)
    feed._pod_errors = {("ns", "p"): 1000}
    assert feed.pod_boost("ns", "p") == 0.0


# ── top_errors ───────────────────────────────────────────────────────────────


def test_top_errors_sorted_desc_and_capped():
    feed = LokiLogFeed(loki_url="http://loki:3100", top_k=2)
    feed._pod_errors = {
        ("ns", "a"): 10,
        ("ns", "b"): 300,
        ("ns", "c"): 200,
        ("ns", "d"): 1,
    }
    top = feed.top_errors()
    assert [k for k, _ in top] == [("ns", "b"), ("ns", "c")]
    assert feed.top_errors(k=1) == [(("ns", "b"), 300)]
    assert feed.top_errors(k=0) == []


# ── query assembly + config wiring ──────────────────────────────────────────


def test_query_embeds_pattern_and_window():
    feed = LokiLogFeed(
        loki_url="http://loki:3100",
        window="7m",
        pattern="WRONGPASS",
    )
    q = feed.query
    assert '{job="kubernetes-pods"}' in q
    assert "|~ \"WRONGPASS\"" in q
    assert "[7m]" in q
    assert "sum by (namespace, pod)" in q


def test_default_pattern_matches_fleet_signals():
    # The verified default must catch the 2026-12-03 incident classes.
    p = DEFAULT_ERROR_PATTERN
    assert "level=error" in p
    assert "WRONGPASS" in p
    assert "ECONNREFUSED" in p


def test_config_keys_present():
    for key in (
        "LOKI_ENABLED",
        "LOKI_URL",
        "LOKI_QUERY_WINDOW",
        "LOKI_ERROR_PATTERN",
        "LOKI_POD_ERROR_THRESHOLD",
        "LOKI_RISK_BOOST",
        "LOKI_TIMEOUT_S",
        "LOKI_TOP_K",
    ):
        assert hasattr(config, key), f"config.{key} missing"
