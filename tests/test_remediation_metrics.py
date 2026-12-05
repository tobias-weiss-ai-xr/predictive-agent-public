"""P1: remediation metric accounting — honest acted/skipped/failed/held counts.

Verifies that remediation statistics separate outcome classes:
- a skipped decision does NOT increment ``failed_actions``;
- acted / failed / held counters exactly match the audit-trail outcomes
  (``failed_actions`` is actual execution failures, not ``total - successful``);
- the Prometheus metrics emitted by ``/metrics`` expose the separate
  ``predictive_agent_remediation_skipped_total`` (and keep failed_total honest).
"""

import io
from unittest import mock

import pytest

import predictive_agent.server as server
from predictive_agent.remediator import (
    RemediationManager,
    RemediationOutcome,
    RemediationResult,
)


def _result(outcome: str, success: bool) -> RemediationResult:
    return RemediationResult(
        action="pod_restart",
        target=f"ns1/pod-{outcome}",
        success=success,
        dry_run=False,
        message=f"{outcome} pod_restart",
        outcome=outcome,
    )


@pytest.fixture
def mgr() -> RemediationManager:
    return RemediationManager(dry_run=False, risk_threshold=0.9)


def test_skipped_does_not_increment_failed(mgr):
    """A skipped decision is not a failure."""
    mgr.audit_trail.append(_result(RemediationOutcome.SKIPPED.value, success=False))
    stats = mgr.get_stats()
    assert stats["outcomes"]["skipped"] == 1
    assert stats["failed_actions"] == 0
    assert stats["outcomes"]["failed"] == 0


def test_failed_actions_are_actual_failures_not_remainder(mgr):
    """failed_actions counts only actual failures, not total - successful."""
    mgr.audit_trail.append(_result(RemediationOutcome.ACTED.value, success=True))
    mgr.audit_trail.append(_result(RemediationOutcome.SKIPPED.value, success=False))
    mgr.audit_trail.append(_result(RemediationOutcome.FAILED.value, success=False))
    stats = mgr.get_stats()
    # total - successful would be 2 (skipped + failed); honest count is 1.
    assert stats["total_actions"] == 3
    assert stats["successful_actions"] == 1
    assert stats["failed_actions"] == 1
    assert stats["outcomes"]["failed"] == 1


def test_acted_failed_held_counters_match_audit_outcomes(mgr):
    """acted/failed/held counters exactly match the audit-trail outcomes."""
    mgr.audit_trail.append(_result(RemediationOutcome.ACTED.value, success=True))
    mgr.audit_trail.append(_result(RemediationOutcome.FAILED.value, success=False))
    mgr.audit_trail.append(_result(RemediationOutcome.HELD.value, success=False))
    stats = mgr.get_stats()
    assert stats["outcomes"] == {
        "acted": 1, "skipped": 0, "failed": 1,
        "held": 1, "canary": 0, "widened": 0, "reverted": 0,
    }
    assert stats["failed_actions"] == stats["outcomes"]["failed"] == 1
    assert stats["successful_actions"] == 1


class _NoCloseBytesIO(io.BytesIO):
    """BytesIO whose ``close`` is a no-op so the response stays readable."""

    def close(self):
        pass


class _FakeSocket:
    """Minimal stand-in for a connected socket (mirrors test_server_edges.py)."""

    def __init__(self, raw_request):
        self.rfile = io.BytesIO(raw_request)
        self.wfile = _NoCloseBytesIO()

    def makefile(self, mode, *args, **kwargs):
        return self.rfile if mode.startswith("r") else self.wfile

    def sendall(self, data):
        self.wfile.write(data)

    def shutdown(self, how):
        pass

    def close(self):
        pass


class _TestRequestHandler(server.RequestHandler):
    wbufsize = 65536


def _metrics_text(mgr: RemediationManager) -> str:
    fresh = server._ServerState()
    fresh.remediation_manager = mgr
    with mock.patch.object(server, "_context", fresh):
        sock = _FakeSocket(b"GET /metrics HTTP/1.0\r\n\r\n")
        _TestRequestHandler(sock, ("127.0.0.1", 0), mock.Mock())
        response = sock.wfile.getvalue()
        head, _, payload = response.partition(b"\r\n\r\n")
        return payload.decode("utf-8", "replace")


def test_metrics_expose_skipped_and_honest_failed(mgr):
    """/metrics emits skipped_total separately and keeps failed_total honest."""
    mgr.audit_trail.append(_result(RemediationOutcome.ACTED.value, success=True))
    mgr.audit_trail.append(_result(RemediationOutcome.SKIPPED.value, success=False))
    mgr.audit_trail.append(_result(RemediationOutcome.FAILED.value, success=False))
    text = _metrics_text(mgr)
    assert "predictive_agent_remediation_skipped_total 1" in text
    assert "predictive_agent_remediation_acted_total 1" in text
    assert "predictive_agent_remediation_failed_total 1" in text
    # Skipped must never be folded into failed.
    assert "predictive_agent_remediation_failed_total 2" not in text


def test_metrics_skipped_only_keeps_failed_zero(mgr):
    """A purely-skipped audit trail reports failed_total == 0 on /metrics."""
    mgr.audit_trail.append(_result(RemediationOutcome.SKIPPED.value, success=False))
    mgr.audit_trail.append(_result(RemediationOutcome.SKIPPED.value, success=False))
    text = _metrics_text(mgr)
    assert "predictive_agent_remediation_skipped_total 2" in text
    assert "predictive_agent_remediation_failed_total 0" in text
