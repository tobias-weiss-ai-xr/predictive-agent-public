"""R3-P1T2 — deployment-aware alert dedupe and Alertmanager labels.

Two ephemeral pods of the same deployment (e.g. ``intercom-service-...-abc``
and ``...-def``) previously bypassed the notify dedupe because the fingerprint
was built from the pod name. With the owning deployment known, NotificationManager
dedupes on ``(alert_type, namespace, deployment, status, action_taken, details)``
so one alert per deployment is delivered instead of one per ephemeral pod.
Without a deployment the legacy per-pod fingerprint is kept.

The Alertmanager payload additionally carries ``deployment`` and ``namespace``
labels (and a deployment-scoped groupKey) so the receiver can group at deployment
scope while the ``pod`` label is kept for human context.
"""

import pytest

from predictive_agent import notifier
from predictive_agent.notifier import NotificationManager, build_alertmanager_payload


@pytest.fixture
def clock(monkeypatch):
    """Injectable time.time() for deterministic dedupe-window arithmetic."""
    state = {"now": 1_000_000.0}

    class _Clock:
        @staticmethod
        def time():
            return state["now"]

    monkeypatch.setattr(notifier, "_time", _Clock)
    return state


class RecordingWebhook:
    """Fake webhook that records every delivered payload."""

    def __init__(self):
        self.payloads = []

    def send(self, payload: dict) -> bool:
        self.payloads.append(payload)
        return True


def _mgr(webhook=None):
    webhook = webhook or RecordingWebhook()
    m = NotificationManager(webhook_notifier=webhook, channel="matrix")
    return m, webhook


# ─── deployment-aware dedupe ────────────────────────────────────────────────

def test_same_deployment_different_pods_deduped(clock):
    """Two ephemeral pods of the same deployment/action share one fingerprint."""
    m, webhook = _mgr()
    first = m.notify(
        "remediation", "default/intercom-service-abc", 0.9, "pod_restart",
        "crash loop", namespace="default", deployment="intercom-service",
    )
    assert first == (False, True)
    clock["now"] += 60  # inside NOTIFY_DEDUPE_WINDOW (300s)
    second = m.notify(
        "remediation", "default/intercom-service-def", 0.9, "pod_restart",
        "crash loop", namespace="default", deployment="intercom-service",
    )
    assert second == (False, False), (
        "a second ephemeral pod of the same deployment must be deduped"
    )
    assert len(webhook.payloads) == 1, "only one deployment alert delivered"
    assert m.history[-1]["deduped"] is True
    assert m.history[-1]["deployment"] == "intercom-service"
    assert m.deduped_count == 1


def test_different_deployment_not_deduped(clock):
    """A different owning deployment is a different incident."""
    m, webhook = _mgr()
    m.notify(
        "remediation", "default/intercom-service-abc", 0.9, "pod_restart",
        "crash loop", namespace="default", deployment="intercom-service",
    )
    clock["now"] += 10
    m.notify(
        "remediation", "default/api-gateway-abc", 0.9, "pod_restart",
        "crash loop", namespace="default", deployment="api-gateway",
    )
    assert len(webhook.payloads) == 2, "different deployments are not deduped"
    assert m.deduped_count == 0


def test_no_deployment_falls_back_to_per_pod_dedupe(clock):
    """Without a deployment the legacy per-pod fingerprint applies, so two
    different pod names are delivered separately."""
    m, webhook = _mgr()
    m.notify("remediation", "pod-abc", 0.9, "pod_restart", "crash loop")
    clock["now"] += 10
    m.notify("remediation", "pod-def", 0.9, "pod_restart", "crash loop")
    assert len(webhook.payloads) == 2


def test_resolved_closes_same_deployment_incident(clock):
    """A resolved alert must not be collapsed into the firing one, and it
    closes the same deployment-scoped incident (same groupKey)."""
    m, webhook = _mgr()
    m.notify(
        "remediation", "default/intercom-service-abc", 0.9, "pod_restart",
        "crash loop", namespace="default", deployment="intercom-service",
    )
    clock["now"] += 10
    m.notify(
        "remediation", "default/intercom-service-def", 0.9, "pod_restart",
        "crash loop", namespace="default", deployment="intercom-service",
        status="resolved",
    )
    assert len(webhook.payloads) == 2, "resolved must never collapse into firing"
    firing = webhook.payloads[0]
    resolved = webhook.payloads[1]
    assert resolved["status"] == "resolved"
    assert resolved["alerts"][0]["status"] == "resolved"
    # same deployment scope -> same groupKey so the bridge closes the incident
    assert resolved["groupKey"] == firing["groupKey"]
    labels = resolved["alerts"][0]["labels"]
    assert labels["namespace"] == "default"
    assert labels["deployment"] == "intercom-service"
    # pod kept for human context even though it differs between firing/resolved
    assert labels["pod"] == "intercom-service-def"


# ─── Alertmanager labels / groupKey ────────────────────────────────────────

def test_payload_contains_deployment_namespace_labels():
    """build_alertmanager_payload emits deployment/namespace labels + groupKey."""
    payload = build_alertmanager_payload(
        "remediation", "default/intercom-service-abc", 0.9,
        action_taken="pod_restart",
        namespace="default", deployment="intercom-service",
    )
    labels = payload["alerts"][0]["labels"]
    assert labels["namespace"] == "default"
    assert labels["deployment"] == "intercom-service"
    assert labels["pod"] == "intercom-service-abc"  # human context kept
    assert 'namespace="default"' in payload["groupKey"]
    assert 'deployment="intercom-service"' in payload["groupKey"]
    # deployment and namespace also on the common labels envelope
    assert payload["commonLabels"]["deployment"] == "intercom-service"
    assert payload["commonLabels"]["namespace"] == "default"


def test_notify_payload_includes_deployment_and_namespace():
    """notify() forwards namespace/deployment into the delivered payload."""
    m, webhook = _mgr()
    m.notify(
        "remediation", "default/intercom-service-abc", 0.9, "pod_restart",
        "", namespace="default", deployment="intercom-service",
    )
    assert len(webhook.payloads) == 1
    labels = webhook.payloads[0]["alerts"][0]["labels"]
    assert labels["deployment"] == "intercom-service"
    assert labels["namespace"] == "default"
