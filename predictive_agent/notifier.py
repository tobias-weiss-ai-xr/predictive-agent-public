"""Email and webhook notification system for predictive-agent.

Sends alerts via SMTP email and HTTP webhook when remediation actions are taken
or when risk thresholds are exceeded.

Email: uses smtplib with STARTTLS to smtp.uni-marburg.de:25 (HRZ relay, no
  auth — port 587 submission would require SMTP credentials the operator
  does not have)
  - Default recipient/From: tobias.weiss@uni-marburg.de
    (From must be a resolvable uni address: the relay rejects other
    domains with 550 5.1.8 "Sender address rejected: Domain not found")
  - Configurable via ALERT_EMAIL_TO, ALERT_EMAIL_FROM, SMTP_HOST, SMTP_PORT,
    SMTP_USER, SMTP_PASSWORD

Webhook: uses urllib.request to POST JSON to WEBHOOK_URL
  - Configurable via WEBHOOK_URL
  - No-op if WEBHOOK_URL is empty

Channels (NOTIFY_CHANNEL, default "matrix"):
  "matrix" — webhook only, in the standard Alertmanager v4 webhook schema
             (an ``alerts`` list whose entries carry ``labels``,
             ``annotations`` and ``startsAt``) so any Alertmanager-
             compatible receiver (incident-bridge, the in-cluster
             matrix-alertbridge relay) can ingest it. Email is NOT sent.
  "email"  — SMTP email only, no webhook.
  "both"   — email AND a plain JSON webhook (legacy behaviour).
  "none"   — notifications are recorded in history but not delivered.

"matrix" is the default channel: alert volume (e.g. the
remediation_exhausted nudges every reconcile cycle) belongs in a
push/chat inbox, not a human mailbox. Email can be re-enabled per
environment with NOTIFY_CHANNEL=both (or NOTIFY_CHANNEL=email).

Alertmanager-compatible payloads for incident-bridge:
  build_alertmanager_payload() / WebhookNotifier.send_alertmanager() /
  NotificationManager.notify_alertmanager() emit incidents in the standard
  Alertmanager v4 webhook schema. Unreachable endpoints never raise — they
  log a warning and return False.
"""

from __future__ import annotations

import json
import logging
import os
import smtplib
import ssl
import time as _time
from datetime import datetime, timezone
from email.mime.text import MIMEText
from typing import Optional
from urllib.error import URLError
from urllib.request import Request, urlopen

from predictive_agent import config
from predictive_agent.config import (
    ALERT_EMAIL_FROM,
    ALERT_EMAIL_TO,
    SMTP_HOST,
    SMTP_PASSWORD,
    SMTP_PORT,
    SMTP_USE_TLS,
    SMTP_USER,
    WEBHOOK_TIMEOUT,
    WEBHOOK_URL,
)

# Note: these are imported at module load time. create_notifier_from_config()
# reads os.environ directly for testability.

logger = logging.getLogger(__name__)


def _utc_now() -> str:
    """Return current UTC time as ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _rfc3339_now() -> str:
    """Return current UTC time as an RFC 3339 string with Z suffix.

    Alertmanager webhook timestamps use RFC 3339 (e.g. ``2026-08-29T10:00:00Z``)
    rather than the ``+00:00`` ISO 8601 form returned by _utc_now().
    """
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _severity_for_risk(risk_score: float) -> str:
    """Map a risk score (0-1) to an Alertmanager label severity.

    Thresholds: >= 0.9 critical, >= 0.7 warning, otherwise info.
    """
    if risk_score >= 0.9:
        return "critical"
    if risk_score >= 0.7:
        return "warning"
    return "info"


def build_alertmanager_payload(
    alert_type: str,
    pod_name: str,
    risk_score: float,
    action_taken: str = "",
    details: str = "",
    status: str = "firing",
    starts_at: Optional[str] = None,
    severity: Optional[str] = None,
    receiver: str = "incident-bridge",
    external_url: str = "",
    extra_labels: Optional[dict] = None,
    namespace: str = "",
    deployment: str = "",
) -> dict:
    """Build an Alertmanager v4-compatible webhook payload for incident-bridge.

    The payload follows the Alertmanager webhook JSON schema so that any
    Alertmanager-compatible receiver (notably incident-bridge) can ingest it:
    a top-level ``alerts`` list whose entries carry ``labels``, ``annotations``,
    and ``startsAt``.

    Alert labels are derived from real incident data only: the alert name
    (alert_type), the namespace/pod parsed from pod_name (the ``ns/name``
    convention used throughout the agent), an action tag when a remediation
    action was taken, and a severity mapped from risk_score. When a decorrelated
    ``deployment`` (and an explicit ``namespace``) is available it is emitted
    as its own label so the receiver can group the alert at deployment scope
    instead of per ephemeral pod.

    Args:
        alert_type: Alert name (e.g. "high_risk", "remediation", "prediction").
        pod_name: Pod key, ``namespace/name`` (or bare name).
        risk_score: Risk score (0.0-1.0) from the predictor.
        action_taken: Remediation action taken, if any.
        details: Free-text or structured incident details.
        status: Alertmanager status: "firing" or "resolved".
        starts_at: Optional RFC 3339 start time; defaults to now.
        severity: Override the risk-derived severity label.
        receiver: Alertmanager receiver name (default "incident-bridge").
        external_url: Generator external URL (e.g. agent /status endpoint).
        extra_labels: Additional string labels to merge into the alert.
        namespace: Explicit namespace for the alert. When empty it falls back
            to the namespace parsed from ``pod_name`` (``ns/name``); an explicit
            value wins over the parsed one.
        deployment: Owning deployment of the pod (deployment-aware dedupe /
            grouping). Empty when unknown.

    Returns:
        A plain dict serializable with json.dumps.
    """
    parsed_ns, _, name = pod_name.partition("/")
    if not name:
        name = parsed_ns
        parsed_ns = ""
    effective_ns = namespace or parsed_ns

    labels = {
        "alertname": alert_type,
        "severity": severity or _severity_for_risk(risk_score),
    }
    if effective_ns:
        labels["namespace"] = effective_ns
    if deployment:
        labels["deployment"] = deployment
    labels["pod"] = name
    if action_taken:
        labels["action"] = action_taken
    if extra_labels:
        for k, v in extra_labels.items():
            labels[k] = str(v)

    annotations = {
        "summary": f"{alert_type}: {pod_name}",
        "description": details or f"Risk score {risk_score:.1f}",
        "risk_score": f"{risk_score:.1f}",
    }
    if action_taken:
        annotations["action"] = action_taken

    start = starts_at or _rfc3339_now()
    # Alertmanager uses the zero time for firing alerts (no end time yet).
    end = "0001-01-01T00:00:00Z" if status == "firing" else start

    # Group key is deployment-scoped when the deployment is known, so two
    # ephemeral pod names of the same deployment resolve (and re-resolve) the
    # same incident. Without a deployment it stays pod-scoped (legacy) so the
    # pod label doubles as the group identity.
    group_entries = [f'alertname="{alert_type}"']
    if deployment:
        if effective_ns:
            group_entries.append(f'namespace="{effective_ns}"')
        group_entries.append(f'deployment="{deployment}"')
    else:
        group_entries.append(f'pod="{name}"')
    group_key = "{{}}:{{{}}}".format(", ".join(group_entries))

    return {
        "version": "4",
        "groupKey": group_key,
        "truncatedAlerts": 0,
        "status": status,
        "receiver": receiver,
        "groupLabels": {},
        "commonLabels": dict(labels),
        "commonAnnotations": dict(annotations),
        "externalURL": external_url,
        "alerts": [
            {
                "status": status,
                "labels": labels,
                "annotations": annotations,
                "startsAt": start,
                "endsAt": end,
                "generatorURL": external_url,
            }
        ],
    }


class EmailNotifier:
    """Send email alerts via SMTP with STARTTLS."""

    def __init__(
        self,
        host: str = SMTP_HOST,
        port: int = SMTP_PORT,
        user: str = SMTP_USER,
        password: str = SMTP_PASSWORD,
        from_addr: str = ALERT_EMAIL_FROM,
        to_addrs: Optional[list] = None,
        use_tls: bool = SMTP_USE_TLS,
    ):
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.from_addr = from_addr
        self.to_addrs = to_addrs or [ALERT_EMAIL_TO]
        self.use_tls = use_tls

    def send(self, subject: str, body: str) -> bool:
        """Send an email alert.

        Returns True on success, False on failure (never raises).
        """
        msg = MIMEText(body)
        msg["Subject"] = f"[SCS-Predictive-Agent] {subject}"
        msg["From"] = self.from_addr
        msg["To"] = ", ".join(self.to_addrs)

        try:
            with smtplib.SMTP(self.host, self.port, timeout=10) as server:
                if self.use_tls:
                    server.starttls(context=ssl.create_default_context())
                if self.user and self.password:
                    server.login(self.user, self.password)
                server.sendmail(self.from_addr, self.to_addrs, msg.as_string())
            logger.info("Email alert sent: %s to %s", subject, self.to_addrs)
            return True
        except smtplib.SMTPException as e:
            logger.error("SMTP error sending email: %s", e)
            return False
        except Exception as e:
            logger.error("Error sending email: %s", e)
            return False


class WebhookNotifier:
    """Send JSON webhook notifications via HTTP POST."""

    def __init__(self, url: str = WEBHOOK_URL, timeout: int = WEBHOOK_TIMEOUT):
        self.url = url
        self.timeout = timeout

    def send(self, payload: dict) -> bool:
        """Send a webhook notification.

        Returns True on success (HTTP 200), False on failure.
        If url is empty, returns True (no-op, not an error).
        """
        if not self.url:
            return True

        try:
            data = json.dumps(payload).encode("utf-8")
            req = Request(
                self.url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=self.timeout) as response:
                return response.status == 200
        except URLError as e:
            logger.error("Webhook error: %s", e)
            return False
        except Exception as e:
            logger.error("Error sending webhook: %s", e)
            return False

    def send_alertmanager(
        self,
        alert_type: str,
        pod_name: str,
        risk_score: float,
        action_taken: str = "",
        details: str = "",
        **kwargs,
    ) -> bool:
        """Build an Alertmanager-compatible payload and POST it to the webhook.

        Same contract as send() — returns True on success (HTTP 200), False on
        failure, True on empty URL (no-op). Additional keyword arguments are
        forwarded to build_alertmanager_payload() (e.g. ``status``, ``starts_at``).
        """
        payload = build_alertmanager_payload(
            alert_type=alert_type,
            pod_name=pod_name,
            risk_score=risk_score,
            action_taken=action_taken,
            details=details,
            **kwargs,
        )
        return self.send(payload)


class NotificationManager:
    """Manage email and webhook notifications for remediation alerts.

    Channel selection (NOTIFY_CHANNEL):
      matrix (default) — webhook only, Alertmanager v4 payload (ingestible by
                         the matrix-alertbridge / incident-bridge relays)
      email            — SMTP email only
      both             — email AND a plain JSON webhook (legacy behaviour)
      none             — record in history, deliver to no channel
    """

    def __init__(
        self,
        email_notifier: Optional[EmailNotifier] = None,
        webhook_notifier: Optional[WebhookNotifier] = None,
        channel: Optional[str] = None,
    ):
        self.email = email_notifier or EmailNotifier()
        self.webhook = webhook_notifier or WebhookNotifier()
        self.channel = (channel or os.environ.get("NOTIFY_CHANNEL", "matrix")).lower()
        self.history: list[dict] = []
        # C10 alert-noise dedupe state: fingerprint -> last-send epoch for
        # identical-alert dedupe, and a bounded list of recent delivery epochs
        # for the burst cap. Only actual deliveries update these; a dropped
        # repeat never extends the dedupe stamp.
        self._dedupe_stamps: dict = {}
        self._burst_ts: list = []
        self.sent_count = 0
        self.deduped_count = 0
        self.capped_count = 0

    def notify(
        self,
        alert_type: str,
        pod_name: str,
        risk_score: float,
        action_taken: str,
        details: str = "",
        status: str = "firing",
        namespace: str = "",
        deployment: str = "",
    ) -> tuple[bool, bool]:
        """Send notification on the configured channel(s).

        With the default channel ("matrix") the payload is the standard
        Alertmanager v4 webhook schema so the matrix-alertbridge relay can
        render it; email is skipped entirely. "both" keeps the legacy
        behaviour (email + plain JSON webhook).

        Deployment-aware dedupe: when ``deployment`` is available, the
        dedupe fingerprint is scoped to (alert_type, namespace, deployment,
        status, action_taken, details), so two ephemeral pods of the same
        deployment (e.g. ``intercom-service-...-abc`` and ``...-def``) collapse
        into a single deployment alert. Without a deployment the legacy
        per-pod fingerprint (alert_type, pod_name, status, action_taken,
        details) is used.

        Args:
            alert_type: Type of alert (e.g., "high_risk", "remediation", "prediction")
            pod_name: Name of the pod that triggered the alert
            risk_score: Risk score (0.0-1.0)
            action_taken: Remediation action taken (e.g., "pod_restart", "node_cordon")
            details: Additional details (JSON string or free text)
            status: Alertmanager lifecycle state — "firing" (default) or
                "resolved". Resolved closes the same incident (same
                alert_type + pod) instead of opening a new one, so operators
                see a task complete rather than double-alert.
            namespace: Explicit namespace of the pod/deployment; defaults to
                whatever is parsed from ``pod_name`` when empty.
            deployment: Owning deployment, when known. Enables deployment-scoped
                dedupe (see docstring) and a deployment label on the payload.

        Returns:
            (email_sent, webhook_sent) tuple of booleans
        """
        timestamp = _utc_now()

        channel = self.channel
        email_sent = False
        webhook_sent = False

        # C10: last-resort identical-alert dedupe + burst cap at the delivery
        # boundary (the reconcile layer already throttles per key). Only
        # applies when a channel would actually deliver; channel="none" is a
        # pure history recorder and never filtered.
        drop_reason: Optional[str] = None
        # Deployment-aware dedupe: two ephemeral pods of the same deployment
        # share one fingerprint (delivered once at deployment scope). Without
        # a deployment we fall back to the legacy per-pod fingerprint so a
        # bare pod key still dedupes exactly like before.
        if deployment:
            effective_ns = namespace
            if not effective_ns and "/" in pod_name:
                effective_ns, _, _ = pod_name.partition("/")
            fingerprint = (alert_type, effective_ns, deployment, status, action_taken, details)
        else:
            fingerprint = (alert_type, pod_name, "", status, action_taken, details)
        if config.NOTIFY_DEDUPE_ENABLED and channel != "none":
            now = _time.time()
            self._dedupe_stamps = {
                k: v for k, v in self._dedupe_stamps.items()
                if now - v < config.NOTIFY_DEDUPE_WINDOW
            }
            if fingerprint in self._dedupe_stamps:
                drop_reason = "deduped"
            else:
                self._burst_ts = [
                    ts for ts in self._burst_ts
                    if now - ts < config.NOTIFY_BURST_WINDOW
                ]
                if len(self._burst_ts) >= config.NOTIFY_BURST_LIMIT:
                    drop_reason = "capped"
        if drop_reason is not None:
            self.history.append(
                {
                    "timestamp": timestamp,
                    "alert_type": alert_type,
                    "pod_name": pod_name,
                    "namespace": namespace,
                    "deployment": deployment,
                    "risk_score": risk_score,
                    "action_taken": action_taken,
                    "status": status,
                    "email_sent": False,
                    "webhook_sent": False,
                    "channel": channel,
                    "deduped": True,
                    "reason": drop_reason,
                }
            )
            if len(self.history) > 100:
                self.history = self.history[-100:]
            if drop_reason == "deduped":
                self.deduped_count += 1
            else:
                self.capped_count += 1
            return False, False

        if channel in ("email", "both"):
            # Email
            subject = f"{alert_type}: {pod_name}"
            body = (
                f"Predictive-Agent Alert\n"
                f"=======================\n\n"
                f"Timestamp: {timestamp}\n"
                f"Alert Type: {alert_type}\n"
                f"Pod: {pod_name}\n"
                f"Risk Score: {risk_score:.1f}\n"
                f"Action Taken: {action_taken}\n"
                f"Details: {details}\n"
            )
            email_sent = self.email.send(subject, body)

        if channel in ("matrix", "both", "webhook"):
            if channel == "both":
                # Legacy plain JSON webhook payload
                payload = {
                    "alert_type": alert_type,
                    "pod_name": pod_name,
                    "risk_score": risk_score,
                    "action_taken": action_taken,
                    "details": details,
                    "timestamp": timestamp,
                }
            else:
                # Default: Alertmanager v4 schema for the matrix alertbridge.
                payload = build_alertmanager_payload(
                    alert_type=alert_type,
                    pod_name=pod_name,
                    risk_score=risk_score,
                    action_taken=action_taken,
                    details=details,
                    status=status,
                    namespace=namespace,
                    deployment=deployment,
                )
            webhook_sent = self.webhook.send(payload)

        # Record in history (dropped repeats also land here, above)
        self.history.append(
            {
                "timestamp": timestamp,
                "alert_type": alert_type,
                "pod_name": pod_name,
                "namespace": namespace,
                "deployment": deployment,
                "risk_score": risk_score,
                "action_taken": action_taken,
                "status": status,
                "email_sent": email_sent,
                "webhook_sent": webhook_sent,
                "channel": channel,
                "deduped": False,
            }
        )

        # Keep last 100 notifications
        if len(self.history) > 100:
            self.history = self.history[-100:]

        # A real delivery updates the dedupe stamp + burst ledger; a drop
        # (handled above) never does, so repeats can fire again after the
        # original window elapses.
        if email_sent or webhook_sent:
            now = _time.time()
            self._dedupe_stamps[fingerprint] = now
            self._burst_ts.append(now)
            self.sent_count += 1

        return email_sent, webhook_sent

    def dedupe_stats(self) -> dict:
        """C10 observability: how many alerts were filtered at the boundary."""
        return {
            "sent_count": self.sent_count,
            "deduped_count": self.deduped_count,
            "capped_count": self.capped_count,
            "window_s": config.NOTIFY_DEDUPE_WINDOW,
            "burst_limit": config.NOTIFY_BURST_LIMIT,
            "burst_window_s": config.NOTIFY_BURST_WINDOW,
        }

    def notify_alertmanager(
        self,
        alert_type: str,
        pod_name: str,
        risk_score: float,
        action_taken: str = "",
        details: str = "",
        status: str = "firing",
        namespace: str = "",
        deployment: str = "",
        **kwargs,
    ) -> bool:
        """Emit an incident to incident-bridge in Alertmanager webhook format.

        Incident bridges are HTTP receivers, so this sends only via the
        webhook channel (no email). The payload is built with
        build_alertmanager_payload() and the outcome is recorded in history
        with ``format: "alertmanager"``. Returns True when the webhook
        accepted the payload (or none is configured); never raises.
        """
        timestamp = _utc_now()
        payload = build_alertmanager_payload(
            alert_type=alert_type,
            pod_name=pod_name,
            risk_score=risk_score,
            action_taken=action_taken,
            details=details,
            status=status,
            namespace=namespace,
            deployment=deployment,
            **kwargs,
        )
        webhook_sent = self.webhook.send(payload)

        self.history.append(
            {
                "timestamp": timestamp,
                "alert_type": alert_type,
                "pod_name": pod_name,
                "namespace": namespace,
                "deployment": deployment,
                "risk_score": risk_score,
                "action_taken": action_taken,
                "status": status,
                "format": "alertmanager",
                "email_sent": False,
                "webhook_sent": webhook_sent,
            }
        )

        # Keep last 100 notifications
        if len(self.history) > 100:
            self.history = self.history[-100:]

        return webhook_sent

    def get_history(self, limit: int = 20) -> list[dict]:
        """Return recent notification history."""
        return self.history[-limit:]


def create_notifier_from_config() -> NotificationManager:
    """Create a NotificationManager configured from environment variables.

    Reads os.environ at call time (not import time) for testability.
    """
    # Parse comma-separated email recipients
    alert_to = os.environ.get("ALERT_EMAIL_TO", "tobias.weiss@uni-marburg.de")
    to_addrs = [addr.strip() for addr in alert_to.split(",") if addr.strip()]

    email = EmailNotifier(
        host=os.environ.get("SMTP_HOST", "smtp.uni-marburg.de"),
        port=int(os.environ.get("SMTP_PORT", "25")),
        user=os.environ.get("SMTP_USER", ""),
        password=os.environ.get("SMTP_PASSWORD", ""),
        from_addr=os.environ.get("ALERT_EMAIL_FROM", "tobias.weiss@uni-marburg.de"),
        to_addrs=to_addrs,
        use_tls=os.environ.get("SMTP_USE_TLS", "true").lower() in ("true", "1", "yes"),
    )

    webhook = WebhookNotifier(
        url=os.environ.get("WEBHOOK_URL", ""),
        timeout=int(os.environ.get("WEBHOOK_TIMEOUT", "10")),
    )

    return NotificationManager(
        email_notifier=email, webhook_notifier=webhook, channel=os.environ.get("NOTIFY_CHANNEL", "matrix")
    )
