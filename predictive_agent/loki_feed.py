"""LokiLogFeed — periodic LogQL error sweep feeding per-pod risk boost.

A lightweight, optional, never-raising watch layer that surfaces *log-level*
signals the resource-prediction model cannot see from pod metrics: a
namespace/pod with a log-error burst (Slave-SQL replays, table-already-exists,
ECONNREFUSED) but no CPU/memory/restart stress stays invisible to the risk
model unless the operator also watches Loki.

Every reconcile cycle the feed runs one LogQL instant query against
``{LOKI_URL}/loki/api/v1/query`` (anonymous read allowed on the fleet) and
counts error lines per ``(namespace, pod)`` over the configured window. Pods
at/above ``LOKI_POD_ERROR_THRESHOLD`` errors per window get
``LOKI_RISK_BOOST`` added to their risk score; ``top_errors`` feeds the
``/trace`` endpoint and LLM context.

Nothing here ever raises; every fetch is bounded by a timeout and returns the
last good data on failure so the reconcile loop is never broken by a dead or
slow Loki.
"""

from __future__ import annotations

import json
import logging
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

# Verified working LogQL (tested 2026-12-03) against Loki 3.7.9:
#   sum by (namespace, pod) (count_over_time({job="kubernetes-pods"}
#     |~ "<pattern>" [5m]))
# The printable default below matches the ALERT pattern; the full query is
# assembled in LokiLogFeed.query so LOKI_ERROR_PATTERN stays the single knob.
DEFAULT_ERROR_PATTERN = r"(?i)level=error|ERROR|WRONGPASS|ECONNREFUSED"


def parse_loki_result(payload):
    """Parse a Loki instant-query result into ``{(namespace, pod): count}``.

    Returns a dict (possibly empty for a clean cluster) on success, or None
    when the payload does not look like ``{status:success, data:{result:[...]}}``
    so the caller can keep its last data. Streams whose metric lacks
    ``namespace`` or ``pod`` keys are skipped defensively.
    """
    if not payload:
        return None
    try:
        results = payload["data"]["result"]
    except (TypeError, KeyError):
        return None
    if not isinstance(results, list):
        return None
    errors: dict[tuple[str, str], float] = {}
    for stream in results:
        if not isinstance(stream, dict):
            continue
        metric = stream.get("metric") or {}
        ns = metric.get("namespace")
        pod = metric.get("pod")
        if not ns or not pod:
            continue
        value = stream.get("value")
        count = 0.0
        if isinstance(value, (list, tuple)) and len(value) >= 2:
            try:
                count = float(value[1])
            except (TypeError, ValueError):
                count = 0.0
        key = (str(ns), str(pod))
        errors[key] = errors.get(key, 0.0) + count
    return errors


class LokiLogFeed:
    """Watch-layer feed over a Loki datasource (anonymous instant queries)."""

    def __init__(
        self,
        loki_url: str = "",
        window: str = "5m",
        pattern: str = "",
        threshold: int = 100,
        boost: float = 0.2,
        timeout_s: float = 10.0,
        top_k: int = 20,
    ):
        self.loki_url = (loki_url or "").rstrip("/")
        self.window = window or "5m"
        self.pattern = pattern or DEFAULT_ERROR_PATTERN
        self.threshold = int(threshold)
        self.boost = float(boost)
        self.timeout_s = float(timeout_s)
        self.top_k = int(top_k)
        self._pod_errors: dict = {}
        self.last_fetch: float = 0.0
        self._last_error: str = ""

    @property
    def enabled(self) -> bool:
        return bool(self.loki_url)

    @property
    def query(self) -> str:
        """LogQL instant query for the error sweep."""
        return (
            'sum by (namespace, pod) (count_over_time({job="kubernetes-pods"} '
            f'|~ "{self.pattern}" [{self.window}]))'
        )

    def _get_json(self, url: str, params=None):
        """GET + JSON parse using stdlib only (no requests in the nix image)."""
        if params:
            sep = "&" if "?" in url else "?"
            url = url + sep + urlencode(params)
        request = Request(url)
        try:
            with urlopen(request, timeout=self.timeout_s) as resp:
                if getattr(resp, "status", 200) != 200:
                    logger.warning("LokiLogFeed: %s -> HTTP %s", url, resp.status)
                    return None
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            logger.warning("LokiLogFeed: %s fetch failed: %s", url, e)
            return None

    def refresh(self) -> None:
        """Run the LogQL error sweep; never raises, keeps last data on failure."""
        if not self.loki_url:
            return
        now = time.time()
        payload = self._get_json(
            self.loki_url + "/loki/api/v1/query",
            params={"query": self.query, "time": str(int(now))},
        )
        errors = parse_loki_result(payload)
        if errors is None:
            self._last_error = "parse failed"
            logger.warning(
                "LokiLogFeed: sweep parse failed; keeping last data"
            )
            return
        self._pod_errors = errors
        self.last_fetch = now
        self._last_error = ""

    def pod_boost(self, namespace: str, pod_name: str = "") -> float:
        """Risk boost (0.0 or configured value) for a pod at/above the threshold."""
        if self.boost <= 0:
            return 0.0
        count = self._pod_errors.get((namespace, pod_name))
        if count is None:
            return 0.0
        if count >= self.threshold:
            return self.boost
        return 0.0

    def top_errors(self, k: int | None = None) -> list:
        """Top ``k`` (default ``top_k``) error producers, sorted desc by count.

        Returns ``[((namespace, pod), count), ...]`` for the /trace endpoint
        and LLM context. Never raises.
        """
        if k is None:
            k = self.top_k
        if k <= 0:
            return []
        return sorted(
            self._pod_errors.items(), key=lambda kv: kv[1], reverse=True
        )[:k]
