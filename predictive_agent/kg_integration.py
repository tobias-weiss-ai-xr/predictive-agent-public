"""Knowledge graph integration for impact-aware risk scoring.

Queries the Graphiti MCP knowledge graph to determine the blast radius of a pod
— how many other pods depend on it through seeded service-dependency edges.
This feeds into the risk scorer to escalate risk for pods with high dependency
impact. The KG is used additively: its service-dependency count is compared with
observed cluster topology, and only a larger KG value is treated as authoritative.

Uses the Graphiti MCP REST API (search_nodes endpoint) with Mcp-Session-Id header.
If Graphiti MCP is unavailable, the client itself returns 0 (graceful
degradation). Callers that must never report a silently-zero impact should use
:func:`resolve_blast_radius` instead: it keeps the KG authoritative and falls
back to observed cluster topology (deployment replicas, node co-tenants,
explicitly known service dependencies), tagging which source produced the value.
"""

import base64
import json
import logging
import os
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

GRAPHITI_MCP_URL = os.environ.get("GRAPHITI_MCP_URL", "http://127.0.0.1:8000")
# Backward compatibility alias
DGRAPH_URL = GRAPHITI_MCP_URL
BLAST_RADIUS_CACHE_SECONDS = int(os.environ.get("BLAST_RADIUS_CACHE_SECONDS", "300"))
KG_SNAPSHOT_LIMIT = int(os.environ.get("KG_SNAPSHOT_LIMIT", "5000"))
# HTTP Basic credential "user:pass" — sent as an Authorization: Basic header on
# every request when non-empty. The production Graphiti MCP endpoint requires
# Basic Auth (since 2026-08-16).
GRAPHITI_AUTH = os.environ.get("GRAPHITI_AUTH", "")
GRAPHITI_TIMEOUT = int(os.environ.get("GRAPHITI_TIMEOUT", "5"))
# FastMCP auto-enables DNS-rebinding protection for its bound host. The cluster
# service is addressed by a Kubernetes DNS name, so requests must carry the
# loopback Host header the server allows (localhost:8000); otherwise it returns
# 421 Misdirected Request / Invalid Host header.
GRAPHITI_HOST_HEADER = os.environ.get("GRAPHITI_HOST_HEADER", "localhost:8000")


class GraphitiMCPClient:
    """Thin Graphiti MCP HTTP client for blast-radius queries.

    Uses the Graphiti MCP REST API to search for nodes and their dependencies.
    Falls back gracefully when Graphiti MCP is not running.
    """

    def __init__(self, url: str = GRAPHITI_MCP_URL, timeout: int = GRAPHITI_TIMEOUT,
                 group_ids: Optional[list[str]] = None):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.group_ids = group_ids  # optional KB group scope for search_nodes
        self._session_id = str(uuid.uuid4())  # placeholder until server issues one
        self._initialized = False
        self._cache: dict[str, tuple[float, int]] = {}  # pod_key -> (timestamp, blast_radius) for legacy node queries
        self._facts_cache: dict[tuple[str, str, str], tuple[float, int]] = {}  # (pod_key, workload, node_name) -> (timestamp, blast_radius)
        self._deployment_cache: dict[tuple[str, str], tuple[float, int]] = {}  # (namespace, workload) -> (timestamp, siblings)
        self._node_cache: dict[str, tuple[float, int]] = {}  # node_name -> (timestamp, siblings capped)
        self._snapshot: Optional[dict[str, dict[str, int]]] = None
        self._snapshot_ts = 0.0
        self._deps_snapshot: Optional[dict[str, int]] = None
        self._deps_snapshot_ts = 0.0

    def _auth_headers(self) -> dict:
        """Authorization headers derived from GRAPHITI_AUTH (empty -> {})."""
        if not GRAPHITI_AUTH:
            return {}
        token = base64.b64encode(GRAPHITI_AUTH.encode()).decode()
        return {"Authorization": f"Basic {token}"}

    def _ensure_initialized(self) -> bool:
        """Run the MCP initialize handshake once (Streamable HTTP).

        Returns False when the endpoint is unreachable — callers degrade to 0.
        """
        if self._initialized:
            return True
        init = self._post(
            self.url,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "predictive-agent", "version": "4.0.0"},
                },
            },
            capture_session=True,
        )
        if init is None:
            return False
        # Complete the handshake; response body is ignored per spec.
        self._post(self.url, {"jsonrpc": "2.0", "method": "notifications/initialized"})
        self._initialized = True
        return True

    def _parse_body(self, raw: bytes, content_type) -> Optional[dict]:
        """Parse a plain-JSON or SSE (data: lines) response body."""
        text = raw.decode()
        if isinstance(content_type, str) and "text/event-stream" in content_type:
            for line in text.splitlines():
                if line.startswith("data: "):
                    text = line[len("data: "):]
                    break
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            return None
        # Unwrap a JSON-RPC tools/call envelope: {"result": {"content": [{"text": "..."}]}}
        result = parsed.get("result")
        if isinstance(result, dict):
            if "error" in parsed:
                logger.debug("Graphiti MCP JSON-RPC error: %s", parsed["error"])
                return None
            content = result.get("content")
            if isinstance(content, list) and content and isinstance(content[0], dict):
                text = content[0].get("text", "")
                try:
                    inner = json.loads(text)
                    if isinstance(inner, dict):
                        return inner
                except (json.JSONDecodeError, ValueError):
                    pass
            return result
        if "error" in parsed:
            logger.debug("Graphiti MCP JSON-RPC error: %s", parsed["error"])
            return None
        return parsed

    def _post(self, url: str, data: Optional[dict] = None,
              capture_session: bool = False) -> Optional[dict]:
        """POST a JSON payload to the Graphiti MCP endpoint.

        Returns None on any error (unreachable, auth failure, bad payload).
        When capture_session is True, adopts the server-issued Mcp-Session-Id.
        """
        try:
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
            }
            if GRAPHITI_HOST_HEADER:
                headers["Host"] = GRAPHITI_HOST_HEADER
            headers.update(self._auth_headers())
            if not capture_session:
                headers["Mcp-Session-Id"] = self._session_id
            body = json.dumps(data).encode() if data is not None else None
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                if capture_session:
                    session = resp.headers.get("Mcp-Session-Id")
                    if isinstance(session, str) and session:
                        self._session_id = session
                return self._parse_body(resp.read(), resp.headers.get("Content-Type"))
        except (urllib.error.URLError, json.JSONDecodeError, OSError, ValueError) as e:
            logger.debug("Graphiti MCP request failed: %s", e)
            return None

    def search_nodes(self, query: str, limit: int = 100,
                     group_ids: Optional[list[str]] = None) -> Optional[dict]:
        """Search for nodes in the knowledge graph using the Graphiti MCP API.
        
        Args:
            query: Search query string
            limit: Maximum number of results
            group_ids: Optional KB group scope. When provided it overrides the
                client-level default (self.group_ids); otherwise the client
                default is used. When neither is set, no group_ids argument is
                sent to the MCP tool.
            
        Returns:
            API response as dict, or None on error
        """
        if not self._ensure_initialized():
            return None
        arguments = {"query": query, "limit": limit}
        effective_group_ids = self.group_ids if group_ids is None else group_ids
        if effective_group_ids:
            arguments["group_ids"] = effective_group_ids
        return self._post(
            self.url,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "search_nodes", "arguments": arguments},
            },
        )

    def search_facts(self, query: str, limit: int = 100,
                     group_ids: Optional[list[str]] = None) -> Optional[dict]:
        """Search Graphiti facts (edges) by their natural-language fact text.

        Graphiti's ``search_nodes`` returns nodes without their incident edges;
        blast radius needs the relationship edges. ``search_memory_facts`` uses
        the edge fulltext index and returns ``{"facts": [...]}``.
        """
        if not self._ensure_initialized():
            return None
        arguments = {"query": query, "max_facts": limit}
        effective_group_ids = self.group_ids if group_ids is None else group_ids
        if effective_group_ids:
            arguments["group_ids"] = effective_group_ids
        return self._post(
            self.url,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "search_memory_facts", "arguments": arguments},
            },
        )

    @staticmethod
    def _facts_from_result(result: Optional[dict]) -> List[dict]:
        if not isinstance(result, dict):
            return []
        facts = result.get("facts", [])
        if not facts:
            data = result.get("data", {})
            if isinstance(data, dict):
                facts = data.get("facts", [])
        return [fact for fact in facts if isinstance(fact, dict)]

    def _topology_snapshot(self) -> Optional[dict[str, dict[str, int]]]:
        """Fetch all deployment/node facts once and cache aggregate sibling counts.

        Two broad ``search_memory_facts`` calls replace one call per workload and
        one per node. Missing keys fall back to the per-key queries below.
        """
        if self._snapshot is not None:
            if time.time() - self._snapshot_ts < BLAST_RADIUS_CACHE_SECONDS:
                return self._snapshot

        dep_sources: dict[str, set[str]] = {}
        node_sources: dict[str, set[str]] = {}
        queries = (
            ("belongs to deployment", " belongs to deployment ", dep_sources),
            ("runs on node", " runs on node ", node_sources),
        )
        for query, marker, bucket in queries:
            result = self.search_facts(query, limit=KG_SNAPSHOT_LIMIT)
            facts = self._facts_from_result(result)
            for fact in facts:
                text = str(fact.get("fact", ""))
                if marker not in text:
                    continue
                key = text.split(marker, 1)[1].strip()
                source_uuid = fact.get("source_node_uuid")
                if key and source_uuid:
                    bucket.setdefault(key, set()).add(source_uuid)

        self._snapshot = {
            "deployments": {
                key: max(0, len(sources) - 1)
                for key, sources in dep_sources.items()
            },
            "nodes": {
                key: max(0, len(sources) - 1)
                for key, sources in node_sources.items()
            },
        }
        self._snapshot_ts = time.time()
        return self._snapshot

    def _dependency_snapshot(self) -> Optional[dict[str, int]]:
        """Fetch all service-dependency facts once and cache dependent-pod counts.

        Seed edges are ``dependent_pod -[DEPENDS_ON]-> source_deployment`` with
        fact text ``<dependent_pod> depends on deployment <source_deployment>``.
        The count per source deployment is the number of dependent pods, which
        is the additive blast-radius signal the topology does not provide.
        """
        if self._deps_snapshot is not None:
            if time.time() - self._deps_snapshot_ts < BLAST_RADIUS_CACHE_SECONDS:
                return self._deps_snapshot

        result = self.search_facts("depends on deployment", limit=KG_SNAPSHOT_LIMIT)
        facts = self._facts_from_result(result)
        marker = " depends on deployment "
        sources: dict[str, set[str]] = {}
        for fact in facts:
            text = str(fact.get("fact", ""))
            if marker not in text:
                continue
            key = text.split(marker, 1)[1].strip()
            source_uuid = fact.get("source_node_uuid")
            if key and source_uuid:
                sources.setdefault(key, set()).add(source_uuid)

        self._deps_snapshot = {key: len(uuids) for key, uuids in sources.items()}
        self._deps_snapshot_ts = time.time()
        return self._deps_snapshot

    def _deployment_radius(self, namespace: str, workload: str) -> int:
        """Sibling-pod count for a deployment, cached once per workload."""
        workload = (workload or "").strip()
        if not workload:
            return 0
        key = (namespace, workload)
        cached = self._deployment_cache.get(key)
        if cached is not None:
            ts, radius = cached
            if time.time() - ts < BLAST_RADIUS_CACHE_SECONDS:
                return radius

        result = self.search_facts(workload)
        facts = self._facts_from_result(result)
        suffix = f"belongs to deployment {namespace}/{workload}"
        source_uuids = set()
        for fact in facts:
            text = str(fact.get("fact", ""))
            # Test fixtures may omit fact; production edges always carry it.
            if text and suffix not in text:
                continue
            source_uuid = fact.get("source_node_uuid")
            if source_uuid:
                source_uuids.add(source_uuid)
        radius = max(0, len(source_uuids) - 1)
        self._deployment_cache[key] = (time.time(), radius)
        return radius

    def _node_radius(self, node_name: str) -> int:
        """Co-tenancy count for a node, cached once per node and capped."""
        node_name = (node_name or "").strip()
        if not node_name:
            return 0
        cached = self._node_cache.get(node_name)
        if cached is not None:
            ts, radius = cached
            if time.time() - ts < BLAST_RADIUS_CACHE_SECONDS:
                return radius

        result = self.search_facts(node_name)
        facts = self._facts_from_result(result)
        suffix = f"runs on node {node_name}"
        source_uuids = set()
        for fact in facts:
            text = str(fact.get("fact", ""))
            if text and suffix not in text:
                continue
            source_uuid = fact.get("source_node_uuid")
            if source_uuid:
                source_uuids.add(source_uuid)
        radius = max(0, len(source_uuids) - 1)
        if TOPOLOGY_SHARED_NODE_MAX > 0:
            radius = min(radius, TOPOLOGY_SHARED_NODE_MAX)
        self._node_cache[node_name] = (time.time(), radius)
        return radius

    def get_blast_radius_from_facts(self, pod_key: str, *, workload: str = "",
                                    node_name: str = "") -> int:
        """Blast radius from Graphiti relationship facts.

        The seed graph has topology edges ``pod -[belongs_to]-> deployment`` and
        ``pod -[runs_on]-> node`` plus additive ``dependent_pod -[DEPENDS_ON]->
        source_deployment`` edges from the cluster-internal component graph.
        The topology legs mirror the local fallback; the dependency leg is the
        only graph data that can add impact not observable from Kubernetes
        topology. The returned value is the maximum of all three legs.

        Returns 0 when Graphiti is unreachable, the graph has no matching
        facts, or no query key is available.
        """
        cache_key = (pod_key, workload, node_name)
        cached = self._facts_cache.get(cache_key)
        if cached is not None:
            ts, radius = cached
            if time.time() - ts < BLAST_RADIUS_CACHE_SECONDS:
                return radius

        namespace, _, _ = pod_key.partition("/")
        workload_key = f"{namespace}/{workload}" if workload else ""
        snapshot = self._topology_snapshot()
        if snapshot is not None:
            workload_radius = snapshot["deployments"].get(workload_key)
            if workload_radius is None:
                workload_radius = self._deployment_radius(namespace, workload)
            node_radius = snapshot["nodes"].get(node_name)
            if node_radius is None:
                node_radius = self._node_radius(node_name)
            if TOPOLOGY_SHARED_NODE_MAX > 0:
                node_radius = min(node_radius, TOPOLOGY_SHARED_NODE_MAX)
        else:
            workload_radius = self._deployment_radius(namespace, workload)
            node_radius = self._node_radius(node_name)
        dependency_radius = 0
        if workload_key:
            dependencies = self._dependency_snapshot()
            if dependencies is not None:
                dependency_radius = dependencies.get(workload_key, 0)
        radius = max(workload_radius, node_radius, dependency_radius)
        self._facts_cache[cache_key] = (time.time(), radius)
        return radius
    def get_blast_radius(self, pod_key: str) -> int:
        """Get the blast radius (dependent count) for a pod.

        This queries the knowledge graph for all nodes that depend on the
        given pod, either directly or transitively. Returns 0 if Graphiti MCP
        is unavailable or the pod is not in the graph.

        Args:
            pod_key: Pod identifier (namespace/name)

        Returns:
            Number of dependent nodes (pods, services, namespaces).
        """
        # Check cache
        cached = self._cache.get(pod_key)
        if cached is not None:
            ts, radius = cached
            if time.time() - ts < BLAST_RADIUS_CACHE_SECONDS:
                return radius

        # Query Graphiti MCP for dependent nodes
        # We search for the pod by name and then traverse dependencies
        namespace, _, name = pod_key.partition("/")

        # Search for the specific pod node
        search_result = self.search_nodes(f"{name}")
        if search_result is None:
            self._cache[pod_key] = (time.time(), 0)
            return 0

        # Extract nodes from the response
        # The Graphiti MCP API returns nodes in the response
        nodes = []
        if isinstance(search_result, dict):
            nodes = search_result.get("nodes", [])
            if not nodes:
                # Try other response formats
                nodes = search_result.get("data", [])
                if isinstance(nodes, dict):
                    nodes = nodes.get("nodes", [])

        if not nodes:
            self._cache[pod_key] = (time.time(), 0)
            return 0

        # Find our specific pod (match by name and namespace if available)
        target_node = None
        for node in nodes:
            if isinstance(node, dict):
                node_name = node.get("name", node.get("k8s_pod_name", ""))
                node_ns = node.get("namespace", node.get("k8s_pod_namespace", ""))
                if node_name == name and (not namespace or node_ns == namespace):
                    target_node = node
                    break

        if target_node is None:
            self._cache[pod_key] = (time.time(), 0)
            return 0

        # Count dependent nodes from the target node
        dependent_uids = set()

        # Look for dependency relationships in the response
        if isinstance(target_node, dict):
            # Check for direct dependencies
            deps = target_node.get("dependencies", [])
            for dep in deps:
                if isinstance(dep, dict):
                    uid = dep.get("uid", dep.get("id", ""))
                    if uid:
                        dependent_uids.add(uid)

            # Check for reverse dependencies (~depends_on, ~pod_node)
            rev_deps = target_node.get("~depends_on", [])
            for dep in rev_deps:
                if isinstance(dep, dict):
                    uid = dep.get("uid", dep.get("id", ""))
                    if uid:
                        dependent_uids.add(uid)

            rev_node_deps = target_node.get("~pod_node", [])
            for dep in rev_node_deps:
                if isinstance(dep, dict):
                    uid = dep.get("uid", dep.get("id", ""))
                    if uid:
                        dependent_uids.add(uid)

        radius = len(dependent_uids)
        self._cache[pod_key] = (time.time(), radius)
        return radius

    def get_node_blast_radius(self, node_name: str) -> int:
        """Get blast radius for a node (all pods on that node)."""
        search_result = self.search_nodes(node_name)
        if search_result is None:
            return 0

        nodes = []
        if isinstance(search_result, dict):
            nodes = search_result.get("nodes", [])
            if not nodes:
                nodes = search_result.get("data", [])
                if isinstance(nodes, dict):
                    nodes = nodes.get("nodes", [])

        # Count pods on this node
        pod_count = 0
        for node in nodes:
            if isinstance(node, dict):
                node_type = node.get("type", node.get("dgraph.type", ""))
                node_val = node.get("k8s_pod_node", "")
                if node_type == "K8sPod" and node_val == node_name:
                    pod_count += 1
                elif node_type == "Node" and node.get("name", "") == node_name:
                    # If this is the node itself, it might have pod count
                    pod_count = int(node.get("pod_count", node.get("count", 0)) or 0)
                    break

        return pod_count

    def health(self) -> bool:
        """Check whether the Graphiti MCP endpoint completes the MCP handshake.

        The combined Graphiti/FalkorDB service does not expose a ``/health``
        route, so a GET probe reports unavailable even when MCP works. The
        Streamable-HTTP initialize handshake is the correct liveness check.
        """
        return self._ensure_initialized()

    def clear_cache(self) -> None:
        """Clear the blast radius cache."""
        self._cache.clear()
        self._facts_cache.clear()
        self._deployment_cache.clear()
        self._node_cache.clear()
        self._snapshot = None
        self._snapshot_ts = 0.0
        self._deps_snapshot = None
        self._deps_snapshot_ts = 0.0


# Backward compatibility alias
KnowledgeGraphClient = GraphitiMCPClient


# Singleton instance (lazy-initialized)
_kg_client: Optional[GraphitiMCPClient] = None


def _parse_kb_groups(raw: Optional[str]) -> Optional[list[str]]:
    """Parse the KB_GROUPS env value into a list of trimmed, non-empty group ids.

    Comma-separated values are trimmed and empty entries dropped. Returns None
    when the env var is unset/empty or contains no usable entries, so the
    caller keeps today's behavior of not sending a group_ids argument at all.
    """
    if not raw:
        return None
    groups = [part.strip() for part in raw.split(",") if part.strip()]
    return groups or None


def get_kg_client() -> Optional[GraphitiMCPClient]:
    """Get the singleton GraphitiMCPClient instance.

    Returns None if GRAPHITI_MCP_URL is not set or Graphiti MCP is unreachable on init.
    The client still works — it returns 0 for all queries when Graphiti MCP is down.

    When the KB_GROUPS env var is set (comma-separated KB group ids), it becomes
    the client's default group scope for blast-radius search queries. When unset,
    no group_ids argument is sent (previous behavior).
    """
    global _kg_client
    if _kg_client is None:
        _kg_client = GraphitiMCPClient(group_ids=_parse_kb_groups(os.environ.get("KB_GROUPS")))
    return _kg_client


# ── Blast-radius resolution: KG-first with a topology fallback (R3-P3T1) ─────
#
# Live observation: /posture showed blast_radius=0 for every pod, so the
# REMEDIATION_BLAST_RADIUS_MAX review gate was idle even though the graph held
# dependency data. Two gaps caused it:
#   1. the reconcile loop collapsed the KG answer to a bare int and defaulted
#      to 0 on *any* failure — "no dependents" and "no data" were
#      indistinguishable, and nothing recorded which one it was;
#   2. when the KG was unreachable there was no second source, so the impact
#      signal silently vanished from the risk score.
#
# resolve_blast_radius() closes both: a nonzero KG answer always wins (a
# populated graph is never masked by an estimate), and otherwise a *conservative
# estimate derived from observed cluster topology* is used and tagged. The
# fallback only counts relationships the cluster itself proves (same
# Deployment/ReplicaSet, same node, operator-declared service dependencies) —
# it never invents edges, and it is not a policy change: the
# REMEDIATION_BLAST_RADIUS_MAX threshold is untouched.

#: Source tag — value came from the knowledge graph (authoritative).
SOURCE_KG = "kg"
#: Source tag — sibling replicas of the same Deployment/ReplicaSet.
SOURCE_TOPOLOGY_REPLICAS = "topology:replicas"
#: Source tag — pods co-scheduled on the same node (shared fate).
SOURCE_TOPOLOGY_SHARED_NODE = "topology:shared_node"
#: Source tag — operator-declared service dependencies.
SOURCE_TOPOLOGY_SERVICE_DEPS = "topology:service_dependencies"
#: Source tag — no KG data and no topology signal (genuine 0).
SOURCE_NONE = "none"

# Operator-declared service dependencies ("ns/name=count" or "name=count",
# comma-separated), e.g.
#   BLAST_RADIUS_KNOWN_DEPENDENCIES="prod/postgres=40,prod/api=12"
# Only the listed pods/services get a service-dependency contribution: this is
# the one signal that is *declared* rather than observed, so an unlisted pod
# contributes nothing instead of inheriting a made-up edge.
KNOWN_DEPENDENCIES_ENV = "BLAST_RADIUS_KNOWN_DEPENDENCIES"

# Co-tenancy is shared fate, not a dependency edge: it is bounded so a dense
# node cannot push every pod it hosts into the destructive-gate band on
# co-tenancy alone. 0 disables the signal.
TOPOLOGY_SHARED_NODE_MAX = int(os.environ.get("BLAST_RADIUS_SHARED_NODE_MAX", "5"))


@dataclass(frozen=True)
class BlastRadiusResult:
    """A blast-radius value plus the source that produced it.

    ``source`` is one of the ``SOURCE_*`` tags above (``detail`` carries the
    human-readable evidence, e.g. ``"deployment replicas=3"``), so a consumer
    can tell an authoritative graph answer from a topology estimate from a
    genuine zero. Casts to ``int`` for callers that only need the number.
    """

    radius: int = 0
    source: str = SOURCE_NONE
    detail: str = ""

    def __int__(self) -> int:
        return self.radius


def _parse_known_dependencies(raw: Optional[str]) -> Dict[str, int]:
    """Parse ``"ns/name=count,name=count"`` into ``{key: dependent count}``.

    Malformed entries (no count, non-numeric, zero/negative count) are dropped
    rather than guessed at. Keys are matched exactly, so an unlisted pod never
    inherits a dependency edge.
    """
    if not raw:
        return {}
    out: Dict[str, int] = {}
    for part in raw.split(","):
        entry = part.strip()
        if not entry or "=" not in entry:
            continue
        key, _, count_raw = entry.partition("=")
        key = key.strip()
        try:
            count = int(count_raw.strip())
        except ValueError:
            logger.debug("Ignoring malformed blast-radius dependency entry %r", entry)
            continue
        if key and count > 0:
            out[key] = count
    return out


def get_known_service_dependencies() -> Dict[str, int]:
    """Operator-declared service dependencies from ``BLAST_RADIUS_KNOWN_DEPENDENCIES``.

    Returns an empty mapping when the env var is unset/empty — the fallback then
    contributes nothing for service dependencies instead of inventing them.
    """
    return _parse_known_dependencies(os.environ.get(KNOWN_DEPENDENCIES_ENV))


def topology_blast_radius(
    pod_key: str,
    *,
    replicas: int = 0,
    shared_node_pods: int = 0,
    known_dependencies: Optional[Dict[str, int]] = None,
    workload: str = "",
    node_name: str = "",
) -> BlastRadiusResult:
    """Estimate a blast radius from observed cluster topology only.

    Three conservative signals, each of which must be backed by real cluster
    data (nothing is inferred from names, namespaces or guesses):

    * ``replicas`` — the owning Deployment/ReplicaSet scale. The pod's sibling
      replicas (``replicas - 1``) share its fate: an owner-level remediation
      (rollout restart, scale-down, bad revision) hits all of them.
    * ``shared_node_pods`` — pods co-scheduled on the same node (the same
      relationship the KG expresses through ``~pod_node`` edges), bounded by
      :data:`TOPOLOGY_SHARED_NODE_MAX`.
    * ``known_dependencies`` — operator-declared dependents of this exact pod
      key, its bare pod name, or its owning workload (``workload`` — the
      Deployment name, since pods carry a random suffix).

    The strongest single signal wins so the ``source`` tag describes the number
    it is attached to. With no signal at all the result is ``(0, "none")`` — a
    genuine zero, not a fabricated one.
    """
    candidates: List[Tuple[int, str, str]] = []

    replicas = int(replicas or 0)
    if replicas > 1:
        candidates.append((replicas - 1, SOURCE_TOPOLOGY_REPLICAS,
                           f"deployment replicas={replicas}"))

    shared = int(shared_node_pods or 0)
    if shared > 0:
        if TOPOLOGY_SHARED_NODE_MAX > 0:
            shared = min(shared, TOPOLOGY_SHARED_NODE_MAX)
        candidates.append((shared, SOURCE_TOPOLOGY_SHARED_NODE,
                           f"co-scheduled pods on node={shared}"))

    deps = known_dependencies or {}
    namespace, _, name = pod_key.partition("/")
    workload = (workload or "").strip()
    declared = 0
    for key in (pod_key, name, workload, f"{namespace}/{workload}" if workload else ""):
        if key and key in deps:
            declared = int(deps[key] or 0)
            break
    if declared > 0:
        candidates.append((declared, SOURCE_TOPOLOGY_SERVICE_DEPS,
                           f"declared dependents={declared}"))

    if not candidates:
        return BlastRadiusResult(0, SOURCE_NONE, "no kg data and no topology signal")
    radius, source, detail = max(candidates, key=lambda item: item[0])
    return BlastRadiusResult(radius, source, detail)


def resolve_blast_radius(
    pod_key: str,
    kg_client: Optional[GraphitiMCPClient] = None,
    *,
    replicas: int = 0,
    shared_node_pods: int = 0,
    known_dependencies: Optional[Dict[str, int]] = None,
    workload: str = "",
    node_name: str = "",
) -> BlastRadiusResult:
    """Resolve a pod's blast radius: additive KG dependency first, topology second.

    The graph's topology legs duplicate the local fallback, so they are not
    treated as authoritative by themselves. A KG value larger than the observed
    topology estimate is returned tagged :data:`SOURCE_KG`; otherwise the
    topology estimate wins with its own tag. This keeps the graph additive and
    avoids labelling an equal duplicative value as KG-derived.

    Never raises: an exception from the KG client is logged and treated as
    "unavailable".
    """
    fallback = topology_blast_radius(
        pod_key,
        replicas=replicas,
        shared_node_pods=shared_node_pods,
        known_dependencies=known_dependencies,
        workload=workload,
    )
    if kg_client is not None:
        try:
            if hasattr(kg_client, "get_blast_radius_from_facts"):
                radius = int(kg_client.get_blast_radius_from_facts(
                    pod_key, workload=workload, node_name=node_name
                ) or 0)
            else:
                radius = int(kg_client.get_blast_radius(pod_key) or 0)
        except Exception as e:  # noqa: BLE001 - KG must never break the caller
            logger.debug("KG blast-radius query failed for %s: %s", pod_key, e)
        else:
            if radius > fallback.radius:
                return BlastRadiusResult(radius, SOURCE_KG, "knowledge graph dependency")
            logger.debug(
                "KG radius %s is not additive beyond topology %s for %s",
                radius, fallback.radius, pod_key,
            )
    return fallback
