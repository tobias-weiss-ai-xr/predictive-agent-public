# predictive-agent Roadmap

*Last updated: 2026-12-05*

Predictive Kubernetes/Docker health monitor. v4.0 shifted from reactive
(detect crash → analyze) to predictive (detect trends → predict failure → warn
before crash). This roadmap extends the design with corpus-grounded patterns
from the 4,392-paper software-development-research corpus.

See `STOIC_UNIX_CORPUS_ALIGNMENT.md` and `AGENTIC_ARCHITECTURE_MATRIX.md` in
the research corpus for full synthesis.

---

## Current State (v4.0)

- **Kalman filter** (2D: level + velocity) for memory/CPU trend estimation
- **Markov chain** (6 states) for pod state transition prediction
- **Bayesian risk scoring** combining 6 signals (memory %, trend, CPU %, restarts, logs, node pressure)
- **LLM analysis** with predictions, uncertainty, time-to-failure (Ollama, Saia, OpenAI-compatible)
- **Remediation actions**: container_restart, pod_restart, node_cordon, scale, rollout_restart, right_size, tune_resources
- **State persistence** to PVC (survives restarts)
- **HTTP server**: /metrics (Prometheus), /status, /predictions, /state, /history, /reanalyze, /cache
- **Health probes**: /healthz, /ready, /startup

---

## In Progress

### P1. Docker Backend — 🟢 monitoring done, remediation gap

**Status:** The original Docker Backend design
(`docs/superpowers/specs/2026-08-20-predictive-agent-docker-backend-design.md`)
was **superseded and largely delivered** by the Docker-native monitoring merge
(2026-08-21, PA-DOCKER series). The old `collector_docker.py` / `COLLECTOR_MODE`
approach was replaced by automatic runtime detection. What remains: Docker
**remediation** is missing, and the orphaned superseded files should be cleaned
up.

**Delivered (Docker-native monitoring, in `main`):**
- `detect_runtime()` — auto-detects Kubernetes vs Docker (socket / env / k8s)
- Docker collection via the docker CLI (`docker ps` / `docker inspect`), not a
  custom unix-socket client
- Containers normalized to the shared Kalman/Markov/Bayesian record shape
  (`runtime == "docker"` branches in `main.py`)
- Node-pressure approximation from host /proc info
- Deployment via `monitoring_agents` Ansible role (docker-compose on legion)
- Backward compatible: kubectl path unchanged

**Rescoped from superseded design → remaining work:**

### D1. Docker Remediation — ✅ delivered

**Delivered (2026-08-29):** `77c1606` re-implemented `container_restart` as
`ContainerRestartAction` (docker CLI `docker restart <name>`, registered only
under Docker runtime), `7d778e7` wired the `DockerSocketClient` Engine-API path
in for Linux hosts. Gated by `REMEDIATION_ENABLED` / `REMEDIATION_DRY_RUN` /
`REMEDIATION_RISK_THRESHOLD` / protected namespaces. Regression tests:
`tests/test_docker_remediation.py` (+ chaos compose profile, `f6f9a74`).

### D2. Remove Orphaned Superseded Files — ✅ delivered

**Delivered (2026-08-31):** `collector_docker.py` and its tests deleted —
nothing imported them (the live `DockerSocketClient` lives in
`actions/container_restart.py`; discovery lives in `collector.py`). The
dead `COLLECTOR_MODE` / unix-socket design and its AF_UNIX-dependent tests
are gone from the suite.

---

## Corpus-Grounded Roadmap (from 4,392-paper SE research)

*Each item cites the paper that motivates it. The predictive-agent already
embodies several Stoic Unix principles (idempotent state persistence, honest
failure via risk thresholds, apatheia via structured Prometheus metrics). These
items extend it with corpus-validated patterns.*

### P2. Binary Observability for Remediation — ✅ delivered

**Delivered (2026-08-29):** `be7184d` — remediation audit log with
`acted`/`skipped`/`failed` outcomes (skips and failures logged at WARN, never
silent), `GET /remediation-log` audit endpoint, and the
`predictive_remediation_total{action, outcome}` Prometheus counter.

### P3. Idempotent Remediation — ✅ delivered

**Delivered (2026-08-29):** `845d689` (AIO-6) — `idempotent` flag +
`idempotency_key` on actions, `REMEDIATION_DEDUP_WINDOW` dedup before
execution (duplicate → skipped and logged), desired-state recording for
`scale`/`tune_resources`, `tests/test_idempotency.py`.

### P4. Degraded-Mode Protocol — ✅ delivered

**Delivered (2026-08-29):** `3dadc51` (AIO-7) — collector health states
`healthy`/`degraded`/`down` (`predictive_collector_state` gauge), `/ready`
returns 503 while degraded/down (200 `/healthz` throughout), last-known-state
operation in degraded mode, immediate full reconcile on recovery.
Hardening: `889a74f` — empty-but-valid collections are no longer misread as
failures (only genuine collector exceptions trigger degraded keep-last-known),
and the `/ready` contract tests were aligned with the 503 behaviour.

### P5. Three-Surface Structured Logging — ✅ delivered

**Delivered (2026-12-03, R1-T3, v4.2.0):** `d21caa1` —
`predictive_agent/log_surfaces.py` adds three structured surfaces
(operational / cognitive / contextual) wired through a single append path:
`emit()`/`record()` honor `LOG_FORMAT=json|text` and `LOG_SURFACES`, never
raise (first sink failure logged once), and per-pod events land in a bounded
2000-entry ring buffer replayed newest-first by `trace()`. `evaluate_pods`
emits `risk_decision` (cog: score vs threshold, chosen action, short
rationale) and `decision_context` (ctx: markov state, memory/cpu pct, Kalman
memory trend, restart/log-error rates) at both the remediation and
below-threshold decision points, exposed via `GET /trace/<pod_key>`. Contract
tests: `tests/test_log_surfaces.py`.

**Motivated by:** AgentTrace (arXiv 2602.10133) — three logging surfaces:
operational, cognitive, contextual. Structured trace as the foundational layer
for security and accountability.

**Problem:** The agent logs to stdout and Prometheus metrics, but does not
separate *what happened* (operational) from *why the agent decided* (cognitive)
from *what state it acted on* (contextual). A post-hoc audit cannot reconstruct
the agent's reasoning.

**Scope:**
- Extend logging with three structured surfaces:
  - **operational:** reconcile cycle, metric collection, remediation execution
  - **cognitive:** risk score computation, threshold comparison, remediation
    decision (why this action, not another)
  - **contextual:** pod state, Kalman estimate, Markov prediction, Bayesian signals
  at the decision point
- `LOG_FORMAT=json` env var for machine consumption (default: text)
- `LOG_SURFACES=op,cog,ctx` env var to select which surfaces to emit
- `/trace/<pod>` endpoint → structured decision trace for a specific pod

**Acceptance gate:** A post-hoc audit of a remediation event can reconstruct
(a) what happened, (b) why the agent chose this action, and (c) what state it
was operating on — from structured logs alone.

### P6. Bounded Remediation Autonomy — 🟡 shipped, unconfigured by default

**Delivered (2026-12-03, R1-T4, v4.2.0):** `74f6531` — review round-trip +
startup guard. `RemediationManager` takes an optional notifier and pushes
every review deferral to the operator channel (`alert_type=review_required`,
details carry `review_id`/`signature`/`tier`/`risk` plus the exact
`POST /review id=<rid>` approval hint), and resolves that alert again when the
review is approved — a notify failure is logged and swallowed so it can never
break the gate. Adds `config.safety_warnings()` (data-driven over the
destructive action flags `node_gc`/`fix_image`/`node_cordon`) logged at WARN
at startup, so an operator can no longer boot with destructive remediation
armed, the review gate off and dry-run off without a loud warning. The
per-tier enforcement (`REMEDIATION_REVIEW_TIER`) remains configuration-gated:
shipped but not armed by default. Tests: `tests/test_review_roundtrip.py`.

**Motivated by:** Closed-Loop Autonomous (arXiv 2604.05000) — bounded autonomy
with checkpoint time budgets, exception handlers, human review gates.
Dichotomy of control: be rigorous about what you control (the remediation
gate), indifferent to what you don't (the pod's state).

**Problem:** The remediator can take high-impact actions (node_cordon, scale)
automatically. `REMEDIATION_ENABLED` and `REMEDIATION_PROTECTED_NS` exist, but
there is no per-action risk tier or human review gate for destructive actions.

**Scope:**
- Risk tiers per action: `safe` (container_restart, rollout_restart),
  `moderate` (scale, tune_resources, right_size), `destructive` (node_cordon)
- `REMEDIATION_REVIEW_TIER=moderate|destructive` → actions at or above this
  tier require human approval via a webhook/notification before execution
- `REMEDIATION_DRY_RUN=1` → log what would happen, execute nothing (already
  exists in the design but formalize it as a first-class mode)
- Per-action checkpoint: `REMEDIATION_TIMEOUT` per action; on expiry, abort and
  log `[op] remediation timeout: action did not complete`
- All destructive actions are logged at WARN and emitted to the notification
  channel (if configured)

**Acceptance gate:** With `REMEDIATION_REVIEW_TIER=moderate`, a `scale` action
is logged but not executed until approved. `node_cordon` always requires review
when `REMEDIATION_REVIEW_TIER=moderate`. `REMEDIATION_DRY_RUN=1` logs all
actions and executes none.

### P7. Self-Healing Prediction Loop — ✅ delivered

**Delivered (2026-12-03, R1-T2, v4.2.0):** `29c827a` — `PredictionResult` now
carries `path`/`degraded`/`reroute_reason`, and `predict()` reroutes
deterministically: when confidence falls below the documented
`KALMAN_MIN_CONFIDENCE` (0.3) the Kalman stage is dropped (path
`markov+bayesian`, reason `kalman_unstable`) while the Bayesian risk is still
computed from the remaining signals. A keyword-only `llm_available=False` tags
the result `degraded` with reason `llm_unavailable` instead of silently losing
the LLM fallback; both reasons join with `+` when they co-occur. No prediction
path degrades silently. Contract tests: `tests/test_predictor_path.py`.

**Motivated by:** Self-Healing Router (arXiv 2603.01548) — on failure, reweight
to infinity and recompute path; reserve the LLM for no-path cases. Amor fati:
accept the failure, reroute, don't re-think the world.

**Problem:** When the Kalman filter's prediction confidence is low (high
process noise, insufficient history), the agent falls through to the LLM
analyzer. But there is no formal rerouting: if the LLM is unavailable, the
prediction degrades silently. The prediction loop should reroute across
analysis paths (Kalman → Markov → Bayesian → LLM) deterministically.

**Scope:**
- `PredictionPath` enum: `kalman` (trend-only), `markov` (state-transition),
  `bayesian` (risk scoring), `llm` (enhanced analysis)
- Default path: kalman → markov → bayesian → llm (each enriches the previous)
- If the LLM is unavailable, the prediction is tagged `path: kalman+markov+bayesian`
  with `confidence: degraded` (no silent degradation)
- If Kalman process noise exceeds a threshold, reroute to Markov-only and log
  `[op] kalman unstable, rerouting to markov`
- Binary observability: every prediction path decision is logged or escalated,
  never silent

**Acceptance gate:** When the LLM backend is unavailable, predictions continue
via Kalman + Markov + Bayesian with a `degraded` confidence tag and a logged
reroute. No prediction path degrades silently.

---

## Release roll R1 (v4.2.0)

The first autonomy roll releases the backtest-honesty, prediction-path,
structured-logging, and review-guard layers as one shipped increment (v4.2.0;
image tag `v4.2.0-nix`, `OPERATOR_VERSION` read from env at deployment). Each
item below is pinned to its task id with one acceptance contract.

- **R1-T1 — Balanced backtest + incident replay:** operating threshold is a
  parameter for all confusion-matrix decisions; class-balanced
  precision/recall/F1 and class-weighted Brier keep a starved positive class
  from reading as perfect detection; `evaluate_offline()` replays recorded
  past incidents as genuine positives even when the live window saw zero
  failures. *Contract:* a degenerate all-negative backtest can no longer
  report perfect detection.
- **R1-T2 — Prediction path reroute:** `PredictionResult` carries
  `path`/`degraded`/`reroute_reason`; Kalman is dropped
  (path `markov+bayesian`, `kalman_unstable`) below `KALMAN_MIN_CONFIDENCE`,
  and `llm_available=False` tags results `degraded` (`llm_unavailable`).
  *Contract:* no prediction path degrades silently — every reroute is tagged
  and logged.
- **R1-T3 — Three-surface structured logging:** `log_surfaces.py` emits
  op/cog/ctx surfaces honoring `LOG_FORMAT`/`LOG_SURFACES`, a bounded per-pod
  ring buffer, and `GET /trace/<pod>` decision traces. *Contract:* a post-hoc
  audit can reconstruct what happened, why, and on what state — from structured
  logs alone.
- **R1-T4 — Review round-trip + startup guard:** review deferrals are pushed
  to the operator channel with an approval hint and resolved on approval; a
  destructive-tier startup warning fires when destructive remediation is armed
  with the review gate and dry-run off. *Contract:* an action at/above the
  configured review tier is logged but not executed until approved, and a
  mis-armed boot is loud.
- **R1-T5 — This release roll:** version bump to 4.2.0 and roadmap
  bookkeeping only — no code. *Contract:* the deployed image tag resolves to
  `v4.2.0-nix`.

---

## Release roll R2 (v4.3.0)

The second roll ships the Phase-4/5 fleet/policy and self-maintenance layers as
one released increment (v4.3.0). Phase 4 delivers the blast-radius-aware fleet
policy plus the fleet posture endpoint/MCP tool; Phase 5 delivers the
self-maintaining operator (canary rollback guard + rollback action). Each item
below is pinned to its task id with one acceptance contract.

- **R2-T1 — Blast-radius-aware fleet policy:** a fleet-impact gate runs before
  any remediation action, with an independent review gate over it. *Contract:*
  no unattended high-blast-radius action can be taken — every such action is
  review-gated.
- **R2-T2 — Fleet posture endpoint/MCP tool:** Phase-4 fleet view exposed as an
  HTTP endpoint and an MCP tool. *Contract:* the view reports namespace
  concentration, hotspots and top risk.
- **R2-T3 — FixImage GitOps CI gate:** the FixImage path commits/pushes only
  after a configured git gate passes. *Contract:* a failed gate leaves the repo
  unchanged (no commit, no push).
- **R2-T4 — Self-maintaining operator canary rollback guard + rollback action:**
  a canary rollback guard plus an operator rollback action, review-gated and
  pinned to the last-good image. *Contract:* rollback is reviewer-approved and
  may only target the last-good image.
- **R2-T5 — This release roll:** version bump to 4.3.0 and roadmap
  bookkeeping only — no code. *Contract:* the deployed image tag resolves to
  `v4.3.0-nix`.

---

## Release roll R3 (v4.3.1)

- **R3-T1 — Persistent action history:** structured remediation decisions are
  written to `ACTION_HISTORY_FILE` on the PVC and restored at startup, bounded
  by `ACTION_HISTORY_MAX`. *Contract:* `/actions` and `/remediation-log` show
  audit entries after an operator restart, without unbounded file growth.
- **R3-T2 — `/actions` HTTP/MCP surface:** filtered action-history endpoint
  (`limit`, `action`, `outcome`, `namespace`, `target`, `since`) plus MCP
  `get_actions`. *Contract:* filters return only matching persisted entries.
- **R3-T3 — Release roll:** version bump to 4.3.1 and image tag `v4.3.1-nix`.

---

## Hardening roll R3-P1…P4 (v4.4.0)

The v4.4.0 roll ships the four-track R3 hardening programme as one released
increment: P1 correctness/safety, P2 validation statistics, P3 environmental
resilience, P4 release consistency. Each item is pinned to its task id with
one acceptance contract.

### P1 — correctness and safety

- **R3-P1T1 — Deployment-aware pod state:** pod records carry the owning
  `deployment`, replica counts and `failing_pods_in_deployment`, so
  degradation is judged per deployment rather than per orphan pod.
  *Contract:* a single failing replica in a multi-replica deployment reads as
  partial degradation, not a fleet-down signal.
- **R3-P1T2 — Deployment-aware alert dedupe + Alertmanager labels:** notifier
  deduplicates per deployment instead of per pod and emits routing labels.
  *Contract:* one alert per deployment per window; repeated pods do not
  multiply notifications, and labels route to the right namespace/severity.
- **R3-P1T3 — Bounded pod_restart and durable remediation verification:**
  pod restarts are budget-capped per window and alerts are held back until
  remediation outcome verification is durable. *Contract:* no alert fires
  before the verification record is persisted; restarts cannot loop past the
  budget.
- **R3-P1T4 — Action-history query semantics + remediation metric accounting:**
  `/actions` filters (`action`, `outcome`, `namespace`, `target`, `since`,
  `limit`) apply to persisted entries and remediation metrics count each
  entry exactly once. *Contract:* filters return only matching persisted
  entries and metric totals equal the filtered history counts.
- **R3-P1T5 — FixImage target allowlist with review-gated execution:**
  `FIX_IMAGE_TARGETS` alone is not permission; a second, independent
  `FIX_IMAGE_TARGET_ALLOWLIST` (default empty, deny by default) gates
  execution, and the action stays destructive-tier review-gated. *Contract:*
  a mapped-but-not-allowlisted deployment is refused without running, and the
  allowlist never auto-approves a review-gated action.

### P2 — validation statistics

- **R3-P2T1 — Stratified positive reservoir for backtest validation:**
  the backtest reservoir keeps the positive-class rate stable across draws so
  rare failure events are not diluted. *Contract:* precision/recall estimates
  stay stable as the reservoir cycles instead of collapsing on the negative
  majority.

### P3 — environmental resilience

- **R3-P3T1 — Live knowledge-graph blast radius with topology fallback:**
  blast-radius queries hit the live KG first and fall back to cached topology
  on failure. *Contract:* with the KG unavailable the gate still returns a
  blast-radius verdict (from topology) instead of erroring open or closed.
- **R3-P3T2 — Offline shadow/chaos validation harness for self-rollback:**
  `shadow_validation.py` replays rollback scenarios offline (shadow + chaos
  injections) without touching a live cluster. *Contract:* self-rollback
  behaviour is validated deterministically offline; the harness never issues
  live cluster calls.

### P4 — release consistency

- **R3-P4T1 — Remediation audit/history store extraction:** persistence and
  querying of the remediation audit trail moved from `remediator.py` into
  `audit.py`. *Contract:* remediator delegates to the store with no behaviour
  change; `/actions` and `/remediation-log` keep serving the same records.
- **R3-P4T2 — Ephemeral server ports in tests:** HTTP-serving tests bind
  ephemeral ports (port 0) via shared helpers instead of fixed ports.
  *Contract:* parallel pytest workers never contend on a fixed port.
- **R3-P4T3 — This release roll:** version bump to 4.4.0 across
  `pyproject.toml`, `config.py` `OPERATOR_VERSION`, `mcp_server.py`
  `SERVER_VERSION` and the Dockerfile `ENV` — docs/bookkeeping only, no
  behaviour code. *Contract:* all four version surfaces report 4.4.0 and the
  deployed image tag resolves to `v4.4.0-nix`.


---

## Stoic Unix Principles Embodied (already in v4.0)

The predictive-agent already embodies several Stoic Unix principles:

- **Dichotomy of control:** `REMEDIATION_ENABLED` gates all actions; `dry_run`
  honors the boundary between "analyze" and "act."
- **Amor fati:** State persistence to PVC — the agent accepts that it may crash
  and arranges its affairs so that an interruption is merely an inconvenience.
  Restart survival is idempotent.
- **Apatheia:** Prometheus metrics are the structured output; stdout is quiet by
  default. `RECONCILE_INTERVAL` paces the output.
- **Honest failure:** Risk thresholds are explicit (`PREDICTION_RISK_THRESHOLD`).
  The agent does not silently act; it computes a risk score and acts only above
  the threshold.
- **Virtue is sufficient:** The agent does one job — predict and remediate — and
  does not daemonize when a one-shot reconcile would do.
- **Memento mori:** State files are written atomically; stale state from a
  crashed run is reloaded, not leaked.

The corpus-grounded items above extend these principles with patterns validated
across 4,392 papers.

---

*Prioritization: P1 Docker-native monitoring, D1/D2 (Docker remediation +
cleanup), P2 (binary observability), P3 (idempotency) and P4 (degraded-mode)
are all delivered. Phase 4 (fleet/policy: blast-radius-aware fleet policy,
fleet posture endpoint/MCP tool, FixImage GitOps gate) and Phase 5
(self-maintenance: canary rollback guard + operator rollback action) are now
implemented as well; Phase 5 remains review-gated — destructive self-rollback
requires human approval and targets the last-good image only. Beyond the
corpus list: canary the agent against a real cluster in dry-run mode to feed
the shadow harness and calibration monitor real data.*

## Hardening roll R4 (v4.4.1)

The v4.4.1 roll adds durable restart-budget state and blast-radius provenance:

- **R4-T1 — Persist per-deployment pod_restart budgets/holds.** The consumed
  `POD_RESTART_MAX_PER_DEPLOYMENT` state is written to
  `remediation-budget.json` and restored at startup, so a crash-loop
  deployment is not restarted again after an operator restart.
- **R4-T2 — Blast-radius provenance + KG availability.** `/metrics` exposes
  `predictive_agent_kg_available` and
  `predictive_agent_blast_radius_sources{source=...}`; `/posture` includes
  `blast_radius_sources`, so a dead KG is distinguishable from a topology
  fallback or a genuine zero.
- **R4-T3 — Kyverno-compatible PVC opt-out.** The operator state PVC uses
  `k8up.io/exclude: "true"` instead of `k8up.io/backup: "false"`, satisfying
  the backup annotation policy while avoiding Multi-Attach.
- **R4-T4 — Operator pod instance label.** The deployment pod template carries
  `app.kubernetes.io/instance: openedusuite-predictive-agent`.

The logging-sidecar policy remains an audit warning because the operator logs
directly to stdout; that is a policy exception, not a rollout blocker.

## Hardening roll R5 (v4.4.3)

The v4.4.3 roll closes the R4 follow-ups:

- **R5-T1 — External state backup.** The operator uploads its bounded state
  files (`state-model.json`, `action-history.json`, `predictions.json`,
  `seasonal-state.json`, `decision_model.json`, `q_table.json`,
  `remediation-budget.json`) to the k8up SeaweedFS S3 backend via stdlib
  AWS Signature V4. The PVC remains RWO and k8up-excluded.
- **R5-T2 — Logging sidecar.** The operator pod carries a real Promtail
  sidecar that tails the Kubernetes log file for the `operator` container
  and pushes it to the Loki forwarder. This satisfies the Kyverno
  `zki-require-sidecar-logging` audit policy.
- **R5-T3 — Configurable KG endpoint.** `GRAPHITI_MCP_URL` / `GRAPHITI_AUTH`
  remain env-driven; a live Graphiti endpoint is still absent from this
  cluster, so `predictive_agent_kg_available` remains 0 until one is wired.

## Hardening roll R6 (v4.4.7) — cluster-internal KG integration

The v4.4.7 roll connects predictive-agent to the cluster-internal knowledge
graph from `openEduSuite-meta` / `openEduSuite-hrz`, without the private
`opendesk-knowledge` graph:

- **R6-T1 — Deploy Graphiti MCP + FalkorDB.** The combined
  `zepai/knowledge-graph-mcp` image runs FalkorDB and the Graphiti MCP server
  in `openedusuite`. The service is addressed at
  `http://openedusuite-graphiti-mcp.openedusuite.svc.cluster.local:8100/mcp`.
- **R6-T2 — Host-header compatibility.** FastMCP DNS-rebinding protection
  requires the loopback host header, so the client sends
  `Host: localhost:8000` (configurable via `GRAPHITI_HOST_HEADER`).
- **R6-T3 — Fact-edge blast radius.** `search_nodes` returns nodes without
  incident edges; the client now queries `search_memory_facts` for
  `pod -[belongs_to]-> deployment` and `pod -[runs_on]-> node`, subtracting
  the pod itself. This feeds `SOURCE_KG` instead of relying on topology only.
- **R6-T4 — Cluster graph seed.** A CronJob rebuilds the pod/deployment/node
  graph from live Kubernetes pods and writes it to FalkorDB. It uses the
  cluster-internal graph materials, not the private graph.
- **R6-T5 — Aggregate KG blast-radius queries.** Deployment and node sibling
  radii are cached per workload/node, so a reconcile cycle queries each
  deployment/node once instead of once per pod. Fulltext search results are
  filtered to the exact deployment/node edge text before counting.
- **R6-T6 — Topology snapshot.** Two broad `search_memory_facts` calls fetch all
  deployment/node facts and build the workload/node radius map once per cache
  window, instead of one call per workload or node.
- **R6-T7 — Additive service dependencies.** The seed CronJob adds
  `dependent_pod -[DEPENDS_ON]-> source_deployment` edges from the
  cluster-internal component graph. Blast radius counts dependent pods and is
  treated as KG-authoritative only when it exceeds the observed topology
  estimate.
