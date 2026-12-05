"""Backtesting harness for prediction accuracy evaluation.

Records predictions and evaluates them against actual outcomes (pod restarts,
OOM kills, state transitions). Computes Brier score, calibration, and TTF
accuracy.

Usage:
    from predictive_agent.backtester import Backtester

    bt = Backtester()
    bt.record_prediction(pod_key, risk_score, ttf_minutes, markov_state)
    bt.record_outcome(pod_key, actual_failure, actual_ttf_minutes)
    report = bt.evaluate()
"""

import json
import logging
import os
import time
from bisect import bisect_left
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Optional

from predictive_agent import config

logger = logging.getLogger(__name__)

# Backtest history lives alongside the other persisted state. Prefer the
# shared HISTORY_FILE knob (same one STATE_MODEL_FILE / PREDICTIONS_FILE use)
# so a deployment can point all persistence at one writable dir; keep the
# dedicated BACKTEST_HISTORY_FILE override for backwards compatibility.
DEFAULT_HISTORY_FILE = os.environ.get(
    "BACKTEST_HISTORY_FILE",
    os.path.join(
        os.path.dirname(config.HISTORY_FILE),
        "backtest-history.jsonl",
    ),
)

# Maximum number of prediction/outcome records to keep in memory.
# Prevents unbounded memory growth over long uptimes.
MAX_HISTORY_RECORDS = int(os.environ.get("BACKTEST_MAX_HISTORY", "10000"))

# Cap on the JSONL history file size (env BACKTEST_HISTORY_MAX_MB, default
# 256 MiB). When appending would exceed the cap, the file is rotated to
# <history>.1 (old backup replaced), so disk usage AND the all-in-memory
# startup load stay bounded — the operator was OOM-killed in a restart loop
# once backtest-history.jsonl reached 1.8 GB (whole file loaded at start).
MAX_HISTORY_FILE_BYTES = int(os.environ.get("BACKTEST_HISTORY_MAX_MB", "256")) * 1024 * 1024

# Stratified positive reservoir (env BACKTEST_POSITIVE_RESERVOIR, default
# 1000): a bounded set of actual_failure=True outcomes (and the predictions
# that match them) that is protected from the newest-N trim. The newest-N cap
# alone is blind to class: a burst of real failures followed by >MAX_HISTORY
# healthy records erases every positive sample and /backtest reports
# positive_samples=0 / validated_on_failures=False even though the model DID
# see failures. The reservoir keeps the positive stratum alive without
# unbounded growth — total in-memory records stay within MAX_HISTORY_RECORDS.
MAX_POSITIVE_RESERVOIR = int(os.environ.get("BACKTEST_POSITIVE_RESERVOIR", "1000"))

# Matching window (seconds) used when pairing predictions with protected
# failure outcomes for the reservoir. Mirrors evaluate()'s default time_window
# so a protected prediction/outcome pair the evaluator would match is the pair
# the reservoir keeps.
POSITIVE_MATCH_WINDOW = 3600.0


@dataclass
class PredictionRecord:
    """A single prediction snapshot at a point in time."""
    pod_key: str
    timestamp: float
    risk_score: float
    ttf_minutes: Optional[int]
    confidence: float
    markov_state: str
    memory_pct: float
    cpu_pct: float
    memory_trend: float
    cpu_trend: float


@dataclass
class OutcomeRecord:
    """Actual outcome for a pod at a point in time."""
    pod_key: str
    timestamp: float
    actual_failure: bool  # Did pod fail (OOM, CrashLoop, restart)?
    actual_ttf_minutes: Optional[float]  # Actual time to failure (if any)
    restart_count: int
    state: str


@dataclass
class BacktestReport:
    """Evaluation report comparing predictions to outcomes."""
    total_predictions: int = 0
    total_outcomes: int = 0
    matched_pairs: int = 0
    brier_score: float = 0.0
    false_positives: int = 0
    false_negatives: int = 0
    true_positives: int = 0
    true_negatives: int = 0
    ttf_errors: list = field(default_factory=list)
    calibration: dict = field(default_factory=dict)
    # Operating decision threshold used for confusion-matrix classification.
    # Kept on the report so consumers know which threshold the TP/FP/FN/PN
    # counts (and precision/recall/F1) were computed at — a threshold change
    # must not silently reinterpret an old report.
    operating_threshold: float = 0.5
    # Class-balanced precision/recall/F1 at the operating threshold. These are
    # only meaningful once real failures have been observed (positive_samples
    # > 0); when the positive class is starved they are pinned to 0.0 and
    # validated_on_failures=False tells the consumer they are undefined.
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    # Class-weighted Brier: mean squared error with 1/n_pos for positives and
    # 1/n_neg for negatives so a starvation of one class cannot inflate (or
    # deflate) the score. Falls back to the raw brier_score when either class
    # is empty (n_pos == 0 or n_neg == 0).
    balanced_brier: float = 0.0
    # B4 honesty fields: the confusion matrix is only meaningful once real
    # failures have actually been observed. In a healthy cluster the positive
    # class is starved (0 TP / 0 FN in 10k pairs), which reads as "perfect
    # detection" but actually just means recall is undefined. Expose the
    # positive-class footprint so operators can tell a validated model from
    # one that has never seen a failure.
    positive_samples: int = 0
    positive_rate: float = 0.0
    validated_on_failures: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


# Minimum number of matched actual-failure samples before the report claims
# failure-validated recall/precision (a handful of positives is noise).
MIN_POSITIVE_SAMPLES_FOR_VALIDATION = int(
    os.environ.get("BACKTEST_MIN_POSITIVE_SAMPLES", "10")
)


class Backtester:
    """Backtesting harness for prediction accuracy.

    Records prediction snapshots and actual outcomes, then evaluates
    prediction quality using Brier score, confusion matrix, and TTF error.
    """

    def __init__(self, history_file: str = DEFAULT_HISTORY_FILE):
        self.history_file = history_file
        self._predictions: list[PredictionRecord] = []
        self._outcomes: list[OutcomeRecord] = []
        # Stratified positive reservoir: bounded lists of actual_failure=True
        # outcomes and the predictions that pair with them. These are protected
        # from the newest-N trim so a healthy stretch does not erase all
        # positive evidence (see MAX_POSITIVE_RESERVOIR).
        self._positive_outcomes: list[OutcomeRecord] = []
        self._positive_predictions: list[PredictionRecord] = []
        # pod_key -> timestamp of the most recently protected failure, so a
        # prediction recorded AFTER its failure outcome can still be matched
        # into the reservoir in O(1) instead of scanning per prediction.
        self._latest_failure_by_pod: dict[str, float] = {}
        self._load_history()

    def record_prediction(
        self,
        pod_key: str,
        risk_score: float,
        ttf_minutes: Optional[int],
        confidence: float,
        markov_state: str,
        memory_pct: float = 0.0,
        cpu_pct: float = 0.0,
        memory_trend: float = 0.0,
        cpu_trend: float = 0.0,
    ) -> None:
        """Record a prediction snapshot for a pod."""
        record = PredictionRecord(
            pod_key=pod_key,
            timestamp=time.time(),
            risk_score=risk_score,
            ttf_minutes=ttf_minutes,
            confidence=confidence,
            markov_state=markov_state,
            memory_pct=memory_pct,
            cpu_pct=cpu_pct,
            memory_trend=memory_trend,
            cpu_trend=cpu_trend,
        )
        self._predictions.append(record)
        # A prediction recorded right after its failure outcome must still be
        # able to join the positive reservoir (O(1) lookup).
        failure_at = self._latest_failure_by_pod.get(pod_key)
        if failure_at is not None and abs(record.timestamp - failure_at) <= POSITIVE_MATCH_WINDOW:
            self._reserve_prediction(record)
        # Enforce the in-memory caps while protecting the positive reservoir.
        self._prune_predictions()
        self._append_to_file("prediction", record)

    def record_outcome(
        self,
        pod_key: str,
        actual_failure: bool,
        restart_count: int = 0,
        state: str = "HEALTHY",
        actual_ttf_minutes: Optional[float] = None,
        timestamp: Optional[float] = None,
    ) -> None:
        """Record the actual outcome for a pod.

        Args:
            pod_key: Pod the outcome belongs to.
            actual_failure: Whether the pod actually failed.
            restart_count: Number of container restarts observed.
            state: Pod state at observation time.
            actual_ttf_minutes: Actual time to failure (if known).
            timestamp: Unix seconds for the outcome. Defaults to now; offline
                replay (``evaluate_offline``) passes the recorded incident
                time so the historical failure lands where it happened instead
                of at replay time.
        """
        record = OutcomeRecord(
            pod_key=pod_key,
            timestamp=time.time() if timestamp is None else float(timestamp),
            actual_failure=actual_failure,
            actual_ttf_minutes=actual_ttf_minutes,
            restart_count=restart_count,
            state=state,
        )
        self._outcomes.append(record)
        if record.actual_failure:
            # Protect the genuine positive: remember it in the bounded reservoir
            # (and the prediction that would pair with it) so a later healthy
            # flood cannot erase this failure from the backtest evidence.
            self._latest_failure_by_pod[pod_key] = record.timestamp
            self._reserve_outcome(record)
            self._reserve_matching_predictions(record)
        # Enforce the in-memory caps while protecting the positive reservoir.
        self._prune_outcomes()
        self._append_to_file("outcome", record)

    @staticmethod
    def _parse_failed_at(value) -> float:
        """Convert an incident ``failed_at`` value to unix seconds.

        Accepts either a unix float (or numeric string) or an ISO-8601 string
        (optionally with a timezone offset), so offline incident feeds can be
        JSON-serialised without losing meaning.

        Raises:
            ValueError: when the value cannot be interpreted as a timestamp.
        """
        if isinstance(value, bool):  # bools are ints; do not accept them
            raise ValueError(f"invalid failed_at timestamp: {value!r}")
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            stripped = value.strip()
            try:
                return float(stripped)
            except ValueError:
                pass
            try:
                return datetime.fromisoformat(stripped).timestamp()
            except ValueError as e:
                raise ValueError(f"invalid failed_at ISO-8601 timestamp: {value!r}") from e
        raise ValueError(f"invalid failed_at timestamp: {value!r}")

    def evaluate(self, time_window: float = 3600, threshold: float = 0.5) -> BacktestReport:
        """Evaluate prediction accuracy.

        Matches each prediction to the nearest outcome within time_window
        seconds and computes metrics.

        Args:
            time_window: Maximum seconds between prediction and outcome to match.
            threshold: Operating decision threshold used for ALL confusion-matrix
                decisions (predicted positive iff ``risk_score >= threshold``).
                Default 0.5 keeps existing callers unchanged; the chosen value is
                stored on the report as ``operating_threshold``.

        Returns:
            BacktestReport with Brier score, confusion matrix, TTF errors,
            precision/recall/F1, and (class-balanced) Brier.
        """
        report = BacktestReport(
            total_predictions=len(self._predictions),
            total_outcomes=len(self._outcomes),
            operating_threshold=threshold,
        )

        if not self._predictions or not self._outcomes:
            return report

        # Match predictions to outcomes by pod_key and time proximity.
        # Index outcomes by pod_key (each list sorted by timestamp) so the
        # lookup is a binary search instead of a full scan: the naive version
        # was O(predictions x outcomes) and blocked /backtest for ~10s of CPU
        # at the 10k/10k caps.
        outcomes_by_pod: dict = {}
        for outcome in self._outcomes:
            outcomes_by_pod.setdefault(outcome.pod_key, []).append(outcome)
        # Precompute the sorted timestamp list once per pod (a per-prediction
        # rebuild would reintroduce O(predictions x outcomes_per_pod)).
        index_by_pod: dict = {}
        for pod_key, pod_outcomes in outcomes_by_pod.items():
            pod_outcomes.sort(key=lambda o: o.timestamp)
            index_by_pod[pod_key] = [o.timestamp for o in pod_outcomes]

        matched = []
        for pred in self._predictions:
            candidates = outcomes_by_pod.get(pred.pod_key)
            if not candidates:
                continue
            idx = bisect_left(index_by_pod[pred.pod_key], pred.timestamp)
            best_outcome = None
            best_dt = float("inf")
            for j in (idx - 1, idx):
                if 0 <= j < len(candidates):
                    dt = abs(candidates[j].timestamp - pred.timestamp)
                    if dt < best_dt:
                        best_dt, best_outcome = dt, candidates[j]
            if best_outcome is not None and best_dt <= time_window:
                matched.append((pred, best_outcome))

        report.matched_pairs = len(matched)
        if not matched:
            return report

        # Brier score: mean((predicted_prob - actual)^2). The balanced variant
        # weights each class by the inverse of its size (1/n_pos for positives,
        # 1/n_neg for negatives) so a healthy cluster with a starved positive
        # class cannot masquerade as near-perfect calibration.
        brier_sum = 0.0
        pos_err_sum = 0.0  # squared errors over actual-positive pairs
        neg_err_sum = 0.0  # squared errors over actual-negative pairs
        for pred, outcome in matched:
            actual = 1.0 if outcome.actual_failure else 0.0
            err_sq = (pred.risk_score - actual) ** 2
            brier_sum += err_sq
            if outcome.actual_failure:
                pos_err_sum += err_sq
            else:
                neg_err_sum += err_sq

            # Confusion matrix (at the operating threshold)
            predicted_positive = pred.risk_score >= threshold
            actual_positive = outcome.actual_failure

            if predicted_positive and actual_positive:
                report.true_positives += 1
            elif predicted_positive and not actual_positive:
                report.false_positives += 1
            elif not predicted_positive and actual_positive:
                report.false_negatives += 1
            else:
                report.true_negatives += 1

            # TTF error
            if pred.ttf_minutes is not None and outcome.actual_ttf_minutes is not None:
                ttf_error = abs(pred.ttf_minutes - outcome.actual_ttf_minutes)
                report.ttf_errors.append({
                    "pod_key": pred.pod_key,
                    "predicted_ttf": pred.ttf_minutes,
                    "actual_ttf": outcome.actual_ttf_minutes,
                    "error_minutes": ttf_error,
                })

        report.brier_score = brier_sum / len(matched)

        # Positive-class footprint (B4): how many matched pairs actually failed
        # and how recall/precision should be read.
        report.positive_samples = report.true_positives + report.false_negatives
        report.positive_rate = report.positive_samples / len(matched)
        report.validated_on_failures = (
            report.positive_samples >= MIN_POSITIVE_SAMPLES_FOR_VALIDATION
        )

        # Class-balanced precision/recall/F1 at the operating threshold. With a
        # starved positive class (no real failures observed) these are undefined
        # and pinned to 0.0; validated_on_failures=False already flags that.
        if report.positive_samples > 0:
            tp = report.true_positives
            fn = report.false_negatives
            fp = report.false_positives
            report.recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            report.precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            if report.precision + report.recall > 0:
                report.f1 = 2 * report.precision * report.recall / (report.precision + report.recall)
        # else: precision/recall/f1 stay 0.0 (default).

        # Balanced Brier: average of the per-class MSEs so positives and
        # negatives contribute equally. Fall back to the raw Brier when either
        # class is absent (there is no counterfactual to balance against).
        n_pos = report.positive_samples
        n_neg = report.matched_pairs - n_pos
        if n_pos > 0 and n_neg > 0:
            report.balanced_brier = (pos_err_sum / n_pos) + (neg_err_sum / n_neg)
        else:
            report.balanced_brier = report.brier_score

        # Calibration: group predictions into bins and check reliability
        bins = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        calibration = {}
        for i in range(len(bins) - 1):
            lo, hi = bins[i], bins[i + 1]
            in_bin = [
                (p, o) for p, o in matched
                if lo <= p.risk_score < hi
            ]
            if in_bin:
                avg_pred = sum(p.risk_score for p, _ in in_bin) / len(in_bin)
                actual_rate = sum(1 for _, o in in_bin if o.actual_failure) / len(in_bin)
                calibration[f"{lo:.1f}-{hi:.1f}"] = {
                    "count": len(in_bin),
                    "avg_predicted": round(avg_pred, 4),
                    "actual_rate": round(actual_rate, 4),
                }
        report.calibration = calibration

        return report

    def evaluate_offline(
        self,
        incidents: list,
        time_window: float = 3600,
        threshold: float = 0.5,
    ) -> BacktestReport:
        """Validate the model against recorded historical incidents.

        Replays past incidents as synthetic actual-failure outcomes so the
        agent can be validated even when the live window produced zero
        failures (the deceptive "perfect" healthy-cluster report). Each
        incident is first recorded as an outcome (``actual_failure=True``,
        ``actual_ttf_minutes=None`` when unknown) at its ``failed_at`` time,
        then evaluation proceeds exactly like :meth:`evaluate` — a prediction
        whose nearest recorded outcome is an incident within ``time_window``
        counts as a genuine positive (TP iff ``risk_score >= threshold``,
        else FN).

        Contract for ``incidents`` — a JSON-serialisable list of dicts:
            ``pod_key``: str — pod the incident happened to.
            ``failed_at``: unix float seconds OR ISO-8601 string — when the
                pod failed; used as the outcome timestamp so historical
                incidents land where they happened, not at replay time.
            ``state``: str, default "FAILED" — pod state at failure.
            ``restart_count``: int, default 0 — restarts observed at failure.

        Determinism is preserved: :meth:`evaluate`'s bisect-nearest matching
        still decides which outcome a prediction pairs with, and each incident
        is recorded atomically before evaluation runs.

        Args:
            incidents: The incident feed described above.
            time_window: Forwarded to :meth:`evaluate` (matching window).
            threshold: Forwarded to :meth:`evaluate` (operating threshold).

        Returns:
            A BacktestReport identical in shape to :meth:`evaluate`'s, with
            TP/FN now able to come from the replayed incidents.
        """
        for incident in incidents:
            pod_key = incident["pod_key"]
            failed_at = self._parse_failed_at(incident["failed_at"])
            self.record_outcome(
                pod_key=pod_key,
                actual_failure=True,
                restart_count=incident.get("restart_count", 0),
                state=incident.get("state", "FAILED"),
                actual_ttf_minutes=None,  # unknown for offline replay
                timestamp=failed_at,
            )
        return self.evaluate(time_window=time_window, threshold=threshold)

    def get_prediction_count(self) -> int:
        """Return number of recorded predictions."""
        return len(self._predictions)

    def get_outcome_count(self) -> int:
        """Return number of recorded outcomes."""
        return len(self._outcomes)

    def clear_history(self) -> None:
        """Clear in-memory history (does not delete file)."""
        self._predictions.clear()
        self._outcomes.clear()
        self._positive_outcomes.clear()
        self._positive_predictions.clear()
        self._latest_failure_by_pod.clear()

    def _reserve_outcome(self, record: OutcomeRecord) -> None:
        """Add an actual-failure outcome to the bounded positive reservoir,
        dropping the oldest failure beyond ``MAX_POSITIVE_RESERVOIR``."""
        self._positive_outcomes.append(record)
        if len(self._positive_outcomes) > MAX_POSITIVE_RESERVOIR:
            del self._positive_outcomes[: len(self._positive_outcomes) - MAX_POSITIVE_RESERVOIR]

    def _reserve_prediction(self, record: PredictionRecord) -> None:
        """Add a prediction to the bounded positive-prediction reservoir."""
        self._positive_predictions.append(record)
        if len(self._positive_predictions) > MAX_POSITIVE_RESERVOIR:
            del self._positive_predictions[: len(self._positive_predictions) - MAX_POSITIVE_RESERVOIR]

    def _reserve_matching_predictions(self, outcome: OutcomeRecord) -> None:
        """Protect the prediction that pairs with a recorded failure outcome so
        the evaluator can still form a positive sample after a healthy flood.

        Matches by ``pod_key`` within ``POSITIVE_MATCH_WINDOW`` seconds (the
        same window :meth:`evaluate` uses) and keeps the single nearest
        prediction — enough for one genuine positive per protected failure
        without bloating the reservoir. Predictions recorded *after* the
        failure are covered by :meth:`record_prediction`'s
        ``_latest_failure_by_pod`` lookup.
        """
        best: Optional[PredictionRecord] = None
        best_dt = POSITIVE_MATCH_WINDOW + 1.0
        for pred in self._predictions:
            if pred.pod_key != outcome.pod_key:
                continue
            dt = abs(pred.timestamp - outcome.timestamp)
            if dt <= POSITIVE_MATCH_WINDOW and dt < best_dt:
                best, best_dt = pred, dt
        if best is not None:
            self._reserve_prediction(best)

    @staticmethod
    def _dedupe_newest(items, cap: int) -> list:
        """Return the newest ``cap`` items, dropping duplicate object
        references (a single prediction can pair with several failures)."""
        seen = set()
        kept = []
        for item in reversed(items):
            if id(item) in seen:
                continue
            seen.add(id(item))
            kept.append(item)
        kept.reverse()
        return kept[-cap:] if cap > 0 else []

    def _prune_predictions(self) -> None:
        """Enforce ``MAX_HISTORY_RECORDS`` while protecting the stratified
        positive reservoir: keep the newest predictions but re-insert the
        reserved failure-pairing predictions (deduped) so a healthy stretch
        cannot erase every positive sample. Total stays <= MAX_HISTORY_RECORDS.
        """
        protected = self._dedupe_newest(self._positive_predictions, MAX_POSITIVE_RESERVOIR)
        protected_ids = {id(p) for p in protected}
        newest = self._predictions[-MAX_HISTORY_RECORDS:]
        regular = [p for p in newest if id(p) not in protected_ids]
        if len(protected) >= MAX_HISTORY_RECORDS:
            protected = protected[-MAX_HISTORY_RECORDS:]
            regular = []
        else:
            regular = regular[-(MAX_HISTORY_RECORDS - len(protected)):]
        self._predictions = protected + regular

    def _prune_outcomes(self) -> None:
        """Enforce ``MAX_HISTORY_RECORDS`` while protecting the stratified
        positive reservoir: keep the newest outcomes but re-insert the reserved
        actual-failure outcomes (deduped) so a healthy stretch cannot erase
        every positive sample. Total stays <= MAX_HISTORY_RECORDS.
        """
        protected = self._dedupe_newest(self._positive_outcomes, MAX_POSITIVE_RESERVOIR)
        protected_ids = {id(o) for o in protected}
        newest = self._outcomes[-MAX_HISTORY_RECORDS:]
        regular = [o for o in newest if id(o) not in protected_ids]
        if len(protected) >= MAX_HISTORY_RECORDS:
            protected = protected[-MAX_HISTORY_RECORDS:]
            regular = []
        else:
            regular = regular[-(MAX_HISTORY_RECORDS - len(protected)):]
        self._outcomes = protected + regular

    def _append_to_file(self, record_type: str, record) -> None:
        """Append a record to the JSONL history file, rotating to <history>.1
        once the file would exceed MAX_HISTORY_FILE_BYTES (single choke point:
        predictions and outcomes both write here)."""
        try:
            os.makedirs(os.path.dirname(self.history_file), exist_ok=True)
            data = asdict(record) if hasattr(record, "__dataclass_fields__") else record.__dict__
            data["_type"] = record_type
            line = json.dumps(data) + "\n"
            if os.path.exists(self.history_file) and \
                    os.path.getsize(self.history_file) + len(line.encode()) > MAX_HISTORY_FILE_BYTES:
                backup = self.history_file + ".1"
                if os.path.exists(backup):
                    os.remove(backup)  # keep only one bounded backup
                os.replace(self.history_file, backup)
            with open(self.history_file, "a") as f:
                f.write(line)
        except OSError as e:
            logger.debug("Could not write backtest history: %s", e)

    def _load_history(self) -> None:
        """Load existing history from JSONL file, keeping only the newest
        ``MAX_HISTORY_RECORDS`` per record type.

        The cap must be applied *during* the load, not only on the next
        ``record_*`` call: the JSONL file is allowed to grow to
        ``MAX_HISTORY_FILE_BYTES`` (256 MiB, ~267 bytes/record => ~960k
        records), and appending all of them to the in-memory lists before
        trimming re-created the exact OOM the file cap exists to prevent.
        A bounded deque is used so peak memory stays at the cap.
        """
        if not os.path.exists(self.history_file):
            return
        # Keep only the tail; the lists are consumed oldest-to-newest.
        predictions: deque = deque(maxlen=MAX_HISTORY_RECORDS)
        outcomes: deque = deque(maxlen=MAX_HISTORY_RECORDS)
        # Stratified positive reservoir reconstructed from the persisted file
        # so a restart does not lose the protected failure stratum either
        # (the JSONL file is append-only and holds all records until rotation).
        positive_outcomes: deque = deque(maxlen=MAX_POSITIVE_RESERVOIR)
        positive_predictions: deque = deque(maxlen=MAX_POSITIVE_RESERVOIR)
        try:
            with open(self.history_file) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    rtype = data.pop("_type", None)
                    if rtype == "prediction":
                        pred_record = PredictionRecord(
                            pod_key=data.get("pod_key", ""),
                            timestamp=data.get("timestamp", 0.0),
                            risk_score=data.get("risk_score", 0.0),
                            ttf_minutes=data.get("ttf_minutes"),
                            confidence=data.get("confidence", 0.0),
                            markov_state=data.get("markov_state", "HEALTHY"),
                            memory_pct=data.get("memory_pct", 0.0),
                            cpu_pct=data.get("cpu_pct", 0.0),
                            memory_trend=data.get("memory_trend", 0.0),
                            cpu_trend=data.get("cpu_trend", 0.0),
                        )
                        predictions.append(pred_record)
                        # Prediction recorded after its (persisted) failure can
                        # still join the reservoir, matching live behaviour.
                        if pred_record.pod_key in self._latest_failure_by_pod:
                            failure_at = self._latest_failure_by_pod[pred_record.pod_key]
                            if abs(pred_record.timestamp - failure_at) <= POSITIVE_MATCH_WINDOW:
                                positive_predictions.append(pred_record)
                    elif rtype == "outcome":
                        outcome_record = OutcomeRecord(
                            pod_key=data.get("pod_key", ""),
                            timestamp=data.get("timestamp", 0.0),
                            actual_failure=data.get("actual_failure", False),
                            actual_ttf_minutes=data.get("actual_ttf_minutes"),
                            restart_count=data.get("restart_count", 0),
                            state=data.get("state", "HEALTHY"),
                        )
                        outcomes.append(outcome_record)
                        if outcome_record.actual_failure:
                            positive_outcomes.append(outcome_record)
                            self._latest_failure_by_pod[outcome_record.pod_key] = outcome_record.timestamp
                            # Match against the last MAX_HISTORY_RECORDS
                            # predictions (bounded; the file is consumed
                            # chronologically so a prediction immediately
                            # preceding its failure is still in the deque).
                            best = None
                            best_dt = POSITIVE_MATCH_WINDOW + 1.0
                            for pred in predictions:
                                if pred.pod_key != outcome_record.pod_key:
                                    continue
                                dt = abs(pred.timestamp - outcome_record.timestamp)
                                if dt <= POSITIVE_MATCH_WINDOW and dt < best_dt:
                                    best, best_dt = pred, dt
                            if best is not None:
                                positive_predictions.append(best)
        except OSError as e:
            logger.debug("Could not load backtest history: %s", e)
            return
        self._positive_outcomes = list(positive_outcomes)
        self._positive_predictions = list(positive_predictions)
        self._predictions = list(predictions)
        self._outcomes = list(outcomes)
        # Re-insert the protected positives into the newest-N tail so the exact
        # same view the live path exposes is what a reload sees.
        self._prune_predictions()
        self._prune_outcomes()
