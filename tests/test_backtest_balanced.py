"""R1-T1: backtest honesty — balanced metrics and offline incident replay.

A healthy 10k-pair fleet yields 0 TP / 0 FN and a deceptively perfect raw
Brier: "recall 1.0, nothing missed" reads as perfect detection when it really
means the positive class never appeared. These tests pin the honest surface:

- ``evaluate(threshold=...)`` makes the operating threshold a parameter for all
  confusion-matrix decisions and stores it on the report.
- ``precision`` / ``recall`` / ``f1`` are computed at that threshold and are
  pinned to 0.0 when the positive class is starved.
- ``balanced_brier`` weights positives and negatives equally so one class
  cannot dominate the calibration read-out.
- ``evaluate_offline()`` replays recorded past incidents as genuine positives
  so the agent can be validated even when the live window saw zero failures.
"""

import time
from datetime import datetime, timezone

import pytest

from predictive_agent.backtester import (
    MIN_POSITIVE_SAMPLES_FOR_VALIDATION,
    Backtester,
)
from tests.test_backtest_positive_class import (
    _failure_spiked_history,
    _pred,
    _realistic_healthy_history,
)


class TestThresholdParameter:
    def test_operating_threshold_stored_on_report(self, tmp_path):
        bt = Backtester(history_file=str(tmp_path / "h.jsonl"))
        _realistic_healthy_history(bt)
        report = bt.evaluate(threshold=0.3)
        assert report.operating_threshold == 0.3

    def test_threshold_changes_confusion_matrix(self, tmp_path):
        """The threshold is used for ALL confusion decisions: lowering it turns
        more healthy predictions into false positives, raising it turns weak
        positives into false negatives."""
        bt = Backtester(history_file=str(tmp_path / "h.jsonl"))
        # One risky-but-healthy pod (0.7) and one failing pod at risk 0.6.
        bt.record_prediction(**_pred("ns/healthy", 0.7, 10, "STRESSED"))
        bt.record_outcome(pod_key="ns/healthy", actual_failure=False,
                          restart_count=0, state="HEALTHY")
        bt.record_prediction(**_pred("ns/failing", 0.6, 5, "DEGRADED"))
        bt.record_outcome(pod_key="ns/failing", actual_failure=True,
                          restart_count=3, state="FAILED", actual_ttf_minutes=2)

        low = bt.evaluate(threshold=0.5)
        assert low.true_positives == 1      # 0.6 >= 0.5
        assert low.false_positives == 1     # 0.7 >= 0.5 but healthy
        assert low.false_negatives == 0
        assert low.true_negatives == 0
        assert low.recall == 1.0
        assert low.precision == 0.5

        high = bt.evaluate(threshold=0.65)
        assert high.true_positives == 0      # 0.6 < 0.65 -> missed
        assert high.false_negatives == 1
        assert high.false_positives == 1     # 0.7 healthy still FP
        assert high.recall == 0.0
        assert high.precision == 0.0


class TestBalancedMetrics:
    def test_healthy_cluster_starved_metrics(self, tmp_path):
        """10k healthy pairs at default threshold: precision/recall/F1 pinned to
        0.0 (positive class never seen), balanced_brier falls back to raw."""
        bt = Backtester(history_file=str(tmp_path / "h.jsonl"))
        _realistic_healthy_history(bt)
        report = bt.evaluate()
        assert report.positive_samples == 0
        assert report.validated_on_failures is False
        assert report.precision == 0.0
        assert report.recall == 0.0
        assert report.f1 == 0.0
        assert report.balanced_brier == pytest.approx(report.brier_score)
        assert report.operating_threshold == 0.5

    def test_failure_spiked_metrics(self, tmp_path):
        """Failure-spiked history at threshold 0.5: the 15 spiked failures are
        all true positives (predicted at 0.8), precision/recall/F1 are honest
        (not pinned to 0), and balanced Brier differs from the raw Brier."""
        bt = Backtester(history_file=str(tmp_path / "h.jsonl"))
        _failure_spiked_history(bt)
        report = bt.evaluate()
        assert report.positive_samples == 15
        assert report.validated_on_failures is True
        assert report.true_positives == 15
        assert report.false_negatives == 0
        assert 0.0 < report.precision <= 1.0
        assert 0.0 < report.recall <= 1.0
        assert 0.0 < report.f1 < 1.0
        assert report.balanced_brier != pytest.approx(report.brier_score, abs=1e-9)

    def test_synthetic_confusion_at_threshold(self, tmp_path):
        """Golden confusion counts from hand-computed pairs at threshold 0.5."""
        bt = Backtester(history_file=str(tmp_path / "h.jsonl"))
        # TP: predicted 0.9, failed
        bt.record_prediction(**_pred("ns/tp", 0.9, 5, "CRITICAL"))
        bt.record_outcome(pod_key="ns/tp", actual_failure=True,
                          restart_count=4, state="FAILED", actual_ttf_minutes=1)
        # FP: predicted 0.8, healthy
        bt.record_prediction(**_pred("ns/fp", 0.8, 10, "STRESSED"))
        bt.record_outcome(pod_key="ns/fp", actual_failure=False,
                          restart_count=0, state="HEALTHY")
        # TN: predicted 0.2, healthy
        bt.record_prediction(**_pred("ns/tn", 0.2, 30, "HEALTHY"))
        bt.record_outcome(pod_key="ns/tn", actual_failure=False,
                          restart_count=0, state="HEALTHY")
        # FN: predicted 0.4, failed (below 0.5 threshold)
        bt.record_prediction(**_pred("ns/fn", 0.4, 3, "DEGRADED"))
        bt.record_outcome(pod_key="ns/fn", actual_failure=True,
                          restart_count=2, state="FAILED", actual_ttf_minutes=1)

        report = bt.evaluate(threshold=0.5)
        assert report.true_positives == 1
        assert report.false_positives == 1
        assert report.true_negatives == 1
        assert report.false_negatives == 1
        assert report.positive_samples == 2
        assert report.precision == 0.5   # 1 / (1 + 1)
        assert report.recall == 0.5      # 1 / (1 + 1)
        assert report.f1 == 0.5          # harmonic mean of 0.5 / 0.5


def _history_with_incidents(bt, n_pods=40, n_incidents=20):
    """Predictions for all pods; healthy outcomes only for non-failing pods.
    A far pod (index n_pods) has a high-risk prediction but no healthy outcome,
    so callers can attach a far-outside-window incident to it."""
    failed = list(range(n_incidents))
    for i in range(n_pods):
        risk = 0.85 if i in failed else 0.15
        markov = "DEGRADED" if i in failed else "HEALTHY"
        bt.record_prediction(**_pred(f"ns/off-{i}", risk, 5 if i in failed else 30, markov))
        if i not in failed:
            bt.record_outcome(pod_key=f"ns/off-{i}", actual_failure=False,
                              restart_count=0, state="HEALTHY")
    # High-risk prediction for the far pod (no healthy outcome recorded).
    bt.record_prediction(**_pred(f"ns/off-{n_pods}", 0.85, 5, "DEGRADED"))


class TestOfflineIncidentReplay:
    def test_replay_records_genuine_positives(self, tmp_path):
        """Live window resolved everything healthy; replayed incidents for a few
        pods turn their high-risk predictions into genuine TPs."""
        bt = Backtester(history_file=str(tmp_path / "h.jsonl"))
        _history_with_incidents(bt, n_incidents=20)
        now = time.time()
        incidents = [
            {"pod_key": f"ns/off-{i}", "failed_at": now, "state": "FAILED", "restart_count": 3}
            for i in range(20)
        ]
        report = bt.evaluate_offline(incidents)
        assert report.true_positives > 0
        assert report.positive_samples >= MIN_POSITIVE_SAMPLES_FOR_VALIDATION
        assert report.validated_on_failures is True
        # The 20 replayed incidents each pair with a >= 0.85 prediction.
        assert report.true_positives == 20
        assert report.false_negatives == 0

    def test_far_incident_does_not_inflate_tp(self, tmp_path):
        """An incident far outside time_window does not match a prediction, so
        it must not inflate TP — recall/precision stay at the in-window count."""
        bt = Backtester(history_file=str(tmp_path / "h.jsonl"))
        _history_with_incidents(bt, n_incidents=20)
        now = time.time()
        incidents = [
            {"pod_key": f"ns/off-{i}", "failed_at": now, "state": "FAILED", "restart_count": 3}
            for i in range(20)
        ]
        # The far pod was predicted at high risk too, but its incident happened
        # long before the matching window (2x time_window in the past): it must
        # NOT produce a TP (and not consume the in-window counts either).
        incidents.append({
            "pod_key": "ns/off-40", "failed_at": now - 2 * 3600,
            "state": "FAILED", "restart_count": 7,
        })
        report = bt.evaluate_offline(incidents, time_window=3600)
        assert report.true_positives == 20
        assert report.false_negatives == 0
        assert report.matched_pairs == 40  # 20 TP + 20 TN healthy pairs; far one unmatched

    def test_replay_accepts_iso8601_failed_at(self, tmp_path):
        """Offline incidents may carry ISO-8601 timestamps, which are parsed to
        unix seconds and used as the outcome time."""
        bt = Backtester(history_file=str(tmp_path / "h.jsonl"))
        _history_with_incidents(bt, n_incidents=12)
        iso = datetime.now(timezone.utc).isoformat()
        incidents = [
            {"pod_key": f"ns/off-{i}", "failed_at": iso,
             "state": "FAILED", "restart_count": 3}
            for i in range(12)
        ]
        report = bt.evaluate_offline(incidents)
        assert report.true_positives == 12
        assert report.validated_on_failures is True

    def test_invalid_failed_at_raises(self, tmp_path):
        bt = Backtester(history_file=str(tmp_path / "h.jsonl"))
        with pytest.raises(ValueError):
            bt.evaluate_offline([{"pod_key": "ns/x", "failed_at": "not-a-time"}])


class TestDeterminism:
    def test_identical_history_yields_identical_report(self, tmp_path):
        def build(history_file):
            bt = Backtester(history_file=str(history_file))
            _realistic_healthy_history(bt)
            _failure_spiked_history(bt)
            return bt

        a = build(tmp_path / "a.jsonl")
        b = build(tmp_path / "b.jsonl")
        assert a.evaluate().to_dict() == b.evaluate().to_dict()

    def test_identical_offline_replay_is_deterministic(self, tmp_path):
        def build(history_file):
            bt = Backtester(history_file=str(history_file))
            _history_with_incidents(bt, n_incidents=12)
            now = time.time()
            incidents = [
                {"pod_key": f"ns/off-{i}", "failed_at": now, "state": "FAILED"}
                for i in range(12)
            ]
            return bt.evaluate_offline(incidents).to_dict()

        a = build(tmp_path / "a.jsonl")
        b = build(tmp_path / "b.jsonl")
        assert a == b
