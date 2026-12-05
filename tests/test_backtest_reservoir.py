"""R3-P2T1: stratified positive reservoir for backtest validation.

The backtester keeps only the newest ``MAX_HISTORY_RECORDS`` (default 10_000)
predictions and outcomes. That newest-N cap is blind to class: a burst of real
failures followed by >10k healthy records erases every actual_failure=True
outcome, so ``/backtest`` reports ``positive_samples=0`` and
``validated_on_failures=false`` live even though the model DID observe genuine
failures — the positive class is starved by the trim, not by reality.

These tests pin the stratified positive reservoir: a bounded set of
actual-failure outcomes (and the predictions that pair with them) survives the
newest-N trim, so at least one positive sample remains, ``positive_samples>0``,
and ``validated_on_failures`` reflects the real (not trimmed-away) footprint —
while total in-memory history stays within ``MAX_HISTORY_RECORDS`` / the
reservoir stays within ``MAX_POSITIVE_RESERVOIR``.
"""

import time

from predictive_agent.backtester import (
    MAX_HISTORY_RECORDS,
    MAX_POSITIVE_RESERVOIR,
    MIN_POSITIVE_SAMPLES_FOR_VALIDATION,
    Backtester,
)


def _pred(pod_key, risk, ttf=30, markov="HEALTHY"):
    """Keyword args for Backtester.record_prediction (test_backtest_positive_class
    uses the same shape)."""
    return dict(
        pod_key=pod_key, risk_score=risk, ttf_minutes=ttf, confidence=0.8,
        markov_state=markov, memory_pct=40, cpu_pct=40,
        memory_trend=0.0, cpu_trend=0.0,
    )


def _healthy_flood(bt, count=MAX_HISTORY_RECORDS + 50):
    """Feed healthy prediction/outcome pairs so the newest-N trim kicks in."""
    for i in range(count):
        bt.record_prediction(**_pred(f"ns/h-{i % 100}", 0.2))
        bt.record_outcome(
            pod_key=f"ns/h-{i % 100}", actual_failure=False,
            restart_count=0, state="HEALTHY",
        )


def _failure_pairs(bt, count, prefix="ns/bad"):
    """Record genuine failure pairs: a high-risk prediction immediately
    followed by an actual_failure=True outcome (the live signal the reservoir
    must protect)."""
    for i in range(count):
        bt.record_prediction(**_pred(f"{prefix}-{i}", 0.85, 5, "DEGRADED"))
        bt.record_outcome(
            pod_key=f"{prefix}-{i}", actual_failure=True, restart_count=4,
            state="FAILED", actual_ttf_minutes=2,
        )


class TestStratifiedPositiveReservoir:
    def test_positive_survives_old_failures_then_healthy_flood(self, tmp_path):
        """A burst of failures that predates a >10k healthy flood must NOT be
        erased by the newest-N trim: at least one actual-failure outcome and its
        matching prediction survive, so positive_samples > 0."""
        bt = Backtester(history_file=str(tmp_path / "h.jsonl"))
        _failure_pairs(bt, MIN_POSITIVE_SAMPLES_FOR_VALIDATION)
        _healthy_flood(bt, count=MAX_HISTORY_RECORDS + 50)

        # The reservoir protects the positive stratum in memory.
        assert any(o.actual_failure for o in bt._outcomes)
        assert any(o.actual_failure for o in bt._positive_outcomes)
        assert len(bt._positive_outcomes) > 0
        assert len(bt._positive_predictions) > 0

        report = bt.evaluate()
        assert report.positive_samples > 0
        assert report.positive_samples == MIN_POSITIVE_SAMPLES_FOR_VALIDATION
        assert report.true_positives > 0

    def test_positive_survives_failures_then_second_healthy_flood(self, tmp_path):
        """Task verbatim: feed >10000 healthy records, then failure outcomes,
        then trim (a further healthy flush pushes the failures out of the
        newest-N tail) — the positives must still survive via the reservoir."""
        bt = Backtester(history_file=str(tmp_path / "h.jsonl"))
        _healthy_flood(bt, count=MAX_HISTORY_RECORDS + 50)
        _failure_pairs(bt, MIN_POSITIVE_SAMPLES_FOR_VALIDATION)
        # These extra healthy records would normally evict the failures from
        # the newest-N tail.
        _healthy_flood(bt, count=50)

        assert any(o.actual_failure for o in bt._outcomes)
        report = bt.evaluate()
        assert report.positive_samples > 0
        assert report.positive_samples == MIN_POSITIVE_SAMPLES_FOR_VALIDATION

    def test_validated_on_failures_when_enough_positives_survive(self, tmp_path):
        """>= BACKTEST_MIN_POSITIVE_SAMPLES protected positives flip
        validated_on_failures to true even after a trim that would otherwise
        starve the positive class."""
        bt = Backtester(history_file=str(tmp_path / "h.jsonl"))
        _failure_pairs(bt, MIN_POSITIVE_SAMPLES_FOR_VALIDATION + 5)
        _healthy_flood(bt, count=MAX_HISTORY_RECORDS + 50)

        report = bt.evaluate()
        assert report.positive_samples >= MIN_POSITIVE_SAMPLES_FOR_VALIDATION
        assert report.validated_on_failures is True

    def test_no_positive_means_not_validated(self, tmp_path):
        """A pure healthy flood (zero actual failures) stays starved: positive
        samples are 0 and validated_on_failures stays false."""
        bt = Backtester(history_file=str(tmp_path / "h.jsonl"))
        _healthy_flood(bt, count=MAX_HISTORY_RECORDS + 100)

        report = bt.evaluate()
        assert report.positive_samples == 0
        assert report.positive_rate == 0.0
        assert report.validated_on_failures is False
        assert report.true_positives == 0
        assert report.false_negatives == 0

    def test_below_threshold_positives_not_validated(self, tmp_path):
        """A handful of surviving positives below the validation threshold must
        not flip validated_on_failures."""
        bt = Backtester(history_file=str(tmp_path / "h.jsonl"))
        _failure_pairs(bt, max(MIN_POSITIVE_SAMPLES_FOR_VALIDATION - 1, 1))
        _healthy_flood(bt, count=MAX_HISTORY_RECORDS + 50)

        report = bt.evaluate()
        assert 0 < report.positive_samples < MIN_POSITIVE_SAMPLES_FOR_VALIDATION
        assert report.validated_on_failures is False

    def test_reservoir_and_history_stay_bounded(self, tmp_path):
        """More failures than the reservoir cap, plus a healthy flood: neither
        the reservoir nor the total in-memory history grows without bound."""
        bt = Backtester(history_file=str(tmp_path / "h.jsonl"))
        _failure_pairs(bt, MAX_POSITIVE_RESERVOIR + 100)
        _healthy_flood(bt, count=MAX_HISTORY_RECORDS + 500)

        assert 0 < len(bt._positive_outcomes) <= MAX_POSITIVE_RESERVOIR
        assert 0 < len(bt._positive_predictions) <= MAX_POSITIVE_RESERVOIR
        assert len(bt._predictions) <= MAX_HISTORY_RECORDS
        assert len(bt._outcomes) <= MAX_HISTORY_RECORDS

        report = bt.evaluate()
        assert report.positive_samples > 0
        assert report.validated_on_failures is True

    def test_positives_survive_reload_from_history_file(self, tmp_path):
        """Reloading from the persisted JSONL reconstructs the positive
        reservoir: a restart must not lose the protected failure stratum."""
        path = str(tmp_path / "h.jsonl")
        bt = Backtester(history_file=path)
        _failure_pairs(bt, MIN_POSITIVE_SAMPLES_FOR_VALIDATION)
        _healthy_flood(bt, count=MAX_HISTORY_RECORDS + 50)

        bt2 = Backtester(history_file=path)
        assert any(o.actual_failure for o in bt2._outcomes)
        assert len(bt2._positive_outcomes) == MIN_POSITIVE_SAMPLES_FOR_VALIDATION

        report = bt2.evaluate()
        assert report.positive_samples > 0
        assert report.validated_on_failures is True

    def test_offline_incident_replay_still_works(self, tmp_path):
        """Offline incident replay must still produce genuine validated
        positives after a healthy flood and alongside the reservoir."""
        bt = Backtester(history_file=str(tmp_path / "h.jsonl"))
        # Genuine failures protected by the reservoir.
        _failure_pairs(bt, MIN_POSITIVE_SAMPLES_FOR_VALIDATION)
        _healthy_flood(bt, count=MAX_HISTORY_RECORDS + 50)
        # Fresh high-risk predictions for pods whose incidents we replay now.
        for i in range(MIN_POSITIVE_SAMPLES_FOR_VALIDATION):
            bt.record_prediction(**_pred(f"ns/rep-{i}", 0.9, 5, "DEGRADED"))
        incidents = [
            {"pod_key": f"ns/rep-{i}", "failed_at": time.time(),
             "state": "FAILED", "restart_count": 2}
            for i in range(MIN_POSITIVE_SAMPLES_FOR_VALIDATION)
        ]
        report = bt.evaluate_offline(incidents)
        assert report.positive_samples >= MIN_POSITIVE_SAMPLES_FOR_VALIDATION
        assert report.validated_on_failures is True
