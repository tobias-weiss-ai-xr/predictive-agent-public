"""P7 self-healing prediction loop: deterministic reroute + honest tagging.

Pins the contract that a prediction never degrades silently: every reroute is
visible on the result as ``path`` + ``degraded`` + ``reroute_reason``.
"""

import inspect

import pytest

from predictive_agent.predictor import (
    DEFAULT_PREDICTION_PATH,
    KALMAN_FREE_PREDICTION_PATH,
    KALMAN_MIN_CONFIDENCE,
    REROUTE_KALMAN_UNSTABLE,
    REROUTE_LLM_UNAVAILABLE,
    PredictionResult,
    Predictor,
)

# Baseline quiet pod: HEALTHY state, tiny transition probabilities, stable
# trend -> confidence 0.9 * (1 - 0.011) ~= 0.89, well above the threshold.
STABLE = dict(
    pod_key="ns/stable-0",
    memory_pct=40.0,
    memory_trend_mib_per_min=0.1,
    memory_limit_mib=1024,
    memory_mib=400,
    cpu_pct=20.0,
    restart_rate_per_hr=0.0,
    log_error_rate_per_min=0.0,
    node_memory_pressure=False,
    node_disk_pressure=False,
    markov_state="HEALTHY",
    markov_p_critical=0.01,
    markov_p_failed=0.001,
)


def _predict(**over):
    """Run predict() on the baseline pod; kwargs override any parameter."""
    return Predictor().predict(**{**STABLE, **over})


# ─── (a) stable pod keeps the default path ───────────────────────────────


def test_stable_pod_keeps_default_path():
    result = _predict()
    assert result.path == DEFAULT_PREDICTION_PATH == "kalman+markov+bayesian"
    assert result.degraded is False
    assert result.reroute_reason == ""
    assert result.confidence >= KALMAN_MIN_CONFIDENCE


def test_default_field_values_are_non_degraded():
    """A hand-built result (no predict()) is not degraded by default."""
    result = PredictionResult(
        pod_key="ns/pod",
        risk_score=0.2,
        ttf_minutes=None,
        confidence=0.9,
        markov_state="HEALTHY",
        memory_trend=0.0,
        cpu_trend=0.0,
        memory_pct=40.0,
        cpu_pct=20.0,
    )
    assert result.path == "kalman+markov+bayesian"
    assert result.degraded is False
    assert result.reroute_reason == ""


# ─── (b) Kalman instability reroutes to markov+bayesian ──────────────────


@pytest.mark.parametrize(
    "over",
    [
        # Transition probabilities dominate the confidence product.
        dict(markov_p_critical=0.7, markov_p_failed=0.0),
        # A CRITICAL state with a real chance of failing out of it.
        dict(markov_state="CRITICAL", markov_p_critical=0.5, markov_p_failed=0.2),
        # Volatile trend + stressed state: 0.5 * 0.5 * 0.7 = 0.175.
        dict(markov_state="STRESSED", memory_trend_mib_per_min=50.0, markov_p_critical=0.4, markov_p_failed=0.1),
    ],
)
def test_unstable_kalman_drops_kalman_stage(over):
    result = _predict(**over)
    assert result.confidence < KALMAN_MIN_CONFIDENCE
    assert result.path == KALMAN_FREE_PREDICTION_PATH == "markov+bayesian"
    assert "kalman" not in result.path
    assert result.degraded is True
    assert result.reroute_reason == REROUTE_KALMAN_UNSTABLE == "kalman_unstable"


def test_kalman_unstable_boundary_is_strict():
    """Exactly KALMAN_MIN_CONFIDENCE (CRITICAL, no transition pressure) is
    still trusted — the reroute only fires below the constant."""
    trusted = _predict(markov_state="CRITICAL", markov_p_critical=0.0, markov_p_failed=0.0)
    assert trusted.confidence == pytest.approx(KALMAN_MIN_CONFIDENCE)
    assert trusted.path == DEFAULT_PREDICTION_PATH
    assert trusted.degraded is False
    assert trusted.reroute_reason == ""


def test_kalman_unstable_still_computes_risk():
    """Reroute drops a stage, not the prediction: risk is still a valid
    score computed from the remaining signals (never None, never a raise)."""
    result = _predict(
        markov_state="CRITICAL",
        markov_p_critical=0.5,
        markov_p_failed=0.2,
        memory_pct=95.0,
        memory_trend_mib_per_min=5.0,
        memory_mib=970,
        restart_rate_per_hr=5.0,
        log_error_rate_per_min=10.0,
    )
    assert result.degraded is True
    assert isinstance(result.risk_score, float)
    assert 0.0 <= result.risk_score <= 1.0
    assert result.risk_score > 0.5
    assert result.ttf_minutes is not None and result.ttf_minutes > 0
    assert result.markov_state == "CRITICAL"


def test_reroute_is_deterministic():
    """Same inputs, same tags — the path decision must not wobble."""
    over = dict(markov_state="CRITICAL", markov_p_critical=0.5, markov_p_failed=0.2)
    runs = [_predict(**over) for _ in range(3)]
    tags = {(r.path, r.degraded, r.reroute_reason) for r in runs}
    assert tags == {(KALMAN_FREE_PREDICTION_PATH, True, REROUTE_KALMAN_UNSTABLE)}


# ─── (c) LLM unavailability is tagged, not silently skipped ──────────────


def test_llm_unavailable_tags_degraded_with_documented_reason():
    result = _predict(llm_available=False)
    # The offline path is unchanged — only the optional LLM stage is gone.
    assert result.path == DEFAULT_PREDICTION_PATH
    assert result.degraded is True
    assert result.reroute_reason == REROUTE_LLM_UNAVAILABLE == "llm_unavailable"
    assert result.risk_score == _predict().risk_score
    assert result.confidence == _predict().confidence


def test_llm_available_is_not_degraded_for_stable_pod():
    result = _predict(llm_available=True)
    assert result.degraded is False
    assert result.reroute_reason == ""
    assert result.path == DEFAULT_PREDICTION_PATH


def test_llm_available_is_keyword_only():
    """New parameter must not shift the positional contract of predict()."""
    param = inspect.signature(Predictor.predict).parameters["llm_available"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is True


def test_extra_positional_argument_is_rejected():
    """No parameter after pod_scheduled may be bound positionally."""
    params = [
        p for p in inspect.signature(Predictor.predict).parameters.values()
        if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD and p.name != "self"
    ]
    args = [STABLE.get(p.name, p.default) for p in params]
    assert len(args) == 25  # the pre-P7 positional surface is unchanged
    with pytest.raises(TypeError):
        Predictor().predict(*args, False)


def test_both_reroute_reasons_are_reported():
    """Honesty is additive: a dropped Kalman stage AND a missing LLM both
    show up, in a deterministic order."""
    result = _predict(
        markov_state="CRITICAL",
        markov_p_critical=0.5,
        markov_p_failed=0.2,
        llm_available=False,
    )
    assert result.path == KALMAN_FREE_PREDICTION_PATH
    assert result.degraded is True
    assert result.reroute_reason == f"{REROUTE_KALMAN_UNSTABLE}+{REROUTE_LLM_UNAVAILABLE}"


# ─── (d) regression: old positional call shape still works ───────────────


def test_positional_inputs_still_return_typed_result():
    """Pre-P7 call shape (12 positional args) must keep working."""
    result = Predictor().predict(
        "ns/pod-0",
        40.0,
        0.1,
        1024,
        400,
        20.0,
        0.0,
        0.0,
        False,
        False,
        "HEALTHY",
        0.01,
        0.001,
    )
    assert isinstance(result, PredictionResult)
    assert isinstance(result.path, str) and result.path
    assert isinstance(result.degraded, bool)
    assert isinstance(result.reroute_reason, str)
    assert result.path == DEFAULT_PREDICTION_PATH
    assert result.degraded is False
    assert result.reroute_reason == ""
    assert result.risk_score is not None
    assert result.confidence is not None


def test_every_path_combination_is_binary_observable():
    """degraded <-> non-empty reroute_reason, on every branch."""
    cases = [
        _predict(),
        _predict(markov_state="CRITICAL", markov_p_critical=0.5, markov_p_failed=0.2),
        _predict(llm_available=False),
        _predict(markov_state="CRITICAL", markov_p_critical=0.5, markov_p_failed=0.2, llm_available=False),
    ]
    for result in cases:
        assert result.degraded == bool(result.reroute_reason), result
        assert isinstance(result.path, str) and result.path
