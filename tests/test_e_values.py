import numpy as np
import pytest

from causal_estimators import (
    RiskRatio,
    confounding_bias_factor,
    e_value,
    risk_ratio,
    simulate_hidden_confounder,
)


def test_risk_ratio_by_hand():
    t = np.array([1] * 10 + [0] * 10)
    y = np.array([1] * 6 + [0] * 4 + [1] * 3 + [0] * 7)
    estimate = risk_ratio(t, y)
    assert estimate.value == pytest.approx(2.0)
    assert estimate.log_se == pytest.approx(np.sqrt(0.4 / 6 + 0.7 / 3))
    low, high = estimate.ci
    assert low * high == pytest.approx(4.0)  # symmetric on the log scale


def test_risk_ratio_covers_the_truth_in_an_experiment():
    hits = 0
    runs = 400
    for seed in range(runs):
        data = simulate_hidden_confounder(
            n=2_000, risk_ratio=1.5, treated_if_exposed=0.5, treated_if_unexposed=0.5, seed=seed
        )
        hits += risk_ratio(data.t, data.y).covers(data.true_risk_ratio)
    assert 0.92 <= hits / runs <= 0.98


def test_a_hidden_confounder_fakes_an_effect():
    # The README example: the treatment does nothing.
    data = simulate_hidden_confounder(n=50_000, seed=1)
    estimate = risk_ratio(data.t, data.y)
    assert data.true_risk_ratio == 1.0
    assert estimate.value == pytest.approx(data.confounded_risk_ratio, rel=0.05)
    assert estimate.ci[0] > 1.5
    # One of the confounder's two associations has to reach the E-value.
    assert max(data.rr_treatment, data.rr_outcome) > e_value(estimate).point
    # Comparing within levels of the confounder removes the effect.
    for level in (0, 1):
        rows = data.confounder == level
        assert risk_ratio(data.t[rows], data.y[rows]).value == pytest.approx(1.0, abs=0.12)


@pytest.mark.parametrize("exposed", [0.1, 0.5, 0.7, 0.95])
@pytest.mark.parametrize("unexposed", [0.05, 0.3, 0.5, 0.9])
@pytest.mark.parametrize("rr_outcome", [1.0, 2.0, 8.0])
def test_bias_never_exceeds_the_bias_factor(exposed, unexposed, rr_outcome):
    data = simulate_hidden_confounder(
        n=10,
        treated_if_exposed=exposed,
        treated_if_unexposed=unexposed,
        rr_outcome=rr_outcome,
        seed=0,
    )
    bias = data.confounded_risk_ratio / data.true_risk_ratio
    factor = confounding_bias_factor(data.rr_treatment, data.rr_outcome)
    assert 1 / factor - 1e-12 <= bias <= factor + 1e-12


def test_bias_factor_is_reached_when_every_treated_unit_is_exposed():
    data = simulate_hidden_confounder(
        n=10, treated_if_exposed=0.5, treated_if_unexposed=1e-9, rr_outcome=4.0, seed=0
    )
    # Carriers are 1/3 of the controls and all of the treated, a ratio of 3.
    # The non-carriers' ratio is unbounded, so use the carriers' one.
    assert data.confounded_risk_ratio == pytest.approx(confounding_bias_factor(3.0, 4.0))


def test_a_confounder_tied_to_only_one_side_does_no_harm():
    assert confounding_bias_factor(1.0, 10.0) == 1.0
    assert confounding_bias_factor(10.0, 1.0) == 1.0


@pytest.mark.parametrize("rr", [1.0, 1.2, 2.0, 3.9, 10.0])
def test_e_value_solves_the_bias_factor_equation(rr):
    e = e_value(RiskRatio(rr, 0.1, 100)).point
    assert confounding_bias_factor(e, e) == pytest.approx(rr)


def test_protective_effects_mirror_harmful_ones():
    harmful = e_value(RiskRatio(2.0, 0.1, 100))
    protective = e_value(RiskRatio(0.5, 0.1, 100))
    assert harmful.point == pytest.approx(2 + np.sqrt(2))
    assert protective.point == pytest.approx(harmful.point)
    assert protective.interval == pytest.approx(harmful.interval)


def test_interval_e_value_uses_the_end_nearest_one():
    estimate = RiskRatio(2.0, 0.1, 100)
    low = estimate.ci[0]
    result = e_value(estimate)
    assert result.interval == pytest.approx(low + np.sqrt(low * (low - 1)))
    assert 1 < result.interval < result.point
    # An interval that already contains 1 needs no confounder to explain it.
    assert e_value(RiskRatio(1.2, 0.5, 100)).interval == 1.0


def test_rejects_bad_inputs():
    t = np.array([0, 0, 1, 1])
    with pytest.raises(ValueError, match="y must contain only 0 and 1"):
        risk_ratio(t, np.array([0.0, 1.0, 2.0, 1.0]))
    with pytest.raises(ValueError, match="at least one event"):
        risk_ratio(t, np.array([0, 0, 1, 1]))
    with pytest.raises(ValueError, match="at least 1"):
        confounding_bias_factor(0.5, 2.0)
    with pytest.raises(ValueError, match="base_risk"):
        simulate_hidden_confounder(base_risk=0.5, rr_outcome=3.0)
    with pytest.raises(ValueError, match="treatment probabilities"):
        simulate_hidden_confounder(treated_if_exposed=1.0)
