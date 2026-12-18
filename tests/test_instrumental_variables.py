import warnings

import numpy as np
import pytest

from causal_estimators import (
    WeakInstrumentWarning,
    first_stage_f,
    simulate_iv,
    two_stage_least_squares,
    wald_estimate,
)


def ols_effect(data):
    """Coefficient on t from a regression of y on [1, t, X]: confounded."""
    design = np.column_stack([np.ones(data.t.size), data.t, data.X])
    return np.linalg.lstsq(design, data.y, rcond=None)[0][1]


def test_recovers_the_effect_that_regression_gets_wrong():
    # The README example.
    data = simulate_iv(n=20_000, effect=1.0, confounding=1.0, seed=1)
    estimate = two_stage_least_squares(data.Z, data.t, data.y, data.X)
    assert abs(estimate.value - data.true_effect) < 0.1
    assert estimate.covers(data.true_effect)
    assert not estimate.weak
    # The unmeasured confounder raises both t and y, so regression overshoots.
    assert ols_effect(data) - data.true_effect > 0.3
    wald = wald_estimate(data.Z[:, 0], data.t, data.y)
    assert abs(wald.value - data.true_effect) < 0.1
    assert wald.covers(data.true_effect)


def test_regression_bias_does_not_shrink_with_more_data():
    small = simulate_iv(n=2_000, seed=2)
    large = simulate_iv(n=200_000, seed=2)
    assert ols_effect(large) - large.true_effect > 0.3
    assert abs(ols_effect(large) - ols_effect(small)) < 0.1


def test_using_the_treatment_as_its_own_instrument_is_plain_regression():
    data = simulate_iv(n=500, seed=3)
    estimate = two_stage_least_squares(data.t, data.t, data.y, data.X)
    assert estimate.value == pytest.approx(ols_effect(data))


def test_wald_equals_two_stage_least_squares_with_one_binary_instrument():
    data = simulate_iv(n=1_000, n_covariates=0, seed=4)
    wald = wald_estimate(data.Z[:, 0], data.t, data.y)
    tsls = two_stage_least_squares(data.Z, data.t, data.y)
    assert wald.value == pytest.approx(tsls.value)
    assert wald.se == pytest.approx(tsls.se, rel=0.02)


def test_wald_by_hand():
    z = np.array([0, 0, 0, 1, 1, 1])
    t = np.array([0.0, 1.0, 2.0, 2.0, 3.0, 4.0])
    y = np.array([1.0, 1.0, 4.0, 5.0, 6.0, 7.0])
    # Outcome moves by 4, treatment by 2.
    with pytest.warns(WeakInstrumentWarning):
        estimate = wald_estimate(z, t, y)
    assert estimate.value == pytest.approx(2.0)
    assert estimate.first_stage_f == pytest.approx(6.0)


@pytest.mark.parametrize("estimator", ["2sls", "wald"])
def test_interval_covers_the_truth_about_95_percent_of_the_time(estimator):
    hits = 0
    runs = 400
    for seed in range(runs):
        data = simulate_iv(n=500, seed=seed)
        if estimator == "2sls":
            estimate = two_stage_least_squares(data.Z, data.t, data.y, data.X)
        else:
            estimate = wald_estimate(data.Z[:, 0], data.t, data.y)
        hits += estimate.covers(data.true_effect)
    assert 0.92 <= hits / runs <= 0.98


def test_several_instruments_and_covariates():
    data = simulate_iv(n=20_000, n_instruments=3, n_covariates=4, seed=5)
    estimate = two_stage_least_squares(data.Z, data.t, data.y, data.X)
    assert estimate.n_instruments == 3
    assert abs(estimate.value - data.true_effect) < 0.05
    assert estimate.covers(data.true_effect)


def test_first_stage_f_averages_one_when_the_instruments_do_nothing():
    values = []
    for seed in range(300):
        data = simulate_iv(n=500, strength=0.0, n_instruments=3, seed=seed)
        values.append(first_stage_f(data.Z, data.t, data.X))
    assert np.mean(values) == pytest.approx(1.0, abs=0.15)


def test_first_stage_f_matches_the_squared_t_statistic_with_one_instrument():
    data = simulate_iv(n=400, n_covariates=0, seed=6)
    z = data.Z[:, 0]
    design = np.column_stack([np.ones(z.size), z])
    coef, rss = np.linalg.lstsq(design, data.t, rcond=None)[:2]
    se = np.sqrt(rss[0] / (z.size - 2) * np.linalg.inv(design.T @ design)[1, 1])
    assert first_stage_f(data.Z, data.t) == pytest.approx((coef[1] / se) ** 2)


def test_strong_instruments_raise_no_warning():
    data = simulate_iv(n=2_000, strength=1.0, seed=7)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        two_stage_least_squares(data.Z, data.t, data.y, data.X)
        wald_estimate(data.Z[:, 0], data.t, data.y)


def test_weak_instruments_warn():
    data = simulate_iv(n=1_000, strength=0.05, seed=8)
    with pytest.warns(WeakInstrumentWarning, match="weak"):
        estimate = two_stage_least_squares(data.Z, data.t, data.y, data.X)
    assert estimate.weak
    assert estimate.first_stage_f < 10
    with pytest.warns(WeakInstrumentWarning):
        wald_estimate(data.Z[:, 0], data.t, data.y)


def test_many_weak_instruments_drift_toward_the_confounded_regression():
    weak_errors, strong_errors, ols_errors = [], [], []
    for seed in range(200):
        weak = simulate_iv(n=1_000, strength=0.05, n_instruments=10, seed=seed)
        strong = simulate_iv(n=1_000, strength=1.0, n_instruments=10, seed=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", WeakInstrumentWarning)
            weak_errors.append(
                two_stage_least_squares(weak.Z, weak.t, weak.y, weak.X).value - 1.0
            )
        strong_errors.append(
            two_stage_least_squares(strong.Z, strong.t, strong.y, strong.X).value - 1.0
        )
        ols_errors.append(ols_effect(weak) - 1.0)
    ols_bias = np.mean(ols_errors)
    # Weak: most of the regression's bias comes back. Strong: almost none.
    assert np.mean(weak_errors) > 0.5 * ols_bias
    assert abs(np.mean(strong_errors)) < 0.1 * ols_bias


def test_weak_instrument_intervals_cover_less_often_than_they_claim():
    hits = 0
    runs = 300
    for seed in range(runs):
        data = simulate_iv(n=1_000, strength=0.05, n_instruments=10, seed=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", WeakInstrumentWarning)
            estimate = two_stage_least_squares(data.Z, data.t, data.y, data.X)
        hits += estimate.covers(data.true_effect)
    assert hits / runs < 0.9


def test_rejects_bad_inputs():
    data = simulate_iv(n=100, seed=9)
    with pytest.raises(ValueError, match="z must contain only 0 and 1"):
        wald_estimate(data.t, data.t, data.y)
    with pytest.raises(ValueError, match="one entry per unit"):
        wald_estimate(data.Z[:50, 0], data.t, data.y)
    with pytest.raises(ValueError, match="one row per unit"):
        two_stage_least_squares(data.Z[:50], data.t, data.y)
    with pytest.raises(ValueError, match="one row per unit"):
        two_stage_least_squares(data.Z, data.t, data.y, data.X[:50])
    with pytest.raises(ValueError, match="same length"):
        two_stage_least_squares(data.Z, data.t, data.y[:50])
    with pytest.raises(ValueError, match="at least one instrument"):
        two_stage_least_squares(np.empty((100, 0)), data.t, data.y)


def test_simulator_shapes_and_truth():
    data = simulate_iv(n=300, n_instruments=2, n_covariates=3, effect=0.5, seed=10)
    assert data.Z.shape == (300, 2)
    assert data.X.shape == (300, 3)
    assert data.t.shape == data.y.shape == data.confounder.shape == (300,)
    assert set(np.unique(data.Z)) <= {0.0, 1.0}
    assert data.true_effect == 0.5
    # The instruments are independent of the confounder by construction.
    assert abs(np.corrcoef(data.Z[:, 0], data.confounder)[0, 1]) < 0.2
    with pytest.raises(ValueError):
        simulate_iv(n=5)
    with pytest.raises(ValueError):
        simulate_iv(n_instruments=0)
