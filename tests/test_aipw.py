import numpy as np
import pytest

from causal_estimators import (
    aipw,
    difference_in_means,
    inverse_propensity_weighting,
    regression_adjustment,
    sigmoid,
    simulate_confounded,
)


def curved_study(n, seed, ate=1.0):
    """One confounder whose effect on the outcome is S-shaped, not linear.

    Treatment follows a logistic model in ``x``, so a logistic propensity is
    right, while a straight line in ``x`` is the wrong outcome model: it
    misses the outcome in the same direction that treatment leans.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    propensity = sigmoid(1.5 * x)
    t = rng.binomial(1, propensity)
    y = ate * t + 3.0 * np.tanh(2.0 * x) + rng.normal(size=n)
    return x, t, y, propensity


def test_recovers_the_effect_under_confounding():
    data = simulate_confounded(n=20_000, ate=1.0, confounding=1.0, seed=2)
    estimate = aipw(data.X, data.t, data.y)
    assert abs(estimate.value - data.true_ate) < 0.05
    assert estimate.covers(data.true_ate)


def test_beats_the_naive_comparison_under_confounding():
    data = simulate_confounded(n=5_000, ate=1.0, confounding=1.5, seed=4)
    naive = difference_in_means(data.t, data.y)
    robust = aipw(data.X, data.t, data.y)
    assert abs(robust.value - data.true_ate) < abs(naive.value - data.true_ate) / 5


def test_interval_covers_the_truth_about_95_percent_of_the_time():
    hits = 0
    runs = 400
    for seed in range(runs):
        data = simulate_confounded(n=1_000, ate=1.0, confounding=0.5, seed=seed)
        hits += aipw(data.X, data.t, data.y).covers(data.true_ate)
    assert 0.92 <= hits / runs <= 0.98


def test_survives_a_wrong_propensity_when_the_outcome_model_is_right():
    # Pretend treatment was a fair coin flip. Weighting alone is then just the
    # naive comparison; the outcome regressions carry the estimate.
    data = simulate_confounded(n=20_000, ate=1.0, confounding=1.0, seed=2)
    coin = np.full(data.t.size, 0.5)
    weighted = inverse_propensity_weighting(None, data.t, data.y, propensity=coin)
    robust = aipw(data.X, data.t, data.y, propensity=coin)
    assert abs(weighted.value - data.true_ate) > 0.5
    assert abs(robust.value - data.true_ate) < 0.05


def test_survives_a_wrong_outcome_model_when_the_propensity_is_right():
    values, regression = [], []
    for seed in range(50):
        x, t, y, _ = curved_study(5_000, seed)
        values.append(aipw(x, t, y).value)
        regression.append(regression_adjustment(x, t, y).value)
    assert abs(np.mean(regression) - 1.0) > 0.15
    assert abs(np.mean(values) - 1.0) < 0.05


def test_has_no_guarantee_when_both_models_are_wrong():
    values = []
    for seed in range(50):
        x, t, y, _ = curved_study(5_000, seed)
        values.append(aipw(x, t, y, propensity=np.full(t.size, 0.5)).value)
    assert abs(np.mean(values) - 1.0) > 0.15


def test_is_tighter_than_weighting_when_the_outcome_model_is_right():
    data = simulate_confounded(n=5_000, ate=1.0, confounding=1.0, seed=3)
    weighted = inverse_propensity_weighting(data.X, data.t, data.y)
    robust = aipw(data.X, data.t, data.y)
    assert robust.se < weighted.se


def test_exact_on_noiseless_data_whatever_the_propensity():
    data = simulate_confounded(n=200, ate=3.0, confounding=1.0, noise=0.0, seed=6)
    assert aipw(data.X, data.t, data.y).value == pytest.approx(3.0)
    skewed = np.full(data.t.size, 0.9)
    assert aipw(data.X, data.t, data.y, propensity=skewed).value == pytest.approx(3.0)


def test_allows_the_effect_to_vary_with_a_covariate():
    # Effect is 1 + x, which averages to 1 over the sample but not over the
    # treated, who have higher x.
    rng = np.random.default_rng(13)
    n = 20_000
    x = rng.normal(size=n)
    t = rng.binomial(1, sigmoid(x))
    y = (1.0 + x) * t + x + rng.normal(size=n)
    truth = 1.0 + x.mean()
    estimate = aipw(x, t, y)
    assert abs(estimate.value - truth) < 0.05


def test_accepts_a_single_covariate_as_a_vector():
    data = simulate_confounded(n=1_000, n_covariates=1, seed=7)
    estimate = aipw(data.X[:, 0], data.t, data.y)
    assert abs(estimate.value - data.true_ate) < 0.3


def test_rejects_bad_input():
    data = simulate_confounded(n=100, seed=12)
    with pytest.raises(ValueError):
        aipw(data.X[:50], data.t, data.y)
    with pytest.raises(ValueError):
        aipw(data.X, data.t, data.y, propensity=data.propensity[:50])
    with pytest.raises(ValueError):
        aipw(data.X, data.t, data.y, propensity=np.ones(100))


def test_rejects_an_arm_too_small_to_fit():
    data = simulate_confounded(n=100, n_covariates=3, seed=12)
    t = np.zeros(100, dtype=int)
    t[:3] = 1
    with pytest.raises(ValueError):
        aipw(data.X, t, data.y, propensity=np.full(100, 0.5))
