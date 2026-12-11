import pytest

from causal_estimators import difference_in_means, regression_adjustment, simulate_confounded


def test_recovers_the_effect_under_confounding():
    data = simulate_confounded(n=20_000, ate=1.0, confounding=1.0, seed=2)
    estimate = regression_adjustment(data.X, data.t, data.y)
    assert abs(estimate.value - data.true_ate) < 0.05
    assert estimate.covers(data.true_ate)


def test_beats_the_naive_comparison_under_confounding():
    data = simulate_confounded(n=5_000, ate=1.0, confounding=1.5, seed=4)
    naive = difference_in_means(data.t, data.y)
    adjusted = regression_adjustment(data.X, data.t, data.y)
    assert abs(adjusted.value - data.true_ate) < abs(naive.value - data.true_ate) / 5


def test_interval_covers_the_truth_about_95_percent_of_the_time():
    hits = 0
    runs = 400
    for seed in range(runs):
        data = simulate_confounded(n=500, ate=1.0, confounding=1.0, seed=seed)
        hits += regression_adjustment(data.X, data.t, data.y).covers(data.true_ate)
    assert 0.92 <= hits / runs <= 0.98


def test_is_tighter_than_difference_in_means_in_an_experiment():
    data = simulate_confounded(n=2_000, ate=1.0, confounding=0.0, seed=5)
    naive = difference_in_means(data.t, data.y)
    adjusted = regression_adjustment(data.X, data.t, data.y)
    assert adjusted.se < naive.se / 1.5


def test_exact_on_noiseless_data():
    data = simulate_confounded(n=200, ate=3.0, confounding=1.0, noise=0.0, seed=6)
    estimate = regression_adjustment(data.X, data.t, data.y)
    assert estimate.value == pytest.approx(3.0)


def test_accepts_a_single_covariate_as_a_vector():
    data = simulate_confounded(n=1_000, n_covariates=1, seed=7)
    estimate = regression_adjustment(data.X[:, 0], data.t, data.y)
    assert abs(estimate.value - data.true_ate) < 0.3


def test_rejects_mismatched_rows():
    data = simulate_confounded(n=100, seed=8)
    with pytest.raises(ValueError):
        regression_adjustment(data.X[:50], data.t, data.y)
