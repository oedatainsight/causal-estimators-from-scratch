import numpy as np
import pytest

from causal_estimators import (
    Estimate,
    aipw,
    bootstrap,
    difference_in_differences,
    difference_in_means,
    inverse_propensity_weighting,
    regression_adjustment,
    simulate_confounded,
    simulate_panel,
    t_learner,
)


def median_gap(t, y):
    return np.median(y[t == 1]) - np.median(y[t == 0])


def relative_lift(t, y):
    return y[t == 1].mean() / y[t == 0].mean() - 1


@pytest.mark.parametrize("estimator", [regression_adjustment, inverse_propensity_weighting, aipw])
def test_agrees_with_the_analytic_standard_error(estimator):
    data = simulate_confounded(n=2_000, confounding=0.7, seed=1)
    analytic = estimator(data.X, data.t, data.y)
    resampled = bootstrap(estimator, data.X, data.t, data.y, n_resamples=600, seed=0)
    assert resampled.value == analytic.value
    assert resampled.se == pytest.approx(analytic.se, rel=0.12)
    assert resampled.ci == pytest.approx(analytic.ci, abs=0.5 * analytic.se)


@pytest.mark.parametrize("kind", ["percentile", "basic", "normal"])
def test_interval_covers_the_truth_about_95_percent_of_the_time(kind):
    hits = 0
    runs = 300
    for seed in range(runs):
        data = simulate_confounded(n=200, seed=seed)
        estimate = bootstrap(
            regression_adjustment, data.X, data.t, data.y, n_resamples=200, kind=kind, seed=seed
        )
        hits += estimate.covers(data.true_ate)
    assert 0.90 <= hits / runs <= 0.98


def test_covers_a_difference_in_medians_which_has_no_analytic_interval_here():
    hits = 0
    runs = 300
    for seed in range(runs):
        data = simulate_confounded(n=300, confounding=0.0, seed=seed)
        hits += bootstrap(median_gap, data.t, data.y, n_resamples=200, seed=seed).covers(1.0)
    assert 0.90 <= hits / runs <= 0.99


def test_percentile_interval_follows_a_change_of_scale():
    # Exponentiating the estimate exponentiates the interval. The normal
    # interval does not do this, and can leave the possible range.
    data = simulate_confounded(n=400, seed=2)

    def ratio(t, y):
        return np.exp(difference_in_means(t, y).value)

    plain = bootstrap(difference_in_means, data.t, data.y, n_resamples=401, seed=3)
    scaled = bootstrap(ratio, data.t, data.y, n_resamples=401, seed=3)
    assert scaled.ci == pytest.approx(np.exp(plain.ci))


def test_percentile_interval_can_be_lopsided():
    rng = np.random.default_rng(4)
    t = np.repeat([0, 1], 40)
    y = rng.exponential(size=80) * (1 + t)
    estimate = bootstrap(relative_lift, t, y, n_resamples=2_000, seed=5)
    low, high = estimate.ci
    assert high - estimate.value > 1.15 * (estimate.value - low)


def test_basic_interval_is_the_percentile_one_mirrored():
    data = simulate_confounded(n=300, seed=6)
    percentile = bootstrap(difference_in_means, data.t, data.y, n_resamples=100, seed=7)
    basic = bootstrap(difference_in_means, data.t, data.y, n_resamples=100, kind="basic", seed=7)
    assert np.array_equal(basic.replicates, percentile.replicates)
    assert basic.ci[0] == pytest.approx(2 * basic.value - percentile.ci[1])
    assert basic.ci[1] == pytest.approx(2 * basic.value - percentile.ci[0])


def test_resamples_a_panel_by_unit():
    panel = simulate_panel(n_units=800, seed=8)

    def did(y, group):
        return difference_in_differences(y, group, panel.treatment_start)

    analytic = did(panel.y, panel.group)
    resampled = bootstrap(did, panel.y, panel.group, n_resamples=600, seed=9)
    assert resampled.se == pytest.approx(analytic.se, rel=0.12)


def test_works_on_one_part_of_a_larger_result():
    data = simulate_confounded(n=1_000, seed=10)
    model = t_learner(data.X, data.t, data.y)
    slope = bootstrap(
        lambda X, t, y: t_learner(X, t, y).coef[1], data.X, data.t, data.y, n_resamples=500, seed=11
    )
    assert slope.se == pytest.approx(np.sqrt(model.covariance[1, 1]), rel=0.15)


def test_does_not_fix_a_biased_estimator():
    data = simulate_confounded(n=5_000, confounding=1.0, seed=12)
    naive = bootstrap(difference_in_means, data.t, data.y, n_resamples=200, seed=13)
    assert naive.ci[0] > data.true_ate + 0.5


def test_same_seed_same_answer():
    data = simulate_confounded(n=200, seed=14)
    first = bootstrap(difference_in_means, data.t, data.y, n_resamples=50, seed=1)
    second = bootstrap(difference_in_means, data.t, data.y, n_resamples=50, seed=1)
    other = bootstrap(difference_in_means, data.t, data.y, n_resamples=50, seed=2)
    assert np.array_equal(first.replicates, second.replicates)
    assert not np.array_equal(first.replicates, other.replicates)


def test_is_an_estimate_and_names_its_method():
    data = simulate_confounded(n=200, seed=15)
    estimate = bootstrap(difference_in_means, data.t, data.y, n_resamples=50, seed=1)
    assert isinstance(estimate, Estimate)
    assert estimate.method == "bootstrap_difference_in_means"
    assert bootstrap(median_gap, data.t, data.y, n_resamples=50).method == "bootstrap_median_gap"


def test_a_failing_resample_is_an_error_not_a_silent_skip():
    t = np.array([1, 1, 0, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError, match="failed on resample"):
        bootstrap(difference_in_means, t, np.arange(8.0), n_resamples=200, seed=0)


def test_rejects_bad_arguments():
    t, y = np.array([0, 0, 1, 1] * 10), np.arange(40.0)
    with pytest.raises(ValueError, match="kind"):
        bootstrap(difference_in_means, t, y, kind="magic")
    with pytest.raises(ValueError, match="n_resamples"):
        bootstrap(difference_in_means, t, y, n_resamples=1)
    with pytest.raises(ValueError, match="same number of rows"):
        bootstrap(difference_in_means, t, y[:-1])
    with pytest.raises(ValueError, match="at least one array"):
        bootstrap(difference_in_means)
    with pytest.raises(ValueError, match="lambda"):
        bootstrap(difference_in_differences, y, t, 3)
