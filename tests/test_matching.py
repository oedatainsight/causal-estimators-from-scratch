import numpy as np
import pytest

from causal_estimators import (
    aipw,
    difference_in_means,
    propensity_score_matching,
    sigmoid,
    simulate_confounded,
)


def varying_effect_study(n, seed):
    """Effect is 1 + x, and units with higher x are more likely treated."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    t = rng.binomial(1, sigmoid(x))
    y = (1.0 + x) * t + x + rng.normal(size=n)
    return x, t, y


def test_recovers_the_effect_under_confounding():
    data = simulate_confounded(n=20_000, ate=1.0, confounding=1.0, seed=2)
    estimate = propensity_score_matching(data.X, data.t, data.y)
    assert abs(estimate.value - data.true_ate) < 0.05
    assert estimate.covers(data.true_ate)
    assert estimate.method == "psm_ate"


def test_beats_the_naive_comparison_under_confounding():
    data = simulate_confounded(n=5_000, ate=1.0, confounding=1.5, seed=4)
    naive = difference_in_means(data.t, data.y)
    matched = propensity_score_matching(data.X, data.t, data.y)
    assert abs(matched.value - data.true_ate) < abs(naive.value - data.true_ate) / 5


@pytest.mark.parametrize("estimand", ["ate", "att"])
def test_interval_covers_the_truth_about_95_percent_of_the_time(estimand):
    hits = 0
    runs = 400
    for seed in range(runs):
        data = simulate_confounded(n=1_000, ate=1.0, confounding=0.5, seed=seed)
        estimate = propensity_score_matching(data.X, data.t, data.y, estimand=estimand)
        hits += estimate.covers(data.true_ate)
    assert 0.92 <= hits / runs <= 0.98


def test_att_and_ate_differ_when_the_effect_varies_with_a_confounder():
    x, t, y = varying_effect_study(20_000, seed=13)
    true_ate = 1.0 + x.mean()
    true_att = 1.0 + x[t == 1].mean()
    assert true_att - true_ate > 0.3

    ate = propensity_score_matching(x, t, y, estimand="ate")
    att = propensity_score_matching(x, t, y, estimand="att")
    assert abs(ate.value - true_ate) < 0.1
    assert abs(att.value - true_att) < 0.1
    assert att.method == "psm_att"
    assert att.n_matched == t.sum()
    assert ate.n_matched == t.size


def test_matches_a_hand_worked_example():
    # Treated unit 0 (0.60) is closest to control 2 (0.58); treated unit 1
    # (0.30) is closest to control 3 (0.33). Control 4 is never used.
    t = np.array([1, 1, 0, 0, 0])
    propensity = np.array([0.60, 0.30, 0.58, 0.33, 0.10])
    y = np.array([5.0, 3.0, 4.0, 1.0, 100.0])
    att = propensity_score_matching(None, t, y, estimand="att", propensity=propensity)
    assert att.value == pytest.approx(((5.0 - 4.0) + (3.0 - 1.0)) / 2)

    # For the ATE the controls are matched too: 2 -> 0, 3 -> 1, 4 -> 1.
    ate = propensity_score_matching(None, t, y, estimand="ate", propensity=propensity)
    assert ate.value == pytest.approx((1.0 + 2.0 + 1.0 + 2.0 + (3.0 - 100.0)) / 5)


def test_one_control_can_be_matched_to_several_treated_units():
    t = np.array([1, 1, 1, 0, 0])
    propensity = np.array([0.70, 0.72, 0.68, 0.71, 0.05])
    y = np.array([3.0, 4.0, 5.0, 1.0, -50.0])
    att = propensity_score_matching(None, t, y, estimand="att", propensity=propensity)
    assert att.value == pytest.approx(4.0 - 1.0)


def test_several_neighbours_average_their_outcomes():
    t = np.array([1, 1, 0, 0, 0])
    propensity = np.array([0.50, 0.52, 0.49, 0.53, 0.05])
    y = np.array([4.0, 6.0, 1.0, 3.0, -50.0])
    att = propensity_score_matching(
        None, t, y, estimand="att", n_neighbors=2, propensity=propensity
    )
    assert att.value == pytest.approx(5.0 - 2.0)


def test_more_neighbours_give_a_tighter_estimate():
    one, five = [], []
    for seed in range(100):
        data = simulate_confounded(n=1_000, ate=1.0, confounding=0.5, seed=seed)
        one.append(propensity_score_matching(data.X, data.t, data.y).value)
        five.append(propensity_score_matching(data.X, data.t, data.y, n_neighbors=5).value)
    assert np.std(five) < np.std(one)
    assert abs(np.mean(five) - 1.0) < 0.05


def test_is_noisier_than_the_doubly_robust_estimate():
    # Matching throws away the outcome model that happens to be right here.
    data = simulate_confounded(n=5_000, ate=1.0, confounding=1.0, seed=3)
    matched = propensity_score_matching(data.X, data.t, data.y)
    assert matched.se > aipw(data.X, data.t, data.y).se


def test_nothing_is_dropped_without_a_caliper():
    data = simulate_confounded(n=2_000, confounding=2.5, seed=1)
    estimate = propensity_score_matching(data.X, data.t, data.y)
    assert estimate.n_dropped == 0
    assert estimate.n_matched == estimate.n == 2_000


def test_caliper_drops_poor_matches_and_steadies_the_estimate():
    # With poor overlap the most extreme units have no real counterpart, and
    # their forced matches pull the estimate off and make it jumpy.
    loose, tight, dropped = [], [], []
    for seed in range(50):
        data = simulate_confounded(n=2_000, ate=1.0, confounding=2.5, seed=seed)
        loose.append(propensity_score_matching(data.X, data.t, data.y).value)
        strict = propensity_score_matching(data.X, data.t, data.y, caliper=0.1)
        tight.append(strict.value)
        dropped.append(strict.n_dropped)
        assert strict.n_matched + strict.n_dropped == 2_000
    assert min(dropped) > 0
    assert np.std(tight) < 0.75 * np.std(loose)
    assert abs(np.mean(tight) - 1.0) < abs(np.mean(loose) - 1.0)
    assert abs(np.mean(tight) - 1.0) < 0.05


def test_a_tighter_caliper_drops_more_units():
    data = simulate_confounded(n=5_000, confounding=2.0, seed=4)
    wide = propensity_score_matching(data.X, data.t, data.y, caliper=0.2)
    narrow = propensity_score_matching(data.X, data.t, data.y, caliper=0.01)
    assert 0 < wide.n_dropped < narrow.n_dropped


def test_exact_in_an_experiment_with_no_noise():
    data = simulate_confounded(n=500, ate=3.0, confounding=0.0, noise=0.0, seed=6)
    flat = np.zeros(500)
    estimate = propensity_score_matching(
        None, data.t, 3.0 * data.t + flat, propensity=data.propensity
    )
    assert estimate.value == pytest.approx(3.0)
    assert estimate.se == pytest.approx(0.0, abs=1e-12)


def test_accepts_a_single_covariate_as_a_vector():
    data = simulate_confounded(n=1_000, n_covariates=1, seed=7)
    estimate = propensity_score_matching(data.X[:, 0], data.t, data.y)
    assert abs(estimate.value - data.true_ate) < 0.3


def test_rejects_bad_input():
    data = simulate_confounded(n=100, seed=12)
    with pytest.raises(ValueError):
        propensity_score_matching(data.X[:50], data.t, data.y)
    with pytest.raises(ValueError):
        propensity_score_matching(None, data.t, data.y)
    with pytest.raises(ValueError):
        propensity_score_matching(data.X, data.t, data.y, estimand="atc")
    with pytest.raises(ValueError):
        propensity_score_matching(data.X, data.t, data.y, n_neighbors=0)
    with pytest.raises(ValueError):
        propensity_score_matching(data.X, data.t, data.y, caliper=0.0)
    with pytest.raises(ValueError):
        propensity_score_matching(data.X, data.t, data.y, propensity=np.ones(100))
    with pytest.raises(ValueError):
        propensity_score_matching(data.X, data.t, data.y, propensity=data.propensity[:50])


def test_rejects_more_neighbours_than_a_group_has():
    t = np.array([1, 1, 1, 0, 0])
    propensity = np.full(5, 0.5)
    y = np.arange(5.0)
    with pytest.raises(ValueError):
        propensity_score_matching(None, t, y, n_neighbors=3, propensity=propensity)


def test_rejects_a_caliper_that_leaves_nothing():
    t = np.array([1, 1, 0, 0])
    propensity = np.array([0.9, 0.8, 0.2, 0.1])
    y = np.arange(4.0)
    with pytest.raises(ValueError):
        propensity_score_matching(None, t, y, caliper=0.01, propensity=propensity)
