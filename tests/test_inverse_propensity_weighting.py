import numpy as np
import pytest

from causal_estimators import (
    difference_in_means,
    inverse_propensity_weighting,
    simulate_confounded,
)

KINDS = ["hajek", "horvitz-thompson"]


@pytest.mark.parametrize("kind", KINDS)
def test_recovers_the_effect_under_confounding(kind):
    data = simulate_confounded(n=20_000, ate=1.0, confounding=1.0, seed=2)
    estimate = inverse_propensity_weighting(data.X, data.t, data.y, kind=kind)
    assert abs(estimate.value - data.true_ate) < 0.1
    assert estimate.covers(data.true_ate)


@pytest.mark.parametrize("kind", KINDS)
def test_beats_the_naive_comparison_under_confounding(kind):
    data = simulate_confounded(n=20_000, ate=1.0, confounding=1.0, seed=2)
    naive = difference_in_means(data.t, data.y)
    weighted = inverse_propensity_weighting(data.X, data.t, data.y, kind=kind)
    assert abs(weighted.value - data.true_ate) < abs(naive.value - data.true_ate) / 5


@pytest.mark.parametrize("kind", KINDS)
def test_interval_covers_the_truth_about_95_percent_of_the_time(kind):
    hits = 0
    runs = 400
    for seed in range(runs):
        data = simulate_confounded(n=1_000, ate=1.0, confounding=0.5, seed=seed)
        estimate = inverse_propensity_weighting(data.X, data.t, data.y, kind=kind)
        hits += estimate.covers(data.true_ate)
    assert 0.92 <= hits / runs <= 0.98


@pytest.mark.parametrize("kind", KINDS)
def test_interval_covers_with_the_true_propensity(kind):
    hits = 0
    runs = 400
    for seed in range(runs):
        data = simulate_confounded(n=1_000, ate=1.0, confounding=0.5, seed=seed)
        estimate = inverse_propensity_weighting(
            None, data.t, data.y, kind=kind, propensity=data.propensity
        )
        hits += estimate.covers(data.true_ate)
    assert 0.92 <= hits / runs <= 0.98


def test_estimated_propensity_is_more_precise_than_the_true_one():
    # A well-known oddity: fitting the propensity also corrects for chance
    # imbalance in this particular sample, so it beats knowing the truth.
    fitted, known = [], []
    for seed in range(200):
        data = simulate_confounded(n=1_000, ate=1.0, confounding=0.5, seed=seed)
        fitted.append(inverse_propensity_weighting(data.X, data.t, data.y).value)
        known.append(
            inverse_propensity_weighting(
                None, data.t, data.y, propensity=data.propensity
            ).value
        )
    assert np.std(fitted) < 0.8 * np.std(known)


def test_matches_a_hand_worked_example():
    t = np.array([1, 1, 0, 0])
    y = np.array([4.0, 2.0, 1.0, 3.0])
    e = np.array([0.5, 0.25, 0.5, 0.25])
    # Treated weights 2 and 4; control weights 2 and 4/3.
    ht = inverse_propensity_weighting(None, t, y, kind="horvitz-thompson", propensity=e)
    assert ht.value == pytest.approx((8 + 8) / 4 - (2 + 4) / 4)
    hajek = inverse_propensity_weighting(None, t, y, kind="hajek", propensity=e)
    assert hajek.value == pytest.approx(16 / 6 - 6 / (2 + 4 / 3))


def test_only_hajek_ignores_a_constant_added_to_every_outcome():
    data = simulate_confounded(n=2_000, confounding=1.0, seed=9)
    shift = 100.0

    def gap(kind):
        before = inverse_propensity_weighting(data.X, data.t, data.y, kind=kind)
        after = inverse_propensity_weighting(data.X, data.t, data.y + shift, kind=kind)
        return abs(after.value - before.value)

    assert gap("hajek") < 1e-8
    assert gap("horvitz-thompson") > 0.1


def test_equals_difference_in_means_when_everyone_has_the_same_propensity():
    data = simulate_confounded(n=500, confounding=0.0, seed=10)
    naive = difference_in_means(data.t, data.y)
    hajek = inverse_propensity_weighting(None, data.t, data.y, propensity=data.propensity)
    assert hajek.value == pytest.approx(naive.value)


def test_accepts_a_single_covariate_as_a_vector():
    data = simulate_confounded(n=2_000, n_covariates=1, seed=11)
    estimate = inverse_propensity_weighting(data.X[:, 0], data.t, data.y)
    assert abs(estimate.value - data.true_ate) < 0.3


def test_rejects_bad_input():
    data = simulate_confounded(n=100, seed=12)
    with pytest.raises(ValueError):
        inverse_propensity_weighting(data.X, data.t, data.y, kind="other")
    with pytest.raises(ValueError):
        inverse_propensity_weighting(data.X[:50], data.t, data.y)
    with pytest.raises(ValueError):
        inverse_propensity_weighting(None, data.t, data.y)
    with pytest.raises(ValueError):
        inverse_propensity_weighting(None, data.t, data.y, propensity=data.propensity[:50])
    with pytest.raises(ValueError):
        inverse_propensity_weighting(None, data.t, data.y, propensity=np.ones(100))
