import numpy as np
import pytest

from causal_estimators import difference_in_means, simulate_confounded


def test_recovers_the_effect_in_a_randomised_experiment():
    data = simulate_confounded(n=20_000, ate=2.0, confounding=0.0, seed=1)
    estimate = difference_in_means(data.t, data.y)
    assert estimate.covers(data.true_ate)
    assert abs(estimate.value - data.true_ate) < 0.1


def test_interval_covers_the_truth_about_95_percent_of_the_time():
    hits = 0
    runs = 400
    for seed in range(runs):
        data = simulate_confounded(n=500, ate=1.0, confounding=0.0, seed=seed)
        hits += difference_in_means(data.t, data.y).covers(data.true_ate)
    assert 0.92 <= hits / runs <= 0.98


def test_is_biased_upward_when_covariates_confound():
    data = simulate_confounded(n=20_000, ate=1.0, confounding=1.0, seed=2)
    estimate = difference_in_means(data.t, data.y)
    assert estimate.value - data.true_ate > 0.5
    assert not estimate.covers(data.true_ate)


def test_matches_a_hand_worked_example():
    t = np.array([1, 1, 1, 0, 0, 0])
    y = np.array([5.0, 7.0, 9.0, 1.0, 2.0, 3.0])
    estimate = difference_in_means(t, y)
    assert estimate.value == pytest.approx(5.0)
    assert estimate.se == pytest.approx(np.sqrt(4.0 / 3 + 1.0 / 3))


@pytest.mark.parametrize(
    "t, y",
    [
        ([1, 0, 2, 0], [1.0, 2.0, 3.0, 4.0]),
        ([1, 0, 1], [1.0, 2.0]),
        ([1, 0, 0, 0], [1.0, 2.0, 3.0, 4.0]),
    ],
)
def test_rejects_bad_input(t, y):
    with pytest.raises(ValueError):
        difference_in_means(np.array(t), np.array(y))
