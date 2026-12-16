"""Where each estimator breaks when its model has the wrong shape.

Biases are averages over repeated studies, so that a miss is the estimator
aiming at the wrong number and not one unlucky draw.
"""

from functools import lru_cache

import numpy as np
import pytest

from causal_estimators import (
    aipw,
    inverse_propensity_weighting,
    propensity_score_matching,
    regression_adjustment,
    simulate_confounded,
)
from causal_estimators.simulate import simulate_misspecified

ESTIMATORS = {
    "regression": regression_adjustment,
    "ipw": inverse_propensity_weighting,
    "matching": propensity_score_matching,
    "aipw": aipw,
}


@lru_cache(maxsize=None)
def average_bias(outcome_curve, treatment_curve, columns="X"):
    """Mean of (estimate - truth) for every estimator over 40 studies."""
    errors = {name: [] for name in ESTIMATORS}
    for seed in range(40):
        data = simulate_misspecified(
            n=5_000,
            outcome_curve=outcome_curve,
            treatment_curve=treatment_curve,
            seed=seed,
        )
        covariates = getattr(data, columns)
        for name, estimator in ESTIMATORS.items():
            errors[name].append(estimator(covariates, data.t, data.y).value - data.true_ate)
    return {name: float(np.mean(values)) for name, values in errors.items()}


@pytest.mark.parametrize("name", ESTIMATORS)
def test_everything_works_when_both_models_are_right(name):
    assert abs(average_bias(0.0, 0.0)[name]) < 0.04


def test_a_wrong_outcome_model_breaks_only_regression():
    bias = average_bias(3.0, 0.0)
    assert abs(bias["regression"]) > 0.06
    for name in ("ipw", "matching", "aipw"):
        assert abs(bias[name]) < 0.04


def test_a_wrong_propensity_model_breaks_weighting_and_matching():
    bias = average_bias(0.0, 2.5)
    assert abs(bias["ipw"]) > 0.15
    assert abs(bias["matching"]) > 0.08
    for name in ("regression", "aipw"):
        assert abs(bias[name]) < 0.04


@pytest.mark.parametrize("name", ESTIMATORS)
def test_two_wrong_models_break_everything(name):
    assert abs(average_bias(3.0, 2.5)[name]) > 0.1


@pytest.mark.parametrize("name", ESTIMATORS)
def test_the_right_features_repair_every_estimator(name):
    # Same studies as the test above, with the curved term as a covariate.
    assert abs(average_bias(3.0, 2.5, columns="features")[name]) < 0.04


def test_a_wrong_model_gives_a_confident_wrong_interval():
    # More data narrows the interval around the wrong number.
    data = simulate_misspecified(n=50_000, seed=1)
    estimate = aipw(data.X, data.t, data.y)
    assert estimate.se < 0.05
    assert not estimate.covers(data.true_ate)
    assert aipw(data.features, data.t, data.y).covers(data.true_ate)


def test_without_curves_it_is_the_plain_simulator():
    plain = simulate_confounded(n=500, seed=8)
    flat = simulate_misspecified(n=500, outcome_curve=0.0, treatment_curve=0.0, seed=8)
    assert np.allclose(flat.X, plain.X)
    assert np.array_equal(flat.t, plain.t)
    assert np.allclose(flat.y, plain.y)


def test_features_are_the_covariates_plus_the_curve():
    data = simulate_misspecified(n=100, n_covariates=2, seed=0)
    assert data.features.shape == (100, 3)
    assert np.array_equal(data.features[:, :2], data.X)
    assert np.allclose(data.features[:, 2], np.tanh(2.0 * data.X[:, 0]))


def test_outcome_is_linear_in_the_features():
    data = simulate_misspecified(n=200, ate=2.0, noise=0.0, seed=5)
    assert regression_adjustment(data.features, data.t, data.y).value == pytest.approx(2.0)


@pytest.mark.parametrize("kwargs", [{"n": 1}, {"n_covariates": 0}, {"noise": -1.0}])
def test_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        simulate_misspecified(**kwargs)
