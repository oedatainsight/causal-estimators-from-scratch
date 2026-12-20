from functools import lru_cache

import numpy as np
import pytest

from causal_estimators import (
    regression_adjustment,
    s_learner,
    simulate_confounded,
    simulate_heterogeneous,
    t_learner,
)

LEARNERS = {
    "t": t_learner,
    "s": lambda X, t, y: s_learner(X, t, y, modifiers=[0]),
}


@lru_cache(maxsize=None)
def repeated_fits(runs=400, n=500):
    """Both learners and the constant-effect S-learner on the same studies."""
    fits = {"t": [], "s": [], "constant": []}
    for seed in range(runs):
        data = simulate_heterogeneous(n=n, seed=seed)
        for name, learner in LEARNERS.items():
            fits[name].append(learner(data.X, data.t, data.y))
        fits["constant"].append(s_learner(data.X, data.t, data.y))
    return fits


@pytest.mark.parametrize("name", LEARNERS)
def test_recovers_how_the_effect_varies(name):
    data = simulate_heterogeneous(n=50_000, ate=1.0, modification=1.0, seed=1)
    model = LEARNERS[name](data.X, data.t, data.y)
    assert np.allclose(model.coef, [1.0, 1.0, 0.0, 0.0], atol=0.06)
    assert np.sqrt(np.mean((model.predict(data.X) - data.effect) ** 2)) < 0.06


@pytest.mark.parametrize("name", LEARNERS)
def test_exact_on_noiseless_data(name):
    data = simulate_heterogeneous(n=200, ate=2.0, modification=-0.5, noise=0.0, seed=2)
    model = LEARNERS[name](data.X, data.t, data.y)
    assert np.allclose(model.predict(data.X), data.effect)


@pytest.mark.parametrize("name", LEARNERS)
def test_intervals_at_a_point_cover_about_95_percent_of_the_time(name):
    points = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.5, 0.5, -0.5]])
    truth = 1.0 + points[:, 0]
    hits = []
    for model in repeated_fits()[name]:
        low, high = model.interval(points)
        hits.append((low <= truth) & (truth <= high))
    coverage = np.mean(hits, axis=0)
    assert ((coverage >= 0.91) & (coverage <= 0.98)).all()


@pytest.mark.parametrize("name", LEARNERS)
def test_average_effect_interval_covers_about_95_percent_of_the_time(name):
    coverage = np.mean([model.ate.covers(1.0) for model in repeated_fits()[name]])
    assert 0.92 <= coverage <= 0.98


def test_s_learner_without_modifiers_is_regression_adjustment():
    data = simulate_heterogeneous(n=2_000, seed=3)
    model = s_learner(data.X, data.t, data.y)
    plain = regression_adjustment(data.X, data.t, data.y)
    assert model.ate.value == pytest.approx(plain.value)
    assert model.ate.se == pytest.approx(plain.se)
    assert np.ptp(model.predict(data.X)) == 0.0


def test_assuming_a_constant_effect_also_gets_the_average_wrong():
    # It weights effects by overlap, and the treated minority sits where the
    # effect is larger. More data does not help.
    data = simulate_heterogeneous(n=200_000, seed=4)
    constant = s_learner(data.X, data.t, data.y).ate
    assert constant.value > data.true_ate + 0.15
    assert not constant.covers(data.true_ate)
    assert t_learner(data.X, data.t, data.y).ate.covers(data.true_ate)


def test_s_learner_with_every_modifier_is_the_t_learner():
    data = simulate_heterogeneous(n=500, seed=5)
    single = s_learner(data.X, data.t, data.y, modifiers=[0, 1, 2])
    double = t_learner(data.X, data.t, data.y)
    assert np.allclose(single.coef, double.coef)


def test_naming_the_modifier_is_more_precise_than_two_models():
    fits = repeated_fits()
    point = np.array([[1.0, 1.0, 1.0]])
    spread = {
        name: np.std([model.predict(point)[0] for model in fits[name]]) for name in LEARNERS
    }
    assert spread["s"] < 0.9 * spread["t"]


def test_leaving_out_the_real_modifier_hides_it():
    data = simulate_heterogeneous(n=20_000, seed=6)
    model = s_learner(data.X, data.t, data.y, modifiers=[1])
    assert model.coef[1] == 0.0
    assert model.covariance[1, 1] == 0.0


def test_no_variation_is_reported_when_there_is_none():
    runs = 300
    false_alarms = 0
    for seed in range(runs):
        data = simulate_confounded(n=500, seed=seed)
        model = t_learner(data.X, data.t, data.y)
        false_alarms += abs(model.coef[1]) > 1.96 * np.sqrt(model.covariance[1, 1])
    assert false_alarms / runs < 0.09


def test_accepts_a_single_covariate_as_a_vector():
    data = simulate_heterogeneous(n=5_000, n_covariates=1, seed=7)
    model = t_learner(data.X[:, 0], data.t, data.y)
    assert np.allclose(model.predict([0.0, 1.0]), [1.0, 2.0], atol=0.25)


def test_rejects_bad_input():
    data = simulate_heterogeneous(n=100, seed=8)
    with pytest.raises(ValueError, match="one row per unit"):
        t_learner(data.X[:50], data.t, data.y)
    with pytest.raises(ValueError, match="collinear"):
        t_learner(np.column_stack([data.X, data.X[:, 0]]), data.t, data.y)
    for modifiers in ([3], [-1], [0, 0]):
        with pytest.raises(ValueError, match="modifiers"):
            s_learner(data.X, data.t, data.y, modifiers=modifiers)
    with pytest.raises(ValueError, match="same columns"):
        t_learner(data.X, data.t, data.y).predict(data.X[:, :2])


def test_simulator_knows_each_units_effect():
    treated = simulate_heterogeneous(n=100_000, ate=1.0, modification=0.5, seed=9)
    assert treated.effect.mean() == pytest.approx(treated.true_ate, abs=0.01)
    assert np.allclose(treated.effect, 1.0 + 0.5 * treated.X[:, 0])
    assert treated.t.mean() < 0.4


def test_simulator_without_modification_is_the_plain_one():
    plain = simulate_confounded(n=300, seed=10)
    flat = simulate_heterogeneous(n=300, modification=0.0, treatment_offset=0.0, seed=10)
    assert np.array_equal(flat.t, plain.t)
    assert np.allclose(flat.y, plain.y)


@pytest.mark.parametrize("kwargs", [{"n": 1}, {"n_covariates": 0}, {"noise": -1.0}])
def test_simulator_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        simulate_heterogeneous(**kwargs)
