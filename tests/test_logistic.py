import numpy as np
import pytest

from causal_estimators import fit_logistic, sigmoid, simulate_confounded


def _draw(n, coef, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, len(coef) - 1))
    p = sigmoid(coef[0] + X @ np.asarray(coef[1:]))
    return X, rng.binomial(1, p)


def test_recovers_known_coefficients():
    truth = [-0.5, 1.0, -2.0, 0.3]
    X, t = _draw(50_000, truth, seed=0)
    fit = fit_logistic(X, t)
    assert fit.converged
    assert np.allclose(fit.coef, truth, atol=0.06)


def test_score_equations_hold_at_the_solution():
    X, t = _draw(2_000, [0.2, 0.8, -0.4], seed=1)
    fit = fit_logistic(X, t)
    design = np.column_stack([np.ones(len(t)), X])
    score = design.T @ (t - fit.predict_proba(X))
    assert np.allclose(score, 0.0, atol=1e-6)


def test_fitted_probabilities_average_to_the_treated_share():
    # The intercept's score equation says exactly this.
    X, t = _draw(1_000, [-1.0, 0.5], seed=2)
    fit = fit_logistic(X, t)
    assert fit.predict_proba(X).mean() == pytest.approx(t.mean())


def test_a_binary_covariate_reproduces_the_group_rates():
    # Saturated model: the MLE is the observed rate in each group.
    x = np.array([0] * 10 + [1] * 10)
    t = np.array([1] * 2 + [0] * 8 + [1] * 7 + [0] * 3)
    fit = fit_logistic(x, t)
    p = fit.predict_proba(np.array([0, 1]))
    assert p == pytest.approx([0.2, 0.7])
    assert fit.coef[1] == pytest.approx(np.log(0.7 / 0.3) - np.log(0.2 / 0.8))


def test_recovers_the_simulator_propensity():
    data = simulate_confounded(n=20_000, confounding=1.0, seed=3)
    fit = fit_logistic(data.X, data.t)
    assert np.max(np.abs(fit.predict_proba(data.X) - data.propensity)) < 0.05
    assert abs(fit.coef[0]) < 0.06
    assert np.allclose(fit.coef[1:], [1.0, 0.75, 0.5], atol=0.06)


def test_converges_in_a_handful_of_steps():
    X, t = _draw(5_000, [0.0, 1.5, -1.5], seed=4)
    fit = fit_logistic(X, t)
    assert fit.converged
    assert fit.iterations <= 10


def test_warns_on_perfect_separation():
    x = np.linspace(-1.0, 1.0, 40)
    t = (x > 0).astype(int)
    with pytest.warns(RuntimeWarning, match="separated"):
        fit = fit_logistic(x, t, max_iter=25)
    assert not fit.converged
    # The fit still classifies perfectly; it just has no finite optimum.
    assert ((fit.predict_proba(x) > 0.5) == (t == 1)).all()


def test_sigmoid_is_stable_at_the_extremes():
    values = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    assert values == pytest.approx([0.0, 0.5, 1.0])
    assert np.isfinite(values).all()


def test_predict_rejects_the_wrong_number_of_columns():
    X, t = _draw(200, [0.0, 1.0, 1.0], seed=5)
    fit = fit_logistic(X, t)
    with pytest.raises(ValueError):
        fit.predict_proba(X[:, :1])


@pytest.mark.parametrize(
    "X, t",
    [
        (np.zeros((4, 1)), np.array([0, 1, 2, 1])),
        (np.zeros((4, 1)), np.array([1, 1, 1, 1])),
        (np.zeros((4, 1)), np.array([0, 1, 1])),
    ],
)
def test_rejects_bad_input(X, t):
    with pytest.raises(ValueError):
        fit_logistic(X, t)
