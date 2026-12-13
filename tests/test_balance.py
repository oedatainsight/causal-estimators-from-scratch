import numpy as np
import pytest

from causal_estimators import (
    balance_table,
    fit_logistic,
    simulate_confounded,
    standardized_mean_differences,
)


def test_matches_a_hand_worked_example():
    t = np.array([1, 1, 0, 0])
    x = np.array([3.0, 5.0, 1.0, 3.0])
    # Means 4 and 2; both group variances are 2, so the pooled sd is sqrt(2).
    assert standardized_mean_differences(x, t) == pytest.approx([2 / np.sqrt(2)])


def test_weights_move_the_means_but_not_the_scale():
    t = np.array([1, 1, 0, 0])
    x = np.array([3.0, 5.0, 1.0, 3.0])
    w = np.array([3.0, 1.0, 1.0, 3.0])
    # Weighted means 3.5 and 2.5, still divided by the unweighted sqrt(2).
    assert standardized_mean_differences(x, t, w) == pytest.approx([1 / np.sqrt(2)])


def test_equal_weights_change_nothing():
    data = simulate_confounded(n=500, seed=0)
    raw = standardized_mean_differences(data.X, data.t)
    weighted = standardized_mean_differences(data.X, data.t, np.full(500, 2.5))
    assert weighted == pytest.approx(raw)


def test_unchanged_by_rescaling_a_covariate():
    data = simulate_confounded(n=500, seed=1)
    raw = standardized_mean_differences(data.X, data.t)
    rescaled = standardized_mean_differences(1000 * data.X + 7, data.t)
    assert rescaled == pytest.approx(raw)


def test_a_constant_covariate_has_no_difference():
    data = simulate_confounded(n=200, seed=2)
    X = np.column_stack([data.X[:, 0], np.ones(200)])
    assert standardized_mean_differences(X, data.t)[1] == 0.0


def test_weighting_balances_covariates_that_confounding_pulled_apart():
    data = simulate_confounded(n=20_000, confounding=1.0, seed=3)
    table = balance_table(data.X, data.t)
    assert (table.before > 0.3).all()
    assert table.max_abs_after < 0.05
    assert table.balanced


def test_an_experiment_is_balanced_before_any_weighting():
    data = simulate_confounded(n=20_000, confounding=0.0, seed=4)
    table = balance_table(data.X, data.t)
    assert table.max_abs_before < 0.05
    assert table.max_abs_after < 0.05


def test_a_wrong_propensity_leaves_the_imbalance_in_place():
    data = simulate_confounded(n=20_000, confounding=1.0, seed=5)
    table = balance_table(data.X, data.t, propensity=np.full(20_000, 0.5))
    assert table.after == pytest.approx(table.before)
    assert not table.balanced


def test_a_propensity_model_missing_a_confounder_leaves_it_unbalanced():
    data = simulate_confounded(n=20_000, confounding=1.0, seed=6)
    partial = fit_logistic(data.X[:, 1:], data.t).predict_proba(data.X[:, 1:])
    table = balance_table(data.X, data.t, propensity=partial)
    assert abs(table.after[0]) > 0.3
    assert np.abs(table.after[1:]).max() < 0.05


def test_table_prints_names_and_flags_what_is_still_unbalanced():
    data = simulate_confounded(n=5_000, confounding=1.0, seed=7)
    table = balance_table(
        data.X, data.t, propensity=np.full(5_000, 0.5), names=["age", "income", "visits"]
    )
    lines = str(table).splitlines()
    assert len(lines) == 5
    assert lines[1].startswith("age") and lines[1].endswith("*")
    good = str(balance_table(data.X, data.t))
    assert not any(line.endswith("*") for line in good.splitlines()[1:-1])


def test_default_names_and_single_covariate():
    data = simulate_confounded(n=2_000, n_covariates=1, seed=8)
    table = balance_table(data.X[:, 0], data.t)
    assert table.names == ("x0",)
    assert table.before.shape == table.after.shape == (1,)


def test_rejects_bad_input():
    data = simulate_confounded(n=100, seed=9)
    with pytest.raises(ValueError):
        standardized_mean_differences(data.X[:50], data.t)
    with pytest.raises(ValueError):
        standardized_mean_differences(data.X, data.t, weights=np.ones(50))
    with pytest.raises(ValueError):
        standardized_mean_differences(data.X, data.t, weights=-np.ones(100))
    with pytest.raises(ValueError):
        standardized_mean_differences(data.X, np.zeros(100, dtype=int))
    with pytest.raises(ValueError):
        balance_table(data.X, data.t, names=["only one"])
    with pytest.raises(ValueError):
        balance_table(data.X, data.t, threshold=0.0)
