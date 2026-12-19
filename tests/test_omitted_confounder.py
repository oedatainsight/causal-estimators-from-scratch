import numpy as np
import pytest

from causal_estimators import (
    omitted_confounder_bound,
    partial_r2,
    regression_adjustment,
    simulate_confounded,
)


def hide_first_covariate(data):
    """Bound computed without covariate 0, and that covariate's true strength."""
    hidden, measured = data.X[:, 0], data.X[:, 1:]
    bound = omitted_confounder_bound(measured, data.t, data.y)
    r2_treatment = partial_r2(data.t, hidden, measured)
    r2_outcome = partial_r2(data.y, hidden, np.column_stack([data.t, measured]))
    return bound, r2_treatment, r2_outcome


def test_estimate_matches_regression_adjustment():
    data = simulate_confounded(n=1_000, seed=1)
    bound = omitted_confounder_bound(data.X, data.t, data.y)
    adjusted = regression_adjustment(data.X, data.t, data.y)
    assert bound.estimate.value == pytest.approx(adjusted.value)
    # The noise is homoskedastic here, so the two standard errors agree.
    assert bound.estimate.se == pytest.approx(adjusted.se, rel=0.1)


@pytest.mark.parametrize("seed", range(5))
def test_bias_formula_is_exact_for_one_omitted_confounder(seed):
    data = simulate_confounded(n=300, seed=seed)
    bound, r2_treatment, r2_outcome = hide_first_covariate(data)
    full = omitted_confounder_bound(data.X, data.t, data.y).estimate
    moved = bound.estimate.value - full.value
    assert moved > 0
    assert bound.max_bias(r2_treatment, r2_outcome) == pytest.approx(moved)
    worst = bound.worst_case(r2_treatment, r2_outcome)
    assert worst.value == pytest.approx(full.value)
    assert worst.se == pytest.approx(full.se)


def test_recovers_the_truth_once_the_hidden_strength_is_known():
    # The README example.
    data = simulate_confounded(n=20_000, ate=1.0, confounding=1.0, seed=2)
    bound, r2_treatment, r2_outcome = hide_first_covariate(data)
    assert not bound.estimate.covers(data.true_ate)
    assert bound.worst_case(r2_treatment, r2_outcome).covers(data.true_ate)


def test_several_omitted_confounders_stay_inside_the_bound():
    for seed in range(20):
        data = simulate_confounded(n=500, n_covariates=4, seed=seed)
        measured, hidden = data.X[:, 2:], data.X[:, :2]
        bound = omitted_confounder_bound(measured, data.t, data.y)
        full = omitted_confounder_bound(data.X, data.t, data.y).estimate

        def joint_r2(target, given):
            short = np.column_stack([np.ones(target.size), given])
            long = np.column_stack([short, hidden])
            rss = [
                np.sum((target - d @ np.linalg.lstsq(d, target, rcond=None)[0]) ** 2)
                for d in (short, long)
            ]
            return 1 - rss[1] / rss[0]

        limit = bound.max_bias(
            joint_r2(data.t.astype(float), measured),
            joint_r2(data.y, np.column_stack([data.t, measured])),
        )
        assert abs(bound.estimate.value - full.value) <= limit + 1e-12


@pytest.mark.parametrize("ate", [1.0, -2.5])
def test_robustness_value_is_where_the_estimate_reaches_zero(ate):
    data = simulate_confounded(n=1_000, ate=ate, seed=3)
    bound = omitted_confounder_bound(data.X, data.t, data.y)
    rv = bound.robustness_value
    assert 0 < rv < 1
    assert bound.max_bias(rv, rv) == pytest.approx(abs(bound.estimate.value))
    assert bound.worst_case(rv, rv).value == pytest.approx(0.0, abs=1e-9)
    weaker = bound.worst_case(0.9 * rv, 0.9 * rv).value
    stronger = bound.worst_case(min(1.1 * rv, 0.99), min(1.1 * rv, 0.99)).value
    assert np.sign(weaker) == np.sign(ate)
    assert np.sign(stronger) == -np.sign(ate)


def test_robustness_value_does_not_grow_just_because_the_study_did():
    small = simulate_confounded(n=2_000, seed=4)
    large = simulate_confounded(n=100_000, seed=4)
    rv_small = omitted_confounder_bound(small.X, small.t, small.y).robustness_value
    rv_large = omitted_confounder_bound(large.X, large.t, large.y).robustness_value
    assert rv_large == pytest.approx(rv_small, abs=0.05)


def test_a_confounder_tied_to_only_one_side_does_no_harm():
    data = simulate_confounded(n=500, seed=5)
    bound = omitted_confounder_bound(data.X, data.t, data.y)
    assert bound.max_bias(0.0, 0.9) == 0.0
    assert bound.max_bias(0.9, 0.0) == 0.0


def test_covariate_strengths_rank_like_the_simulator_weights():
    # Covariates act on treatment and outcome with weights 1, 0.75 and 0.5.
    data = simulate_confounded(n=50_000, seed=6)
    r2 = omitted_confounder_bound(data.X, data.t, data.y).covariate_r2
    assert r2.shape == (3, 2)
    assert (np.diff(r2, axis=0) < 0).all()


def test_partial_r2_without_covariates_is_the_squared_correlation():
    data = simulate_confounded(n=500, seed=7)
    a, b = data.X[:, 0], data.y
    assert partial_r2(a, b) == pytest.approx(np.corrcoef(a, b)[0, 1] ** 2)
    assert partial_r2(a, b, data.t) == pytest.approx(partial_r2(b, a, data.t))


def test_works_when_nothing_was_measured():
    data = simulate_confounded(n=500, seed=8)
    bound = omitted_confounder_bound(None, data.t, data.y)
    assert bound.covariate_r2.shape == (0, 2)
    raw = data.y[data.t == 1].mean() - data.y[data.t == 0].mean()
    assert bound.estimate.value == pytest.approx(raw)


def test_rejects_bad_inputs():
    data = simulate_confounded(n=100, seed=9)
    bound = omitted_confounder_bound(data.X, data.t, data.y)
    with pytest.raises(ValueError, match="r2_treatment"):
        bound.max_bias(1.0, 0.5)
    with pytest.raises(ValueError, match="r2_outcome"):
        bound.max_bias(0.5, 1.5)
    with pytest.raises(ValueError, match="one row per unit"):
        omitted_confounder_bound(data.X[:50], data.t, data.y)
    with pytest.raises(ValueError, match="determines the treatment"):
        omitted_confounder_bound(data.t, data.t, data.y)
    with pytest.raises(ValueError, match="fits y exactly"):
        omitted_confounder_bound(data.X, data.t, 2.0 * data.t)
    with pytest.raises(ValueError, match="no variation left"):
        partial_r2(data.y, data.X[:, 0], data.X)
