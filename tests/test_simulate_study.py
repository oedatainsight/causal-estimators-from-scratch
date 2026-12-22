import numpy as np
import pytest

from causal_estimators import (
    METHODS,
    compare,
    difference_in_differences,
    event_study,
    simulate_study,
    two_stage_least_squares,
    wald_estimate,
)

ADJUSTING = [name for name in METHODS if name != "difference_in_means"]


@pytest.fixture(scope="module")
def study():
    return simulate_study(n=100_000, seed=1)


def test_shapes_and_types():
    data = simulate_study(n=50, n_periods=4, treatment_start=2, n_covariates=2, seed=0)
    assert data.X.shape == (50, 2)
    assert data.y.shape == (50, 4)
    assert data.z.shape == data.t.shape == data.confounder.shape == (50,)
    assert set(np.unique(data.t)) <= {0, 1} and set(np.unique(data.z)) <= {0, 1}
    assert data.treatment_start == 2


def test_same_seed_gives_same_data():
    a, b = simulate_study(n=100, seed=7), simulate_study(n=100, seed=7)
    assert np.array_equal(a.y, b.y) and np.array_equal(a.t, b.t)


def test_encouragement_moves_treatment_and_is_unrelated_to_every_confounder(study):
    on, off = study.z == 1, study.z == 0
    assert study.t[on].mean() - study.t[off].mean() > 0.2
    for column in (*study.X.T, study.confounder):
        assert abs(column[on].mean() - column[off].mean()) < 0.03


def test_adjusting_for_x_agrees_on_the_wrong_answer(study):
    table = compare(study.X, study.t, study.y[:, -1], methods=ADJUSTING)
    assert table.spread < 0.05
    for estimate in table.estimates.values():
        assert estimate.value > study.true_effect + 0.6
        assert not estimate.covers(study.true_effect)


def test_adjusting_for_the_hidden_confounder_as_well_recovers_the_effect(study):
    everything = np.column_stack([study.X, study.confounder])
    table = compare(everything, study.t, study.y[:, -1], methods=ADJUSTING)
    for name, estimate in table.estimates.items():
        assert estimate.value == pytest.approx(study.true_effect, abs=0.05), name


def test_adjusting_for_x_is_enough_when_nothing_is_hidden():
    data = simulate_study(n=100_000, hidden=0.0, seed=2)
    table = compare(data.X, data.t, data.y[:, -1], methods=ADJUSTING)
    for name, estimate in table.estimates.items():
        assert estimate.value == pytest.approx(data.true_effect, abs=0.05), name


def test_the_other_two_designs_recover_the_effect_without_the_confounder(study):
    after = study.y[:, -1]
    did = difference_in_differences(study.y, study.t, study.treatment_start)
    assert did.value == pytest.approx(study.true_effect, abs=0.03)
    assert two_stage_least_squares(study.z, study.t, after, study.X).value == pytest.approx(
        study.true_effect, abs=0.12
    )
    assert wald_estimate(study.z, study.t, after).value == pytest.approx(
        study.true_effect, abs=0.15
    )


def test_did_and_iv_intervals_cover_the_effect_about_as_often_as_they_claim():
    hits = np.zeros(2)
    for seed in range(300):
        data = simulate_study(n=1_000, seed=seed)
        did = difference_in_differences(data.y, data.t, data.treatment_start)
        iv = two_stage_least_squares(data.z, data.t, data.y[:, -1], data.X)
        hits += [did.covers(data.true_effect), iv.covers(data.true_effect)]
    assert (hits / 300 > 0.91).all() and (hits / 300 < 0.985).all()


def test_adjusting_intervals_cover_once_the_hidden_confounder_is_included():
    names = ["regression_adjustment", "ipw_hajek", "aipw", "matching_ate", "t_learner"]
    hits = np.zeros(len(names))
    for seed in range(200):
        data = simulate_study(n=2_000, seed=seed)
        everything = np.column_stack([data.X, data.confounder])
        table = compare(everything, data.t, data.y[:, -1], methods=names)
        hits += [table[name].covers(data.true_effect) for name in names]
    assert (hits / 200 > 0.91).all()


def test_groups_do_not_drift_apart_before_treatment(study):
    gaps = event_study(study.y, study.t, study.treatment_start)
    assert np.abs(gaps.values[gaps.pre]).max() < 0.03
    assert gaps.values[~gaps.pre] == pytest.approx(study.true_effect, abs=0.04)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n": 5},
        {"n_covariates": 0},
        {"n_periods": 1},
        {"treatment_start": 0},
        {"treatment_start": 6},
        {"noise": -1.0},
    ],
)
def test_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        simulate_study(**kwargs)
