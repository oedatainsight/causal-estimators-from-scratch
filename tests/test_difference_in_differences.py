import numpy as np
import pytest

from causal_estimators import (
    difference_in_differences,
    difference_in_means,
    simulate_panel,
)


def test_recovers_the_effect_when_the_groups_start_apart():
    data = simulate_panel(n_units=5_000, att=1.0, selection=1.5, seed=1)
    estimate = difference_in_differences(data.y, data.group, data.treatment_start)
    assert abs(estimate.value - data.true_att) < 0.1
    assert estimate.covers(data.true_att)


def test_a_post_period_comparison_is_biased_by_selection():
    # The README example.
    data = simulate_panel(n_units=5_000, att=1.0, selection=1.5, seed=1)
    last = data.y[:, -1]
    naive = difference_in_means(data.group, last)
    did = difference_in_differences(data.y, data.group, data.treatment_start)
    # The treated have higher fixed levels, which a single period cannot remove.
    assert naive.value - data.true_att > 0.5
    assert abs(did.value - data.true_att) < abs(naive.value - data.true_att) / 5


def test_interval_covers_the_truth_about_95_percent_of_the_time():
    hits = 0
    runs = 400
    for seed in range(runs):
        data = simulate_panel(n_units=200, selection=1.0, seed=seed)
        estimate = difference_in_differences(data.y, data.group, data.treatment_start)
        hits += estimate.covers(data.true_att)
    assert 0.92 <= hits / runs <= 0.98


def test_exact_on_noiseless_data():
    data = simulate_panel(n_units=50, att=2.5, selection=2.0, noise=0.0, seed=3)
    estimate = difference_in_differences(data.y, data.group, data.treatment_start)
    assert estimate.value == pytest.approx(2.5)


@pytest.mark.parametrize("n_periods,start", [(6, 3), (8, 2), (5, 4)])
def test_diverging_trends_bias_it_by_the_predicted_amount(n_periods, start):
    # A gap of d per period shifts the answer by d times the distance between
    # the mean pre period and the mean post period, which is n_periods / 2.
    gap = 0.1
    errors = []
    for seed in range(60):
        data = simulate_panel(
            n_units=400, n_periods=n_periods, treatment_start=start, trend_gap=gap, seed=seed
        )
        estimate = difference_in_differences(data.y, data.group, data.treatment_start)
        errors.append(estimate.value - data.true_att)
    assert np.mean(errors) == pytest.approx(gap * n_periods / 2, abs=0.04)


def test_matches_the_two_way_fixed_effects_regression():
    data = simulate_panel(n_units=60, n_periods=5, treatment_start=2, seed=4)
    n_units, n_periods = data.y.shape
    unit = np.repeat(np.arange(n_units), n_periods)
    period = np.tile(np.arange(n_periods), n_units)
    treated_now = data.group[unit] * (period >= data.treatment_start)
    design = np.column_stack(
        [
            treated_now,
            np.eye(n_units)[unit],
            np.eye(n_periods)[period][:, 1:],
        ]
    )
    coef = np.linalg.lstsq(design, data.y.ravel(), rcond=None)[0]
    estimate = difference_in_differences(data.y, data.group, data.treatment_start)
    assert estimate.value == pytest.approx(coef[0])


def test_counts_units_not_observations():
    data = simulate_panel(n_units=300, n_periods=6, seed=5)
    estimate = difference_in_differences(data.y, data.group, data.treatment_start)
    assert estimate.n == 300
    assert estimate.method == "difference_in_differences"


def test_without_selection_the_groups_start_level():
    data = simulate_panel(n_units=20_000, selection=0.0, seed=6)
    gap = data.unit_effect[data.group == 1].mean() - data.unit_effect[data.group == 0].mean()
    assert abs(gap) < 0.05
    selected = simulate_panel(n_units=20_000, selection=1.5, seed=6)
    gap = (
        selected.unit_effect[selected.group == 1].mean()
        - selected.unit_effect[selected.group == 0].mean()
    )
    assert gap > 0.8


def test_rejects_a_start_with_no_pre_or_no_post_period():
    data = simulate_panel(n_units=20, n_periods=4, seed=7)
    for start in (0, 4):
        with pytest.raises(ValueError):
            difference_in_differences(data.y, data.group, start)


def test_rejects_mismatched_group():
    data = simulate_panel(n_units=20, seed=8)
    with pytest.raises(ValueError):
        difference_in_differences(data.y, data.group[:10], data.treatment_start)
    with pytest.raises(ValueError):
        difference_in_differences(data.y[:, 0], data.group, data.treatment_start)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_units": 3},
        {"n_periods": 1},
        {"treatment_start": 0},
        {"n_periods": 4, "treatment_start": 4},
        {"noise": -1.0},
    ],
)
def test_simulator_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        simulate_panel(**kwargs)
