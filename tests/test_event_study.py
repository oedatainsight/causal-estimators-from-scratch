import math

import numpy as np
import pytest

from causal_estimators import difference_in_differences, event_study, simulate_panel
from causal_estimators.did import chi_square_sf


@pytest.mark.parametrize(
    "x,df",
    [
        (3.841458820694124, 1),
        (5.991464547107979, 2),
        (7.814727903251178, 3),
        (9.487729036781154, 4),
        (11.070497693516351, 5),
    ],
)
def test_chi_square_sf_matches_the_5_percent_critical_values(x, df):
    assert chi_square_sf(x, df) == pytest.approx(0.05, abs=1e-9)


def test_chi_square_sf_simple_cases():
    assert chi_square_sf(0.0, 3) == 1.0
    assert chi_square_sf(2.0, 2) == pytest.approx(math.exp(-1.0))
    assert chi_square_sf(1.0, 1) == pytest.approx(math.erfc(math.sqrt(0.5)))
    with pytest.raises(ValueError):
        chi_square_sf(1.0, 0)


def test_reports_every_period_but_the_reference():
    data = simulate_panel(n_units=200, n_periods=6, treatment_start=3, seed=0)
    study = event_study(data.y, data.group, data.treatment_start)
    assert study.reference == 2
    assert list(study.periods) == [0, 1, 3, 4, 5]
    assert list(study.pre) == [True, True, False, False, False]
    assert study.pretrend_df == 2


def test_post_period_gaps_recover_the_effect():
    data = simulate_panel(n_units=20_000, att=1.0, selection=1.5, seed=1)
    study = event_study(data.y, data.group, data.treatment_start)
    assert np.all(np.abs(study.values[~study.pre] - data.true_att) < 0.06)
    assert np.all(np.abs(study.values[study.pre]) < 0.06)


def test_diverging_trends_show_up_before_treatment():
    # The gap moves by trend_gap each period, so the leads sit at
    # trend_gap * (period - reference).
    gap = 0.1
    data = simulate_panel(n_units=20_000, trend_gap=gap, seed=2)
    study = event_study(data.y, data.group, data.treatment_start)
    expected = gap * (study.periods[study.pre] - study.reference)
    assert np.all(np.abs(study.values[study.pre] - expected) < 0.06)
    assert study.pretrend_p_value < 0.001


def test_pretrend_test_holds_its_size_under_parallel_trends():
    runs = 400
    rejections = 0
    for seed in range(runs):
        data = simulate_panel(n_units=200, selection=1.0, seed=seed)
        rejections += event_study(data.y, data.group, data.treatment_start).pretrend_p_value < 0.05
    assert 0.02 <= rejections / runs <= 0.09


def rejection_rate(n_units, trend_gap, runs=100):
    rejections = 0
    for seed in range(runs):
        data = simulate_panel(n_units=n_units, trend_gap=trend_gap, seed=seed)
        rejections += event_study(data.y, data.group, data.treatment_start).pretrend_p_value < 0.05
    return rejections / runs


def test_pretrend_test_often_misses_a_drift_that_matters():
    # A drift of 0.1 a period biases the six-period estimate by 0.3, a third
    # of the effect, yet with 1,000 units the test catches it about half the time.
    assert 0.3 <= rejection_rate(1_000, 0.1) <= 0.75


def test_pretrend_test_catches_the_same_drift_with_more_units():
    assert rejection_rate(5_000, 0.1) > 0.95


def test_gaps_average_to_the_difference_in_differences():
    # The estimate is the mean post gap minus the mean pre gap, where the
    # reference period's gap is zero by construction.
    data = simulate_panel(n_units=300, n_periods=7, treatment_start=4, seed=3)
    study = event_study(data.y, data.group, data.treatment_start)
    did = difference_in_differences(data.y, data.group, data.treatment_start)
    implied = study.values[~study.pre].mean() - study.values[study.pre].sum() / data.treatment_start
    assert did.value == pytest.approx(implied)


def test_intervals_cover_the_post_period_effect():
    hits = 0
    runs = 300
    for seed in range(runs):
        data = simulate_panel(n_units=200, seed=seed)
        low, high = event_study(data.y, data.group, data.treatment_start).ci
        hits += low[-1] <= data.true_att <= high[-1]
    assert 0.92 <= hits / runs <= 0.98


def test_one_pre_period_leaves_nothing_to_test():
    data = simulate_panel(n_units=100, n_periods=4, treatment_start=1, seed=4)
    study = event_study(data.y, data.group, data.treatment_start)
    assert study.pretrend_df == 0
    assert math.isnan(study.pretrend_p_value)
    assert "needs two or more pre periods" in str(study)


def test_prints_a_table_with_the_reference_row():
    data = simulate_panel(n_units=100, seed=5)
    text = str(event_study(data.y, data.group, data.treatment_start))
    lines = text.splitlines()
    assert lines[0].split() == ["period", "event", "gap", "se"]
    assert "(reference)" in lines[3]
    assert lines[3].split()[:2] == ["2", "-1"]
    assert lines[-1].startswith("pre-trend test: chi2 =")


def test_rejects_bad_inputs():
    data = simulate_panel(n_units=20, n_periods=4, seed=6)
    with pytest.raises(ValueError):
        event_study(data.y, data.group, 0)
    with pytest.raises(ValueError):
        event_study(data.y, data.group[:5], data.treatment_start)
    with pytest.raises(ValueError):
        event_study(data.y, np.full(20, 2), data.treatment_start)
