import warnings

import numpy as np
import pytest

from causal_estimators import (
    METHODS,
    aipw,
    compare,
    difference_in_means,
    inverse_propensity_weighting,
    propensity_score_matching,
    regression_adjustment,
    simulate_confounded,
    t_learner,
)
from causal_estimators.cli import main, read_csv


@pytest.fixture(scope="module")
def data():
    return simulate_confounded(n=20_000, confounding=1.0, seed=2)


def test_matches_calling_each_estimator_directly(data):
    X, t, y = data.X, data.t, data.y
    table = compare(X, t, y)
    direct = {
        "difference_in_means": difference_in_means(t, y),
        "regression_adjustment": regression_adjustment(X, t, y),
        "ipw_hajek": inverse_propensity_weighting(X, t, y, kind="hajek"),
        "ipw_horvitz_thompson": inverse_propensity_weighting(X, t, y, kind="horvitz-thompson"),
        "aipw": aipw(X, t, y),
        "matching_ate": propensity_score_matching(X, t, y, estimand="ate"),
        "matching_att": propensity_score_matching(X, t, y, estimand="att"),
        "t_learner": t_learner(X, t, y).ate,
    }
    assert [row.name for row in table.rows] == list(METHODS)
    assert set(direct) == set(METHODS)
    for name, estimate in direct.items():
        assert table[name].value == estimate.value
        assert table[name].se == estimate.se


def test_every_adjusting_estimator_covers_the_truth_and_the_naive_one_does_not(data):
    table = compare(data.X, data.t, data.y, truth=data.true_ate)
    assert not table["difference_in_means"].covers(data.true_ate)
    for name in METHODS:
        if name != "difference_in_means":
            assert table[name].covers(data.true_ate), name
    adjusted = compare(data.X, data.t, data.y, methods=[m for m in METHODS if m != "difference_in_means"])
    assert adjusted.spread < 0.05
    assert table.spread > 1.0


def test_poor_overlap_spreads_the_estimates_apart():
    good = simulate_confounded(n=2_000, confounding=0.5, seed=0)
    poor = simulate_confounded(n=2_000, confounding=2.5, seed=0)
    adjusting = [name for name in METHODS if name != "difference_in_means"]
    assert compare(poor.X, poor.t, poor.y, methods=adjusting).spread > 3 * compare(
        good.X, good.t, good.y, methods=adjusting
    ).spread


def test_an_estimator_that_cannot_run_gets_a_row_saying_why():
    data = simulate_confounded(n=400, confounding=0.0, seed=0)
    t = np.zeros(400, dtype=int)
    t[:3] = 1
    table = compare(data.X, t, data.y)
    failed = {row.name for row in table.rows if row.estimate is None}
    assert {"aipw", "t_learner"} <= failed
    assert "difference_in_means" not in failed
    assert "more units than regression coefficients" in str(table)
    with pytest.raises(KeyError, match="aipw failed"):
        table["aipw"]
    assert "aipw" not in table.estimates


def test_methods_picks_and_orders_the_rows(data):
    table = compare(data.X, data.t, data.y, methods=["aipw", "difference_in_means"])
    assert [row.name for row in table.rows] == ["aipw", "difference_in_means"]
    with pytest.raises(ValueError, match="unknown methods"):
        compare(data.X, data.t, data.y, methods=["lasso"])
    with pytest.raises(ValueError, match="at least one"):
        compare(data.X, data.t, data.y, methods=[])


def test_bad_inputs_are_rejected_before_any_estimator_runs(data):
    with pytest.raises(ValueError, match="only 0 and 1"):
        compare(data.X, data.t * 2, data.y)
    with pytest.raises(ValueError, match="one row per unit"):
        compare(data.X[:-1], data.t, data.y)


def test_printed_table(data):
    text = str(compare(data.X, data.t, data.y, truth=1.0))
    lines = text.splitlines()
    assert lines[0].split()[:4] == ["method", "target", "estimate", "se"]
    assert lines[0].endswith("covers")
    assert len(lines) == 1 + len(METHODS) + 1
    assert lines[1].startswith("difference in means") and lines[1].endswith("no")
    assert all(line.endswith("yes") for line in lines[2:-1])
    assert lines[-1] == "20000 units; true effect 1"
    assert "covers" not in str(compare(data.X, data.t, data.y))


def test_warnings_are_recorded_on_the_row_not_printed():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    t = (x > 0).astype(int)  # x separates the groups perfectly
    y = x + t + rng.normal(size=200)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning that escapes fails the test
        with np.errstate(all="ignore"):
            table = compare(x, t, y, methods=["difference_in_means", "ipw_hajek"])
    naive, ipw = table.rows
    assert naive.estimate is not None and naive.warnings == ()
    assert ipw.estimate is None
    assert "strictly between 0 and 1" in ipw.error
    assert any("separated" in message for message in ipw.warnings)
    text = str(table).splitlines()
    assert text[2].endswith("  !")
    assert text[-1].startswith("! IPW (Hajek) (ATE): ") and "separated" in text[-1]


def write_csv(path, data, header=("t", "spend", "age", "income", "visits")):
    rows = np.column_stack([data.t, data.y, data.X])
    lines = [",".join(header)] + [",".join(f"{v:.17g}" for v in row) for row in rows]
    path.write_text("\n".join(lines) + "\n")


def test_read_csv_round_trip(tmp_path, data):
    path = tmp_path / "study.csv"
    write_csv(path, data)
    X, t, y, names = read_csv(str(path), "t", "spend")
    assert names == ["age", "income", "visits"]
    np.testing.assert_array_equal(X, data.X)
    np.testing.assert_array_equal(t, data.t)
    np.testing.assert_array_equal(y, data.y)
    X, _, _, names = read_csv(str(path), "t", "spend", covariates=["visits", "age"])
    assert names == ["visits", "age"]
    np.testing.assert_array_equal(X, data.X[:, [2, 0]])


def test_read_csv_says_what_is_wrong(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("t,y,x\n1,2.0,0.5\n0,abc,0.1\n")
    with pytest.raises(ValueError, match="line 3, column y: 'abc' is not a number"):
        read_csv(str(path), "t", "y")
    with pytest.raises(ValueError, match="no column named outcome"):
        read_csv(str(path), "t", "outcome")
    path.write_text("t,y\n1,2.0\n0,1.0\n")
    with pytest.raises(ValueError, match="at least one covariate"):
        read_csv(str(path), "t", "y")
    path.write_text("t,y,x\n1,2.0\n")
    with pytest.raises(ValueError, match="line 2 has 2 values, expected 3"):
        read_csv(str(path), "t", "y")


def test_command_on_a_csv_file_prints_the_same_table(tmp_path, capsys, data):
    path = tmp_path / "study.csv"
    write_csv(path, data)
    assert main(["compare", str(path), "--treatment", "t", "--outcome", "spend", "--truth", "1"]) == 0
    printed = capsys.readouterr().out
    assert printed == str(compare(data.X, data.t, data.y, truth=1.0)) + "\n"


def test_command_on_simulated_data(capsys):
    assert main(["compare", "--simulate", "--n", "3000", "--seed", "4", "--methods", "aipw"]) == 0
    printed = capsys.readouterr().out
    data = simulate_confounded(n=3_000, seed=4)
    assert printed == str(compare(data.X, data.t, data.y, methods=["aipw"], truth=1.0)) + "\n"


def test_command_reports_errors_without_a_traceback(tmp_path, capsys):
    assert main(["compare", str(tmp_path / "missing.csv"), "--treatment", "t", "--outcome", "y"]) == 1
    assert "error" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["compare", "--treatment", "t"])
    with pytest.raises(SystemExit):
        main(["compare", "--simulate", "--methods", "lasso"])
