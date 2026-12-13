import numpy as np
import pytest

from causal_estimators import (
    effective_sample_size,
    inverse_propensity_weighting,
    ipw_weights,
    overlap_summary,
    propensity_histogram,
    simulate_confounded,
    trim_mask,
)


def test_weights_are_the_inverse_probability_of_the_group_each_unit_is_in():
    t = np.array([1, 1, 0, 0])
    e = np.array([0.5, 0.25, 0.5, 0.25])
    assert ipw_weights(t, e) == pytest.approx([2.0, 4.0, 2.0, 4 / 3])


def test_effective_sample_size_of_equal_weights_is_the_sample_size():
    assert effective_sample_size(np.full(50, 3.0)) == pytest.approx(50.0)


def test_effective_sample_size_matches_a_hand_worked_example():
    # (1 + 1 + 2)^2 / (1 + 1 + 4)
    assert effective_sample_size(np.array([1.0, 1.0, 2.0])) == pytest.approx(16 / 6)


def test_effective_sample_size_falls_to_one_when_a_single_weight_dominates():
    weights = np.array([1e9, 1.0, 1.0, 1.0])
    assert effective_sample_size(weights) == pytest.approx(1.0, abs=1e-6)


def test_effective_sample_size_ignores_the_scale_of_the_weights():
    weights = np.random.default_rng(0).uniform(1, 5, size=100)
    assert effective_sample_size(10 * weights) == pytest.approx(effective_sample_size(weights))


def test_stronger_confounding_leaves_fewer_effective_units():
    shares = []
    for confounding in (0.0, 0.5, 1.0, 2.0):
        data = simulate_confounded(n=5_000, confounding=confounding, seed=4)
        summary = overlap_summary(data.t, data.propensity)
        shares.append(
            (summary.ess_treated + summary.ess_control)
            / (summary.n_treated + summary.n_control)
        )
    assert shares[0] == pytest.approx(1.0)
    assert shares == sorted(shares, reverse=True)
    assert shares[-1] < 0.3


def test_histogram_counts_every_unit_once():
    data = simulate_confounded(n=3_000, confounding=1.0, seed=5)
    hist = propensity_histogram(data.t, data.propensity, bins=20)
    assert hist.edges.shape == (21,)
    assert hist.treated.sum() == data.t.sum()
    assert hist.control.sum() == (1 - data.t).sum()


def test_histogram_shows_the_groups_pulled_apart_by_confounding():
    data = simulate_confounded(n=5_000, confounding=1.5, seed=6)
    hist = propensity_histogram(data.t, data.propensity)
    # Treated units pile up at high propensities, controls at low ones.
    assert hist.treated[-1] > 5 * hist.control[-1]
    assert hist.control[0] > 5 * hist.treated[0]


def test_histogram_of_an_experiment_is_a_single_bin():
    data = simulate_confounded(n=400, confounding=0.0, seed=7)
    hist = propensity_histogram(data.t, data.propensity, bins=4)
    occupied = (hist.treated + hist.control) > 0
    assert occupied.sum() == 1


def test_histogram_prints_one_row_per_bin():
    data = simulate_confounded(n=500, confounding=1.0, seed=8)
    text = str(propensity_histogram(data.t, data.propensity, bins=5))
    lines = text.splitlines()
    assert len(lines) == 6
    assert lines[1].startswith("0.00-0.20")
    assert "#" in text


def test_trim_mask_keeps_only_the_middle():
    e = np.array([0.02, 0.1, 0.5, 0.9, 0.97])
    assert trim_mask(e).tolist() == [False, True, True, True, False]
    assert trim_mask(e, low=0.0, high=1.0).all()


def test_summary_reports_the_share_a_trim_would_drop():
    data = simulate_confounded(n=4_000, confounding=1.5, seed=9)
    summary = overlap_summary(data.t, data.propensity, low=0.05, high=0.95)
    kept = trim_mask(data.propensity, 0.05, 0.95)
    assert summary.share_trimmed == pytest.approx(1 - kept.mean())
    assert 0 < summary.share_trimmed < 1
    assert summary.propensity_range_treated[1] > summary.propensity_range_control[0]
    assert 0 < summary.max_weight_share < 1


def test_trimming_steadies_the_weighted_estimate_when_overlap_is_poor():
    # The simulator's effect is the same for every unit, so the trimmed
    # sample has the same true effect and the two spreads are comparable.
    full, trimmed = [], []
    for seed in range(150):
        data = simulate_confounded(n=1_000, ate=1.0, confounding=2.0, seed=seed)
        full.append(
            inverse_propensity_weighting(
                None, data.t, data.y, propensity=data.propensity
            ).value
        )
        keep = trim_mask(data.propensity)
        trimmed.append(
            inverse_propensity_weighting(
                None, data.t[keep], data.y[keep], propensity=data.propensity[keep]
            ).value
        )
    assert np.std(trimmed) < 0.5 * np.std(full)
    assert abs(np.mean(trimmed) - 1.0) < 0.05


def test_rejects_bad_input():
    t = np.array([1, 0, 1, 0])
    e = np.array([0.2, 0.4, 0.6, 0.8])
    with pytest.raises(ValueError):
        ipw_weights(t, e[:3])
    with pytest.raises(ValueError):
        ipw_weights(np.array([1, 0, 2, 0]), e)
    with pytest.raises(ValueError):
        ipw_weights(t, np.array([0.0, 0.4, 0.6, 1.0]))
    with pytest.raises(ValueError):
        effective_sample_size(np.array([]))
    with pytest.raises(ValueError):
        effective_sample_size(np.array([1.0, -1.0]))
    with pytest.raises(ValueError):
        propensity_histogram(t, e, bins=0)
    with pytest.raises(ValueError):
        trim_mask(e, low=0.9, high=0.1)
    with pytest.raises(ValueError):
        overlap_summary(np.ones(4, dtype=int), e)
