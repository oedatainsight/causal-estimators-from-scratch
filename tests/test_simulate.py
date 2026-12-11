import numpy as np
import pytest

from causal_estimators import simulate_confounded


def test_shapes_and_types():
    data = simulate_confounded(n=100, n_covariates=4, seed=0)
    assert data.X.shape == (100, 4)
    assert data.t.shape == data.y.shape == data.propensity.shape == (100,)
    assert set(np.unique(data.t)) <= {0, 1}


def test_same_seed_gives_same_data():
    a = simulate_confounded(seed=7)
    b = simulate_confounded(seed=7)
    assert np.array_equal(a.y, b.y) and np.array_equal(a.t, b.t)


def test_no_confounding_means_a_fair_coin():
    data = simulate_confounded(n=50, confounding=0.0, seed=0)
    assert np.allclose(data.propensity, 0.5)


def test_confounding_separates_the_groups():
    data = simulate_confounded(n=20_000, confounding=1.5, seed=3)
    gap = data.X[data.t == 1].mean(axis=0) - data.X[data.t == 0].mean(axis=0)
    assert (gap > 0.3).all()


@pytest.mark.parametrize("kwargs", [{"n": 1}, {"n_covariates": 0}, {"noise": -1.0}])
def test_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        simulate_confounded(**kwargs)
