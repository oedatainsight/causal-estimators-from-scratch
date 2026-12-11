"""Synthetic data with a known treatment effect.

Every estimator in this package is tested against data where the truth is
known, because that is the only setting in which "did it recover the effect?"
has an answer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Dataset:
    """One simulated observational study.

    Attributes:
        X: covariates, shape (n, p). All of them confound treatment and outcome.
        t: binary treatment indicator, shape (n,).
        y: observed outcome, shape (n,).
        propensity: true probability of treatment for each unit, shape (n,).
        true_ate: the average treatment effect used to generate ``y``.
    """

    X: np.ndarray
    t: np.ndarray
    y: np.ndarray
    propensity: np.ndarray
    true_ate: float


def simulate_confounded(
    n: int = 2000,
    ate: float = 1.0,
    confounding: float = 1.0,
    n_covariates: int = 3,
    noise: float = 1.0,
    seed: int | None = None,
) -> Dataset:
    """Simulate a study where the covariates drive both treatment and outcome.

    The outcome model is linear with a constant effect::

        y = ate * t + X @ b + noise

    and treatment is assigned with probability ``sigmoid(confounding * X @ a)``.
    With ``confounding = 0`` this is a randomised experiment (propensity 0.5 for
    everyone); larger values make treated and control units more different, so
    a naive comparison of group means drifts further from ``ate``.
    """
    if n < 2:
        raise ValueError("n must be at least 2")
    if n_covariates < 1:
        raise ValueError("n_covariates must be at least 1")
    if noise < 0:
        raise ValueError("noise must be non-negative")

    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_covariates))
    treatment_weights = np.linspace(1.0, 0.5, n_covariates)
    outcome_weights = np.linspace(1.0, 0.5, n_covariates)

    propensity = 1.0 / (1.0 + np.exp(-confounding * (X @ treatment_weights)))
    t = rng.binomial(1, propensity)
    y = ate * t + X @ outcome_weights + rng.normal(scale=noise, size=n)

    return Dataset(X=X, t=t, y=y, propensity=propensity, true_ate=float(ate))
