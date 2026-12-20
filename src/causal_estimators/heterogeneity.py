"""Effects that differ between units: the T-learner and the S-learner.

An average effect can hide a treatment that helps some units and harms
others. Both learners here predict the two potential outcomes of every unit
and subtract, which gives an effect for each covariate value instead of one
number. They differ in how many outcome models they fit.

With linear outcome models the estimated effect is itself linear in the
covariates, so it is returned as a small set of coefficients with a
covariance matrix, and every prediction gets a standard error.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .estimators import _Z_95, Estimate, _check_inputs


def _as_matrix(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2:
        raise ValueError("X must have one row per unit")
    return X


@dataclass(frozen=True)
class EffectModel:
    """An estimated effect that is linear in the covariates.

    Attributes:
        coef: the effect as ``coef[0] + X @ coef[1:]``. ``coef[1:]`` says how
            much the effect changes per unit of each covariate.
        covariance: heteroskedasticity-robust (HC1) covariance of ``coef``.
        ate: the average of the predicted effects over the fitted sample. Its
            standard error covers both the estimated coefficients and the
            sampling of the units being averaged over.
        method: which learner produced it.
    """

    coef: np.ndarray
    covariance: np.ndarray
    ate: Estimate
    method: str

    def _design(self, X: np.ndarray) -> np.ndarray:
        X = _as_matrix(X)
        if X.shape[1] != self.coef.size - 1:
            raise ValueError("X must have the same columns the model was fitted on")
        return np.column_stack([np.ones(X.shape[0]), X])

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Estimated effect of treatment for each row of ``X``."""
        return self._design(X) @ self.coef

    def standard_error(self, X: np.ndarray) -> np.ndarray:
        """Standard error of the estimated effect for each row of ``X``."""
        design = self._design(X)
        variance = np.einsum("ij,jk,ik->i", design, self.covariance, design)
        return np.sqrt(np.maximum(variance, 0.0))

    def interval(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pointwise 95% interval for the average effect at each row of ``X``.

        About the average effect among units with those covariates, not about
        what would happen to one particular unit.
        """
        value, se = self.predict(X), self.standard_error(X)
        return value - _Z_95 * se, value + _Z_95 * se


def _ols(design: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients and their HC1 covariance."""
    n, k = design.shape
    if n <= k:
        raise ValueError("need more units than regression coefficients")
    if np.linalg.matrix_rank(design) < k:
        raise ValueError("the covariates are collinear, so the effect is not identified")
    gram_inv = np.linalg.inv(design.T @ design)
    coef = gram_inv @ design.T @ y
    residuals = y - design @ coef
    meat = (design * residuals[:, None] ** 2).T @ design
    return coef, gram_inv @ meat @ gram_inv * n / (n - k)


def _effect_model(
    coef: np.ndarray, covariance: np.ndarray, X: np.ndarray, method: str
) -> EffectModel:
    n = X.shape[0]
    design = np.column_stack([np.ones(n), X])
    effects = design @ coef
    center = design.mean(axis=0)
    variance = center @ covariance @ center + effects.var(ddof=1) / n
    ate = Estimate(float(effects.mean()), float(np.sqrt(variance)), int(n), method)
    return EffectModel(coef=coef, covariance=covariance, ate=ate, method=method)


def _check_covariates(
    X: np.ndarray, t: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t, y = _check_inputs(t, y)
    X = _as_matrix(X)
    if X.shape[0] != y.size:
        raise ValueError("X must have one row per unit")
    return X, t, y


def t_learner(X: np.ndarray, t: np.ndarray, y: np.ndarray) -> EffectModel:
    """Two outcome models, one per arm; the effect is their difference.

    Each arm gets its own OLS fit of ``y`` on ``[1, X]``, so the effect may
    change with every covariate. The price is precision: neither regression
    learns anything from the other arm, and a small arm makes for a noisy
    effect even when the other one is large.

    Identifies the effect at each covariate value when the covariates capture
    all confounding, both arms are seen there, and each arm's outcome is
    linear in the covariates.
    """
    X, t, y = _check_covariates(X, t, y)
    design = np.column_stack([np.ones(y.size), X])
    coef1, covariance1 = _ols(design[t == 1], y[t == 1])
    coef0, covariance0 = _ols(design[t == 0], y[t == 0])
    # The arms share no units, so the two fits are independent.
    return _effect_model(coef1 - coef0, covariance1 + covariance0, X, "t_learner")


def s_learner(
    X: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
    modifiers: Sequence[int] = (),
) -> EffectModel:
    """One outcome model with treatment as a feature, read off at t=1 and t=0.

    A single OLS fit of ``y`` on ``[1, t, X]`` plus ``t`` times each column of
    ``X`` listed in ``modifiers``. The effect is the prediction with treatment
    switched on minus the prediction with it switched off, so it can only
    vary in ways the one model was given:

    - With no modifiers, the default, the effect is the same for everyone and
      equals ``regression_adjustment``. However strongly the real effect
      varies, this learner cannot show it.
    - With every column as a modifier it predicts the same effects as
      ``t_learner``.
    - With only the columns that matter, it pools the rest across arms and is
      more precise than ``t_learner``.

    Coefficients of columns that are not modifiers are exactly 0, with a
    standard error of 0: an assumption, not a finding.
    """
    X, t, y = _check_covariates(X, t, y)
    n, p = X.shape
    columns = [int(column) for column in modifiers]
    if len(set(columns)) != len(columns) or not all(0 <= column < p for column in columns):
        raise ValueError("modifiers must be distinct column indices of X")

    design = np.column_stack([np.ones(n), X, t, t[:, None] * X[:, columns]])
    fitted, fitted_covariance = _ols(design, y)

    keep = [0] + [1 + column for column in columns]
    coef = np.zeros(p + 1)
    coef[keep] = fitted[p + 1 :]
    covariance = np.zeros((p + 1, p + 1))
    covariance[np.ix_(keep, keep)] = fitted_covariance[p + 1 :, p + 1 :]
    return _effect_model(coef, covariance, X, "s_learner")
