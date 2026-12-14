"""Average-treatment-effect estimators, written out in plain NumPy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .logistic import fit_logistic

_Z_95 = 1.959963984540054


@dataclass(frozen=True)
class Estimate:
    """A point estimate with a normal-approximation 95% interval."""

    value: float
    se: float
    n: int
    method: str

    @property
    def ci(self) -> tuple[float, float]:
        return (self.value - _Z_95 * self.se, self.value + _Z_95 * self.se)

    def covers(self, truth: float) -> bool:
        low, high = self.ci
        return low <= truth <= high


def _check_inputs(t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(t)
    y = np.asarray(y, dtype=float)
    if t.ndim != 1 or y.ndim != 1:
        raise ValueError("t and y must be one-dimensional")
    if t.shape[0] != y.shape[0]:
        raise ValueError("t and y must have the same length")
    if not np.isin(t, (0, 1)).all():
        raise ValueError("t must contain only 0 and 1")
    if t.sum() < 2 or (1 - t).sum() < 2:
        raise ValueError("need at least two treated and two control units")
    return t.astype(int), y


def difference_in_means(t: np.ndarray, y: np.ndarray) -> Estimate:
    """Mean outcome of the treated minus mean outcome of the controls.

    Unbiased for the ATE in a randomised experiment. With confounding it
    answers a different question ("how do the two groups differ?") and is kept
    here as the baseline every other estimator has to beat.

    The standard error is the unequal-variance (Welch) one.
    """
    t, y = _check_inputs(t, y)
    treated, control = y[t == 1], y[t == 0]
    value = treated.mean() - control.mean()
    se = np.sqrt(treated.var(ddof=1) / treated.size + control.var(ddof=1) / control.size)
    return Estimate(float(value), float(se), int(y.size), "difference_in_means")


def regression_adjustment(X: np.ndarray, t: np.ndarray, y: np.ndarray) -> Estimate:
    """Coefficient on treatment from an OLS fit of ``y`` on ``[1, t, X]``.

    Identifies the ATE when the covariates capture all confounding and the
    outcome really is linear in them with a constant effect. If the outcome
    model is wrong, so is the answer; the weighting estimators do not lean on
    this assumption.

    The standard error is heteroskedasticity-robust (HC1).
    """
    t, y = _check_inputs(t, y)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2 or X.shape[0] != y.shape[0]:
        raise ValueError("X must have one row per unit")

    n = y.size
    design = np.column_stack([np.ones(n), t, X])
    k = design.shape[1]
    if n <= k:
        raise ValueError("need more units than regression coefficients")

    gram_inv = np.linalg.pinv(design.T @ design)
    beta = gram_inv @ design.T @ y
    residuals = y - design @ beta
    meat = (design * residuals[:, None] ** 2).T @ design
    covariance = gram_inv @ meat @ gram_inv * n / (n - k)
    return Estimate(
        float(beta[1]), float(np.sqrt(covariance[1, 1])), int(n), "regression_adjustment"
    )


def inverse_propensity_weighting(
    X: np.ndarray | None,
    t: np.ndarray,
    y: np.ndarray,
    kind: str = "hajek",
    propensity: np.ndarray | None = None,
) -> Estimate:
    """Reweight each group so it looks like the whole sample, then compare.

    A treated unit with propensity ``e`` stands in for ``1 / e`` units; a
    control stands in for ``1 / (1 - e)``. Two versions:

    - ``"horvitz-thompson"`` divides the weighted sums by ``n``. Unbiased when
      the propensity is known, but adding a constant to every outcome changes
      the answer, and a few large weights can throw it a long way.
    - ``"hajek"`` divides each weighted sum by the sum of its own weights.
      Slightly biased in small samples, usually much less variable, and the
      one to use by default.

    Identifies the ATE when the covariates capture all confounding and every
    unit has some chance of either treatment (overlap). Unlike regression
    adjustment it makes no assumption about how the outcome depends on the
    covariates; it leans on the propensity model instead.

    The propensity is estimated by logistic regression on ``X`` unless
    ``propensity`` is given (as in an experiment with known assignment
    probabilities), in which case ``X`` is ignored and may be ``None``.

    The standard error comes from the influence function. When the propensity
    is estimated, the influence function is first projected off the logistic
    score, which accounts for the estimation step; skipping that projection
    gives intervals that are too wide.
    """
    t, y = _check_inputs(t, y)
    n = y.size
    if kind not in ("hajek", "horvitz-thompson"):
        raise ValueError('kind must be "hajek" or "horvitz-thompson"')

    scores = None
    if propensity is None:
        if X is None:
            raise ValueError("give either X or propensity")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        if X.ndim != 2 or X.shape[0] != n:
            raise ValueError("X must have one row per unit")
        e = fit_logistic(X, t).predict_proba(X)
        scores = np.column_stack([np.ones(n), X]) * (t - e)[:, None]
    else:
        e = np.asarray(propensity, dtype=float)
        if e.shape != (n,):
            raise ValueError("propensity must have one entry per unit")
    if not ((e > 0) & (e < 1)).all():
        raise ValueError("propensities must be strictly between 0 and 1")

    w1 = t / e
    w0 = (1 - t) / (1 - e)
    if kind == "horvitz-thompson":
        value = np.mean(w1 * y) - np.mean(w0 * y)
        influence = w1 * y - w0 * y - value
    else:
        mu1 = np.sum(w1 * y) / np.sum(w1)
        mu0 = np.sum(w0 * y) / np.sum(w0)
        value = mu1 - mu0
        influence = w1 * (y - mu1) / np.mean(w1) - w0 * (y - mu0) / np.mean(w0)

    if scores is not None:
        projection = np.linalg.lstsq(scores, influence, rcond=None)[0]
        influence = influence - scores @ projection

    se = np.sqrt(np.mean(influence**2) / n)
    return Estimate(float(value), float(se), int(n), f"ipw_{kind.replace('-', '_')}")


def _fit_arm(design: np.ndarray, y: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """OLS of ``y`` on ``design`` within ``rows``, predicted for every unit."""
    if rows.sum() <= design.shape[1]:
        raise ValueError("each treatment arm needs more units than regression coefficients")
    coef = np.linalg.lstsq(design[rows], y[rows], rcond=None)[0]
    return design @ coef


def aipw(
    X: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
    propensity: np.ndarray | None = None,
) -> Estimate:
    """Augmented inverse propensity weighting, the doubly robust estimator.

    Fit an outcome regression in each arm, predict both potential outcomes
    for everyone, then correct the predictions with the weighted residuals of
    the units actually seen in that arm::

        mu1 = mean(m1(X) + t * (y - m1(X)) / e)
        mu0 = mean(m0(X) + (1 - t) * (y - m0(X)) / (1 - e))

    If the outcome regressions are right the residuals average to zero and
    the correction does nothing. If they are wrong but the propensity is
    right, the weighted residuals put back exactly what the regressions
    missed. So the estimate is consistent when either model is correct, which
    is the "doubly robust" property; when both are wrong it has no guarantee.

    Identifies the ATE under no unmeasured confounding and overlap. The
    outcome models here are linear in ``X``, fitted separately for treated
    and controls, so unlike ``regression_adjustment`` the effect may vary
    with the covariates.

    The propensity is estimated by logistic regression on ``X`` unless
    ``propensity`` is given.

    The standard error is the standard deviation of the influence function
    over root ``n``. No correction for having estimated the two models is
    needed: when both are right, their estimation error only enters the
    estimate at second order. With one model wrong the estimate is still
    consistent but this standard error is only approximate.
    """
    t, y = _check_inputs(t, y)
    n = y.size
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2 or X.shape[0] != n:
        raise ValueError("X must have one row per unit")

    if propensity is None:
        e = fit_logistic(X, t).predict_proba(X)
    else:
        e = np.asarray(propensity, dtype=float)
        if e.shape != (n,):
            raise ValueError("propensity must have one entry per unit")
    if not ((e > 0) & (e < 1)).all():
        raise ValueError("propensities must be strictly between 0 and 1")

    design = np.column_stack([np.ones(n), X])
    m1 = _fit_arm(design, y, t == 1)
    m0 = _fit_arm(design, y, t == 0)

    scores = m1 - m0 + t * (y - m1) / e - (1 - t) * (y - m0) / (1 - e)
    value = scores.mean()
    se = np.sqrt(np.mean((scores - value) ** 2) / n)
    return Estimate(float(value), float(se), int(n), "aipw")
