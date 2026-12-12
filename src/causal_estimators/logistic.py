"""Logistic regression fitted by Newton's method.

The weighting estimators need a propensity score, the probability of treatment
given the covariates. This is the model that produces it, written out so the
fitting step is not a black box.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Logistic function, computed without overflow for large ``|z|``."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


def _log_likelihood(design: np.ndarray, t: np.ndarray, coef: np.ndarray) -> float:
    z = design @ coef
    # log(1 + exp(z)) written so it cannot overflow
    return float(np.sum(t * z - np.logaddexp(0.0, z)))


@dataclass(frozen=True)
class LogisticFit:
    """A fitted logistic regression.

    Attributes:
        coef: coefficients, intercept first, shape (p + 1,).
        iterations: Newton steps taken.
        converged: whether the steps settled before ``max_iter``.
        log_likelihood: log-likelihood at ``coef``.
    """

    coef: np.ndarray
    iterations: int
    converged: bool
    log_likelihood: float

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Fitted probability that ``t = 1`` for each row of ``X``."""
        X = _as_matrix(X)
        if X.shape[1] != self.coef.size - 1:
            raise ValueError("X has a different number of columns than the fit")
        return sigmoid(self.coef[0] + X @ self.coef[1:])


def _as_matrix(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2:
        raise ValueError("X must be one- or two-dimensional")
    return X


def fit_logistic(
    X: np.ndarray,
    t: np.ndarray,
    max_iter: int = 50,
    tol: float = 1e-8,
) -> LogisticFit:
    """Maximum-likelihood logistic regression of ``t`` on ``[1, X]``.

    Each Newton step solves ``(D' W D) step = D' (t - p)`` with
    ``W = diag(p * (1 - p))``, which is the same thing as one round of
    iteratively reweighted least squares. A step that would lower the
    likelihood is halved until it does not, so the fit cannot overshoot.

    If the classes are perfectly separated by the covariates there is no finite
    maximum: the coefficients grow without limit and the fitted probabilities
    pile up at 0 and 1. That case ends with ``converged=False`` and a warning,
    because propensities of exactly 0 or 1 are an overlap problem and not
    something to paper over.
    """
    X = _as_matrix(X)
    t = np.asarray(t)
    if t.ndim != 1 or t.shape[0] != X.shape[0]:
        raise ValueError("t must be one-dimensional with one entry per row of X")
    if not np.isin(t, (0, 1)).all():
        raise ValueError("t must contain only 0 and 1")
    if t.min() == t.max():
        raise ValueError("t must contain both classes")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1")

    t = t.astype(float)
    n = t.size
    design = np.column_stack([np.ones(n), X])
    coef = np.zeros(design.shape[1])
    # Start the intercept at the log-odds of the base rate.
    base_rate = t.mean()
    coef[0] = np.log(base_rate / (1.0 - base_rate))

    log_lik = _log_likelihood(design, t, coef)
    converged = False
    iterations = 0
    for iterations in range(1, max_iter + 1):
        p = sigmoid(design @ coef)
        gradient = design.T @ (t - p)
        hessian = (design * (p * (1.0 - p))[:, None]).T @ design
        step = np.linalg.lstsq(hessian, gradient, rcond=None)[0]

        scale = 1.0
        new_log_lik = _log_likelihood(design, t, coef + step)
        while new_log_lik < log_lik and scale > 1e-8:
            scale /= 2.0
            new_log_lik = _log_likelihood(design, t, coef + scale * step)

        coef = coef + scale * step
        log_lik = new_log_lik
        if np.max(np.abs(scale * step)) < tol:
            converged = True
            break

    if not converged:
        warnings.warn(
            "logistic regression did not converge; the classes may be "
            "perfectly separated by the covariates",
            RuntimeWarning,
            stacklevel=2,
        )
    return LogisticFit(
        coef=coef, iterations=iterations, converged=converged, log_likelihood=log_lik
    )
