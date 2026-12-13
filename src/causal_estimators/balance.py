"""Covariate balance before and after weighting.

The point of inverse propensity weighting is to make the treated and control
groups look alike on the covariates. Whether it did is something that can be
checked directly, without touching the outcome: compare the covariate means of
the two groups, raw and then weighted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .logistic import fit_logistic
from .overlap import ipw_weights


def _as_matrix(X: np.ndarray, n: int) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2 or X.shape[0] != n:
        raise ValueError("X must have one row per unit")
    return X


def _check_treatment(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t)
    if t.ndim != 1:
        raise ValueError("t must be one-dimensional")
    if not np.isin(t, (0, 1)).all():
        raise ValueError("t must contain only 0 and 1")
    if t.sum() < 2 or (1 - t).sum() < 2:
        raise ValueError("need at least two treated and two control units")
    return t.astype(int)


def standardized_mean_differences(
    X: np.ndarray, t: np.ndarray, weights: np.ndarray | None = None
) -> np.ndarray:
    """Difference in covariate means between the groups, in standard deviations.

    For each column: (treated mean - control mean) divided by the square root
    of the average of the two group variances. With ``weights`` the means are
    weighted means; the denominator always uses the unweighted variances, so a
    value before weighting and a value after are on the same scale.

    A column that does not vary in either group has a difference of 0.
    """
    t = _check_treatment(t)
    X = _as_matrix(X, t.size)
    if weights is None:
        w = np.ones(t.size)
    else:
        w = np.asarray(weights, dtype=float)
        if w.shape != t.shape:
            raise ValueError("weights must have one entry per unit")
        if (w < 0).any():
            raise ValueError("weights must be non-negative")

    treated, control = t == 1, t == 0
    if w[treated].sum() == 0 or w[control].sum() == 0:
        raise ValueError("each group needs some positive weight")
    mean1 = np.average(X[treated], axis=0, weights=w[treated])
    mean0 = np.average(X[control], axis=0, weights=w[control])
    pooled_sd = np.sqrt(
        (X[treated].var(axis=0, ddof=1) + X[control].var(axis=0, ddof=1)) / 2.0
    )
    gap = mean1 - mean0
    out = np.zeros_like(gap)
    varies = pooled_sd > 0
    out[varies] = gap[varies] / pooled_sd[varies]
    return out


@dataclass(frozen=True)
class BalanceTable:
    """Standardised mean differences for each covariate, raw and weighted.

    Attributes:
        names: one label per covariate.
        before: differences in the raw sample.
        after: differences under inverse-propensity weights.
        threshold: the absolute difference above which a covariate is flagged.
    """

    names: tuple[str, ...]
    before: np.ndarray
    after: np.ndarray
    threshold: float = 0.1

    @property
    def max_abs_before(self) -> float:
        return float(np.max(np.abs(self.before)))

    @property
    def max_abs_after(self) -> float:
        return float(np.max(np.abs(self.after)))

    @property
    def balanced(self) -> bool:
        """Whether every weighted difference is within the threshold."""
        return self.max_abs_after <= self.threshold

    def __str__(self) -> str:
        width = max(len("covariate"), *(len(name) for name in self.names))
        lines = [f"{'covariate':<{width}}  {'before':>8}  {'after':>8}"]
        for name, before, after in zip(self.names, self.before, self.after):
            flag = "  *" if abs(after) > self.threshold else ""
            lines.append(f"{name:<{width}}  {before:>8.3f}  {after:>8.3f}{flag}")
        lines.append(f"* weighted difference above {self.threshold:g}")
        return "\n".join(lines)


def balance_table(
    X: np.ndarray,
    t: np.ndarray,
    propensity: np.ndarray | None = None,
    names: list[str] | None = None,
    threshold: float = 0.1,
) -> BalanceTable:
    """Standardised mean differences before and after propensity weighting.

    The propensity is estimated by logistic regression on ``X`` unless one is
    supplied. An absolute difference under 0.1 is the usual rule of thumb for
    "balanced". Balance on the measured covariates is necessary for the
    weighted comparison to be fair, not sufficient: it says nothing about
    confounders that were never measured, and balanced means do not guarantee
    balanced distributions.
    """
    t = _check_treatment(t)
    X = _as_matrix(X, t.size)
    if names is None:
        names = [f"x{j}" for j in range(X.shape[1])]
    if len(names) != X.shape[1]:
        raise ValueError("names must have one entry per column of X")
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    if propensity is None:
        propensity = fit_logistic(X, t).predict_proba(X)
    weights = ipw_weights(t, propensity)
    return BalanceTable(
        names=tuple(names),
        before=standardized_mean_differences(X, t),
        after=standardized_mean_differences(X, t, weights),
        threshold=float(threshold),
    )
