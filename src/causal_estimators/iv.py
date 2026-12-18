"""Instrumental variables: Wald and two-stage least squares.

Every other estimator here needs the confounders to be measured, or (for
difference-in-differences) fixed over time. An instrument gets around an
unmeasured confounder from a different side: a variable that moves the
treatment, has no other route to the outcome, and is as good as randomly
assigned. Only the part of the treatment that the instrument moves is used,
and that part is free of the confounder.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from .estimators import Estimate

WEAK_INSTRUMENT_F = 10.0


class WeakInstrumentWarning(UserWarning):
    """The instruments barely move the treatment, so the estimate is unreliable."""


@dataclass(frozen=True)
class IVEstimate(Estimate):
    """An ``Estimate`` that also reports how strong the instruments are.

    Attributes:
        first_stage_f: F statistic for "every instrument has no effect on the
            treatment", from the regression of the treatment on the
            instruments and covariates. Below about 10 the instruments are
            called weak.
        n_instruments: number of instruments used.
    """

    first_stage_f: float
    n_instruments: int

    @property
    def weak(self) -> bool:
        return self.first_stage_f < WEAK_INSTRUMENT_F


def _as_matrix(a: np.ndarray | None, n: int, name: str) -> np.ndarray:
    if a is None:
        return np.empty((n, 0))
    a = np.asarray(a, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or a.shape[0] != n:
        raise ValueError(f"{name} must have one row per unit")
    return a


def _check_vectors(t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if t.ndim != 1 or y.ndim != 1:
        raise ValueError("t and y must be one-dimensional")
    if t.shape != y.shape:
        raise ValueError("t and y must have the same length")
    return t, y


def _warn_if_weak(f: float) -> None:
    if f < WEAK_INSTRUMENT_F:
        warnings.warn(
            f"first-stage F = {f:.1f} is below {WEAK_INSTRUMENT_F:.0f}: the instruments "
            "are weak, the estimate is pulled toward the confounded regression and "
            "its interval is too narrow",
            WeakInstrumentWarning,
            stacklevel=3,
        )


def wald_estimate(z: np.ndarray, t: np.ndarray, y: np.ndarray) -> IVEstimate:
    """Effect of the instrument on the outcome over its effect on the treatment.

    With one binary instrument ``z``::

        effect = (mean(y | z=1) - mean(y | z=0)) / (mean(t | z=1) - mean(t | z=0))

    The numerator is the intention-to-treat effect, the denominator is how
    much the instrument moved the treatment (the first stage). Dividing
    scales the outcome change back up to one unit of treatment. It is the
    same number as two-stage least squares with ``z`` as the only instrument
    and no covariates.

    The standard error is the delta-method one: the Welch standard error of
    the difference in means of ``y - effect * t`` between the instrument
    arms, over the first stage. The first-stage F is the squared Welch t
    statistic of the first stage, and a ``WeakInstrumentWarning`` is raised
    when it is below 10.
    """
    t, y = _check_vectors(t, y)
    z = np.asarray(z)
    if z.shape != t.shape:
        raise ValueError("z must have one entry per unit")
    if not np.isin(z, (0, 1)).all():
        raise ValueError("z must contain only 0 and 1")
    on, off = z == 1, z == 0
    if on.sum() < 2 or off.sum() < 2:
        raise ValueError("need at least two units with each value of z")

    first_stage = t[on].mean() - t[off].mean()
    first_stage_se = np.sqrt(t[on].var(ddof=1) / on.sum() + t[off].var(ddof=1) / off.sum())
    f = float((first_stage / first_stage_se) ** 2)
    _warn_if_weak(f)

    value = (y[on].mean() - y[off].mean()) / first_stage
    residual = y - value * t
    se = np.sqrt(
        residual[on].var(ddof=1) / on.sum() + residual[off].var(ddof=1) / off.sum()
    ) / abs(first_stage)
    return IVEstimate(float(value), float(se), int(t.size), "wald", f, 1)


def first_stage_f(Z: np.ndarray, t: np.ndarray, X: np.ndarray | None = None) -> float:
    """F statistic for the instruments in the regression of ``t`` on ``[1, Z, X]``.

    Compares the residual sum of squares with and without the instruments::

        F = ((rss_without - rss_with) / k) / (rss_with / (n - q))

    where ``k`` is the number of instruments and ``q`` the number of
    coefficients in the full regression. This is the classical
    (homoskedastic) F; the rule of thumb is that below 10 the instruments are
    weak.
    """
    t = np.asarray(t, dtype=float)
    n = t.size
    Z = _as_matrix(Z, n, "Z")
    X = _as_matrix(X, n, "X")
    restricted = np.column_stack([np.ones(n), X])
    full = np.column_stack([restricted, Z])
    q = full.shape[1]
    if n <= q:
        raise ValueError("need more units than first-stage coefficients")

    def rss(design: np.ndarray) -> float:
        coef = np.linalg.lstsq(design, t, rcond=None)[0]
        return float(np.sum((t - design @ coef) ** 2))

    rss_with = rss(full)
    k = Z.shape[1]
    return ((rss(restricted) - rss_with) / k) / (rss_with / (n - q))


def two_stage_least_squares(
    Z: np.ndarray, t: np.ndarray, y: np.ndarray, X: np.ndarray | None = None
) -> IVEstimate:
    """Two-stage least squares with one treatment and any number of instruments.

    First stage: regress ``t`` on ``[1, Z, X]`` and keep the fitted values,
    the part of the treatment the instruments explain. Second stage: regress
    ``y`` on ``[1, fitted t, X]``; the coefficient on fitted ``t`` is the
    estimate. Covariates ``X`` go in both stages.

    Identifies the effect when the instruments (1) move the treatment
    (relevance), (2) reach the outcome only through the treatment (exclusion)
    and (3) are unrelated to the unmeasured confounders (independence). Only
    relevance can be checked from the data, which is what the first-stage F
    does; the other two have to be argued. With an effect that differs
    between units, the estimate is an average over the units whose treatment
    the instruments move, not over everyone.

    The residuals for the standard error use the actual ``t``, not the
    fitted one (using the fitted values is the classic mistake of running
    the two stages by hand). The standard error is
    heteroskedasticity-robust (HC1).

    When the first-stage F is below 10 a ``WeakInstrumentWarning`` is raised:
    the estimate is then pulled toward the confounded regression, more so
    the more weak instruments there are, and its interval covers the truth
    less often than it claims.
    """
    t, y = _check_vectors(t, y)
    n = y.size
    Z = _as_matrix(Z, n, "Z")
    X = _as_matrix(X, n, "X")
    if Z.shape[1] < 1:
        raise ValueError("need at least one instrument")

    f = first_stage_f(Z, t, X)
    _warn_if_weak(f)

    instruments = np.column_stack([np.ones(n), Z, X])
    fitted = instruments @ np.linalg.lstsq(instruments, t, rcond=None)[0]
    design_hat = np.column_stack([np.ones(n), fitted, X])
    design = np.column_stack([np.ones(n), t, X])
    k = design.shape[1]
    if n <= k:
        raise ValueError("need more units than regression coefficients")

    gram_inv = np.linalg.pinv(design_hat.T @ design_hat)
    beta = gram_inv @ design_hat.T @ y
    residuals = y - design @ beta
    meat = (design_hat * residuals[:, None] ** 2).T @ design_hat
    covariance = gram_inv @ meat @ gram_inv * n / (n - k)
    return IVEstimate(
        float(beta[1]),
        float(np.sqrt(covariance[1, 1])),
        int(n),
        "two_stage_least_squares",
        float(f),
        int(Z.shape[1]),
    )
