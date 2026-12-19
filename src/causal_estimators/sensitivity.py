"""Sensitivity analysis: how strong would an unmeasured confounder have to be?

"No unmeasured confounding" cannot be tested from the data. What can be
computed is how badly it would have to fail before the conclusion changed,
which turns a yes-or-no assumption into a size that can be argued about.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .estimators import _Z_95, Estimate, _check_inputs
from .iv import _as_matrix


@dataclass(frozen=True)
class RiskRatio:
    """A risk ratio with a 95% interval built on the log scale.

    Attributes:
        value: risk among the treated over risk among the controls.
        log_se: standard error of ``log(value)``.
        n: number of units.
    """

    value: float
    log_se: float
    n: int

    @property
    def ci(self) -> tuple[float, float]:
        margin = np.exp(_Z_95 * self.log_se)
        return (float(self.value / margin), float(self.value * margin))

    def covers(self, truth: float) -> bool:
        low, high = self.ci
        return low <= truth <= high


def risk_ratio(t: np.ndarray, y: np.ndarray) -> RiskRatio:
    """Risk of a binary outcome among the treated over the risk among controls.

    Like ``difference_in_means`` this is a raw comparison of the two groups:
    causal in a randomised experiment, confounded otherwise. The standard
    error is the usual delta-method one for the log of a ratio of proportions.
    """
    t, y = _check_inputs(t, y)
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y must contain only 0 and 1")
    treated, control = y[t == 1], y[t == 0]
    if treated.sum() == 0 or control.sum() == 0:
        raise ValueError("need at least one event in each group")
    p1, p0 = treated.mean(), control.mean()
    log_se = np.sqrt((1 - p1) / treated.sum() + (1 - p0) / control.sum())
    return RiskRatio(float(p1 / p0), float(log_se), int(y.size))


def confounding_bias_factor(rr_treatment: float, rr_outcome: float) -> float:
    """The most an unmeasured confounder can inflate a risk ratio.

    ``rr_treatment`` is how many times more common some level of the
    confounder is in one treatment group than in the other, and
    ``rr_outcome`` is how many times it can multiply the risk of the outcome.
    Both are at least 1. The observed risk ratio is then at most::

        rr_treatment * rr_outcome / (rr_treatment + rr_outcome - 1)

    times the true one (Ding and VanderWeele, 2016). The factor is smaller
    than either input: a confounder has to be tied to both the treatment and
    the outcome to do any harm.
    """
    if not (rr_treatment >= 1 and rr_outcome >= 1):
        raise ValueError("both risk ratios must be at least 1")
    return float(rr_treatment * rr_outcome / (rr_treatment + rr_outcome - 1))


def _e_value(rr: float) -> float:
    if rr < 1:
        rr = 1 / rr
    return float(rr + np.sqrt(rr * (rr - 1)))


@dataclass(frozen=True)
class EValue:
    """E-values for a risk ratio and for its interval.

    Attributes:
        point: E-value for the estimate itself.
        interval: E-value for the end of the interval nearest 1, or exactly 1
            when the interval already contains 1.
    """

    point: float
    interval: float


def e_value(estimate: RiskRatio) -> EValue:
    """How strong a confounder must be to explain a risk ratio away.

    The E-value is the smallest ``E`` such that a confounder associated with
    both the treatment and the outcome by a risk ratio of ``E`` each could
    produce the observed ratio when the treatment does nothing. It solves
    ``confounding_bias_factor(E, E) = rr``::

        E = rr + sqrt(rr * (rr - 1))

    with ``rr`` replaced by ``1 / rr`` for a protective effect (VanderWeele
    and Ding, 2017). If both associations are weaker than ``E`` the observed
    ratio cannot be confounding alone. The reverse does not hold: a
    confounder that strong is able to explain the result, not certain to.

    What counts as a large E-value depends on the study. It should be read
    against how strongly the known risk factors act, not against a cutoff.
    """
    low, high = estimate.ci
    if low <= 1 <= high:
        interval = 1.0
    else:
        interval = _e_value(low if low > 1 else high)
    return EValue(point=_e_value(estimate.value), interval=interval)


def _residuals(a: np.ndarray, given: np.ndarray) -> np.ndarray:
    return a - given @ np.linalg.lstsq(given, a, rcond=None)[0]


def partial_r2(a: np.ndarray, b: np.ndarray, given: np.ndarray | None = None) -> float:
    """Share of the variation left in ``a`` that ``b`` explains, given ``given``.

    Regress both on ``[1, given]``; the squared correlation of the two sets
    of residuals is the partial R-squared. It is symmetric in ``a`` and ``b``.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("a and b must be one-dimensional and the same length")
    design = np.column_stack([np.ones(a.size), _as_matrix(given, a.size, "given")])
    ra, rb = _residuals(a, design), _residuals(b, design)
    # Residuals at rounding-error size mean there is nothing left to explain.
    for raw, left in ((a, ra), (b, rb)):
        if left @ left <= 1e-20 * (raw @ raw):
            raise ValueError("a or b has no variation left after adjusting for given")
    return float((ra @ rb) ** 2 / ((ra @ ra) * (rb @ rb)))


@dataclass(frozen=True)
class OmittedConfounderBound:
    """How far an omitted confounder could move a regression estimate.

    The strength of the confounder is given as two partial R-squareds:

    - ``r2_treatment``: the share of the treatment's variation, beyond the
      measured covariates, that the confounder explains.
    - ``r2_outcome``: the share of the outcome's variation, beyond the
      treatment and the measured covariates, that it explains.

    Attributes:
        estimate: the regression-adjustment estimate, with the classical
            standard error (the one the formula is exact for).
        df: residual degrees of freedom of that regression.
        covariate_r2: one row per measured covariate with its own two partial
            R-squareds, in the same order, as a yardstick.
    """

    estimate: Estimate
    df: int
    covariate_r2: np.ndarray

    def max_bias(self, r2_treatment: float, r2_outcome: float) -> float:
        """Size of the bias from leaving out a confounder this strong.

        ::

            bias = se * sqrt(df * r2_outcome * r2_treatment / (1 - r2_treatment))

        This is the omitted-variable formula rewritten by Cinelli and Hazlett
        (2020). It is an exact identity for a single omitted covariate, and
        an upper limit for several acting together with that total strength.
        The direction is not determined by the strengths.
        """
        if not 0 <= r2_treatment < 1:
            raise ValueError("r2_treatment must be in [0, 1)")
        if not 0 <= r2_outcome <= 1:
            raise ValueError("r2_outcome must be in [0, 1]")
        scale = r2_outcome * r2_treatment / (1 - r2_treatment)
        return float(self.estimate.se * np.sqrt(self.df * scale))

    def worst_case(self, r2_treatment: float, r2_outcome: float) -> Estimate:
        """The estimate after adding a confounder this strong that flatters it.

        Moves the estimate by ``max_bias`` toward zero, and past it if the
        confounder is strong enough. The standard error is the one the longer
        regression would report.
        """
        bias = self.max_bias(r2_treatment, r2_outcome)
        value = self.estimate.value - np.copysign(bias, self.estimate.value)
        se = self.estimate.se * np.sqrt(
            (1 - r2_outcome) / (1 - r2_treatment) * self.df / (self.df - 1)
        )
        return Estimate(float(value), float(se), self.estimate.n, "omitted_confounder_worst_case")

    @property
    def robustness_value(self) -> float:
        """Strength at which a confounder could bring the estimate to zero.

        A confounder whose two partial R-squareds are both below this number
        cannot do it. It solves ``max_bias(rv, rv) = abs(estimate)``, and is
        about the estimate only: losing significance takes less.
        """
        f2 = (self.estimate.value / self.estimate.se) ** 2 / self.df
        return float((np.sqrt(f2**2 + 4 * f2) - f2) / 2)


def omitted_confounder_bound(
    X: np.ndarray | None, t: np.ndarray, y: np.ndarray
) -> OmittedConfounderBound:
    """Sensitivity of ``regression_adjustment`` to a covariate left out of ``X``.

    Runs the same regression of ``y`` on ``[1, t, X]`` and returns an object
    that says how far a confounder of any given strength could have moved the
    coefficient on ``t``. ``X`` may be ``None`` when nothing was measured.

    Each measured covariate's own partial R-squareds are reported too, so a
    strength can be read as "as strong as income". Treat that as a rough
    guide: the outcome figure conditions on the treatment, which ties
    otherwise unrelated confounders together.
    """
    t, y = _check_inputs(t, y)
    n = y.size
    X = _as_matrix(X, n, "X")
    design = np.column_stack([np.ones(n), t, X])
    df = n - design.shape[1]
    if df < 2:
        raise ValueError("need at least two more units than regression coefficients")

    left = _residuals(t.astype(float), np.column_stack([np.ones(n), X]))
    if left @ left <= 1e-20 * n:
        raise ValueError("X determines the treatment exactly")
    value = (left @ y) / (left @ left)
    residuals = _residuals(y, design)
    se = np.sqrt(residuals @ residuals / df / (left @ left))
    if residuals @ residuals <= 1e-20 * (y @ y):
        raise ValueError("the regression fits y exactly, leaving nothing for a confounder")

    rows = []
    for j in range(X.shape[1]):
        others = np.delete(X, j, axis=1)
        rows.append(
            (
                partial_r2(t, X[:, j], others),
                partial_r2(y, X[:, j], np.column_stack([t, others])),
            )
        )
    return OmittedConfounderBound(
        estimate=Estimate(float(value), float(se), int(n), "regression_adjustment"),
        df=int(df),
        covariate_r2=np.array(rows, dtype=float).reshape(-1, 2),
    )
