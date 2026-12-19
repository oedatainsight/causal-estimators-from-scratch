"""Sensitivity analysis: how strong would an unmeasured confounder have to be?

"No unmeasured confounding" cannot be tested from the data. What can be
computed is how badly it would have to fail before the conclusion changed,
which turns a yes-or-no assumption into a size that can be argued about.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .estimators import _Z_95, _check_inputs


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
