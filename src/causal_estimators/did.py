"""Difference-in-differences on a panel.

When the treated and control groups differ in ways that were never measured,
none of the covariate-based estimators can help. With the same units seen
before and after treatment, each unit can be compared with its own past
instead: anything about a unit that does not change over time cancels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .estimators import _Z_95, Estimate, _check_inputs


def _check_panel(
    y: np.ndarray, group: np.ndarray, treatment_start: int
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=float)
    if y.ndim != 2:
        raise ValueError("y must have shape (n_units, n_periods)")
    group = np.asarray(group)
    if group.shape != (y.shape[0],):
        raise ValueError("group must have one entry per unit")
    if not 1 <= treatment_start <= y.shape[1] - 1:
        raise ValueError("treatment_start must leave at least one pre and one post period")
    return y, group


def difference_in_differences(
    y: np.ndarray, group: np.ndarray, treatment_start: int
) -> Estimate:
    """Change in the treated group minus change in the control group.

    For each unit take its mean outcome over the post periods minus its mean
    over the pre periods; the estimate is the average change among treated
    units minus the average change among controls::

        att = mean_treated(post - pre) - mean_control(post - pre)

    The control group's change stands in for the change the treated group
    would have seen without treatment. That is the parallel-trends
    assumption, and it is the whole identification: fixed differences between
    the groups are allowed, different trends are not. If the treated drift
    away by ``d`` per period, the estimate is off by ``d`` times the distance
    between the middle of the pre periods and the middle of the post periods.

    On a balanced panel with one start date this equals the coefficient from
    a two-way fixed-effects regression of ``y`` on unit dummies, period
    dummies and the treated-and-post indicator.

    The standard error is the Welch one on the per-unit changes. Each unit
    contributes one number however many periods it has, so the serial
    correlation of a unit's outcomes is accounted for, which is what
    clustering by unit does in the regression version.
    """
    y, group = _check_panel(y, group, treatment_start)
    change = y[:, treatment_start:].mean(axis=1) - y[:, :treatment_start].mean(axis=1)
    group, change = _check_inputs(group, change)
    treated, control = change[group == 1], change[group == 0]
    value = treated.mean() - control.mean()
    se = np.sqrt(treated.var(ddof=1) / treated.size + control.var(ddof=1) / control.size)
    return Estimate(float(value), float(se), int(change.size), "difference_in_differences")


def chi_square_sf(x: float, df: int) -> float:
    """P(chi-square with ``df`` degrees of freedom > ``x``), for whole ``df``.

    Uses the closed forms for whole degrees of freedom, so no special-function
    library is needed. Even ``df`` is a Poisson tail sum; odd ``df`` starts
    from the normal tail ``erfc(sqrt(x / 2))`` and adds half-integer terms.
    """
    if df < 1 or int(df) != df:
        raise ValueError("df must be a positive whole number")
    if x <= 0:
        return 1.0
    half = x / 2.0
    if df % 2 == 0:
        terms = (j * math.log(half) - math.lgamma(j + 1) for j in range(df // 2))
        return float(min(1.0, sum(math.exp(t - half) for t in terms)))
    terms = (
        (j - 0.5) * math.log(half) - math.lgamma(j + 0.5) for j in range(1, (df + 1) // 2)
    )
    return float(min(1.0, math.erfc(math.sqrt(half)) + sum(math.exp(t - half) for t in terms)))


@dataclass(frozen=True)
class EventStudy:
    """The treated-minus-control gap in every period, relative to one period.

    Attributes:
        periods: the periods reported, every period but the reference.
        values: for each, the change in the gap between the groups since the
            reference period. Before treatment these should be near zero if
            trends are parallel; after it they estimate the effect so far.
        se: standard error of each value.
        reference: the period every gap is measured from, the last one before
            treatment.
        treatment_start: first treated period.
        pretrend_statistic: Wald statistic for "every pre-period value is 0".
        pretrend_df: its degrees of freedom, the number of pre periods other
            than the reference. 0 when there are none to test.
        pretrend_p_value: chi-square p-value of the statistic, or NaN when
            there is nothing to test.
    """

    periods: np.ndarray
    values: np.ndarray
    se: np.ndarray
    reference: int
    treatment_start: int
    pretrend_statistic: float
    pretrend_df: int
    pretrend_p_value: float

    @property
    def ci(self) -> tuple[np.ndarray, np.ndarray]:
        return (self.values - _Z_95 * self.se, self.values + _Z_95 * self.se)

    @property
    def pre(self) -> np.ndarray:
        """Mask of the reported periods that come before treatment."""
        return self.periods < self.treatment_start

    def __str__(self) -> str:
        lines = ["period  event      gap      se"]
        rows = [(int(p), float(v), float(s)) for p, v, s in zip(self.periods, self.values, self.se)]
        rows.append((self.reference, None, None))
        for period, value, se in sorted(rows):
            event = period - self.treatment_start
            if value is None:
                lines.append(f"{period:>6} {event:>6}  (reference)")
            else:
                lines.append(f"{period:>6} {event:>6} {value:>8.3f} {se:>7.3f}")
        if self.pretrend_df:
            lines.append(
                f"pre-trend test: chi2 = {self.pretrend_statistic:.2f} on "
                f"{self.pretrend_df} df, p = {self.pretrend_p_value:.3f}"
            )
        else:
            lines.append("pre-trend test: needs two or more pre periods")
        return "\n".join(lines)


def event_study(y: np.ndarray, group: np.ndarray, treatment_start: int) -> EventStudy:
    """Period-by-period gaps between the groups, and a parallel-trends check.

    For every period ``k`` this reports how much the treated-minus-control
    gap has moved since the last pre period ``r``::

        gap[k] = mean_treated(y[:, k] - y[:, r]) - mean_control(y[:, k] - y[:, r])

    Before treatment nothing has happened yet, so under parallel trends the
    pre-period gaps are zero up to noise. The joint Wald test of that is the
    usual check of the assumption: a small p-value says the groups were
    already drifting apart, and the post-period gaps (and the
    difference-in-differences estimate) carry that drift.

    A large p-value is weaker evidence than it looks. It says the trends were
    parallel before treatment, not that they would have stayed so after, and
    with few units or noisy outcomes the test has little power.

    Standard errors and the covariance behind the Wald test come from the
    per-unit differences, so each unit counts once, as in
    ``difference_in_differences``.
    """
    y, group = _check_panel(y, group, treatment_start)
    group, _ = _check_inputs(group, y[:, 0])
    reference = treatment_start - 1
    keep = np.arange(y.shape[1]) != reference
    periods = np.flatnonzero(keep)
    change = y[:, keep] - y[:, [reference]]

    treated, control = change[group == 1], change[group == 0]
    values = treated.mean(axis=0) - control.mean(axis=0)
    covariance = np.atleast_2d(np.cov(treated, rowvar=False)) / treated.shape[0] + np.atleast_2d(
        np.cov(control, rowvar=False)
    ) / control.shape[0]
    se = np.sqrt(np.diag(covariance))

    pre = periods < treatment_start
    df = int(pre.sum())
    if df:
        theta = values[pre]
        statistic = float(theta @ np.linalg.pinv(covariance[np.ix_(pre, pre)]) @ theta)
        p_value = chi_square_sf(statistic, df)
    else:
        statistic, p_value = float("nan"), float("nan")

    return EventStudy(
        periods=periods,
        values=values,
        se=se,
        reference=int(reference),
        treatment_start=int(treatment_start),
        pretrend_statistic=statistic,
        pretrend_df=df,
        pretrend_p_value=p_value,
    )
