"""Difference-in-differences on a panel.

When the treated and control groups differ in ways that were never measured,
none of the covariate-based estimators can help. With the same units seen
before and after treatment, each unit can be compared with its own past
instead: anything about a unit that does not change over time cancels.
"""

from __future__ import annotations

import numpy as np

from .estimators import Estimate, _check_inputs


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
