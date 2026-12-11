"""Average-treatment-effect estimators, written out in plain NumPy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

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
