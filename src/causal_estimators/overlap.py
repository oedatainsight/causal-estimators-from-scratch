"""Overlap diagnostics for propensity-score methods.

Weighting only works where treated and control units are both found. A unit
with propensity 0.01 that happens to be treated gets weight 100, and the
estimate then rests on that one unit. These tools show how much of that is
going on before an estimate is trusted: where the propensities of each group
sit, how many units the weighted sample is really worth, and which units a
trimming rule would set aside.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _check_propensity(t: np.ndarray, propensity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(t)
    e = np.asarray(propensity, dtype=float)
    if t.ndim != 1 or e.shape != t.shape:
        raise ValueError("t and propensity must be one-dimensional and the same length")
    if not np.isin(t, (0, 1)).all():
        raise ValueError("t must contain only 0 and 1")
    if not ((e > 0) & (e < 1)).all():
        raise ValueError("propensities must be strictly between 0 and 1")
    return t.astype(int), e


def ipw_weights(t: np.ndarray, propensity: np.ndarray) -> np.ndarray:
    """Inverse-propensity weight of each unit: ``1 / e`` if treated, ``1 / (1 - e)`` if not."""
    t, e = _check_propensity(t, propensity)
    return np.where(t == 1, 1.0 / e, 1.0 / (1.0 - e))


def effective_sample_size(weights: np.ndarray) -> float:
    """Kish's effective sample size, ``(sum w)^2 / sum w^2``.

    The number of equally weighted units that would give a weighted mean the
    same variance. It equals the number of units when every weight is the same
    and falls towards 1 as a single weight takes over.
    """
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or w.size == 0:
        raise ValueError("weights must be a non-empty one-dimensional array")
    if (w < 0).any() or w.sum() == 0:
        raise ValueError("weights must be non-negative and not all zero")
    return float(w.sum() ** 2 / np.sum(w**2))


@dataclass(frozen=True)
class PropensityHistogram:
    """Counts of treated and control units in equal-width propensity bins.

    Attributes:
        edges: bin edges from 0 to 1, shape (bins + 1,).
        treated: treated units in each bin, shape (bins,).
        control: control units in each bin, shape (bins,).
    """

    edges: np.ndarray
    treated: np.ndarray
    control: np.ndarray

    def __str__(self) -> str:
        width = 30
        peak = max(int(self.treated.max()), int(self.control.max()), 1)
        lines = [f"{'propensity':<12} {'control':>{width}} | treated"]
        for i in range(self.treated.size):
            label = f"{self.edges[i]:.2f}-{self.edges[i + 1]:.2f}"
            left = "#" * round(width * int(self.control[i]) / peak)
            right = "#" * round(width * int(self.treated[i]) / peak)
            lines.append(f"{label:<12} {left:>{width}} | {right}")
        return "\n".join(lines)


def propensity_histogram(
    t: np.ndarray, propensity: np.ndarray, bins: int = 10
) -> PropensityHistogram:
    """Bin the propensities of each group over ``[0, 1]``.

    With good overlap the two histograms cover the same bins. Bins that hold
    units from only one group are where a comparison has nothing to compare
    against. ``print`` the result for a back-to-back text plot.
    """
    t, e = _check_propensity(t, propensity)
    if bins < 1:
        raise ValueError("bins must be at least 1")
    edges = np.linspace(0.0, 1.0, bins + 1)
    treated, _ = np.histogram(e[t == 1], bins=edges)
    control, _ = np.histogram(e[t == 0], bins=edges)
    return PropensityHistogram(edges=edges, treated=treated, control=control)


def trim_mask(propensity: np.ndarray, low: float = 0.1, high: float = 0.9) -> np.ndarray:
    """Boolean mask of the units whose propensity lies in ``[low, high]``.

    The default bounds are the common rule of thumb from Crump et al. (2009).
    Dropping the rest removes the largest weights, at a price: the estimate is
    then the average effect among the units that were kept, which is the same
    number as the ATE only if the effect does not vary with the covariates.
    """
    e = np.asarray(propensity, dtype=float)
    if e.ndim != 1:
        raise ValueError("propensity must be one-dimensional")
    if not 0.0 <= low < high <= 1.0:
        raise ValueError("need 0 <= low < high <= 1")
    return (e >= low) & (e <= high)


@dataclass(frozen=True)
class OverlapSummary:
    """Headline overlap numbers for one dataset.

    Attributes:
        n_treated, n_control: group sizes.
        ess_treated, ess_control: effective sample size of each group under
            inverse-propensity weights.
        propensity_range_treated, propensity_range_control: (min, max) of the
            propensity within each group.
        max_weight_share: largest share of its group's total weight held by a
            single unit.
        share_trimmed: fraction of units outside ``[low, high]``.
    """

    n_treated: int
    n_control: int
    ess_treated: float
    ess_control: float
    propensity_range_treated: tuple[float, float]
    propensity_range_control: tuple[float, float]
    max_weight_share: float
    share_trimmed: float


def overlap_summary(
    t: np.ndarray, propensity: np.ndarray, low: float = 0.1, high: float = 0.9
) -> OverlapSummary:
    """Summarise how well the treated and control propensities overlap."""
    t, e = _check_propensity(t, propensity)
    if t.min() == t.max():
        raise ValueError("t must contain both treated and control units")
    w = ipw_weights(t, e)
    w1, w0 = w[t == 1], w[t == 0]
    e1, e0 = e[t == 1], e[t == 0]
    return OverlapSummary(
        n_treated=int(w1.size),
        n_control=int(w0.size),
        ess_treated=effective_sample_size(w1),
        ess_control=effective_sample_size(w0),
        propensity_range_treated=(float(e1.min()), float(e1.max())),
        propensity_range_control=(float(e0.min()), float(e0.max())),
        max_weight_share=float(max(w1.max() / w1.sum(), w0.max() / w0.sum())),
        share_trimmed=float(1.0 - trim_mask(e, low, high).mean()),
    )
