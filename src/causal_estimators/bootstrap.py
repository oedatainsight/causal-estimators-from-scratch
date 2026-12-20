"""Bootstrap confidence intervals, as an alternative to the analytic ones.

The analytic standard errors in this package each come from a derivation
specific to one estimator. The bootstrap replaces the derivation with
computation: draw a new sample of the same size from the units at hand, with
replacement, run the estimator again, and see how much the answer moves.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .estimators import Estimate

_KINDS = ("percentile", "basic", "normal")


@dataclass(frozen=True)
class BootstrapEstimate(Estimate):
    """An ``Estimate`` whose standard error and interval come from resampling.

    Attributes:
        replicates: the estimate from each resample, shape (n_resamples,).
        kind: how ``ci`` is built from them, see ``bootstrap``.
    """

    replicates: np.ndarray
    kind: str

    @property
    def ci(self) -> tuple[float, float]:
        if self.kind == "normal":
            return super().ci
        low, high = np.quantile(self.replicates, [0.025, 0.975])
        if self.kind == "basic":
            low, high = 2 * self.value - high, 2 * self.value - low
        return (float(low), float(high))


def bootstrap(
    estimator: Callable[..., Estimate | float],
    *arrays: np.ndarray,
    n_resamples: int = 1000,
    kind: str = "percentile",
    seed: int | None = None,
) -> BootstrapEstimate:
    """Resample units with replacement and re-run ``estimator`` each time.

    ``estimator(*arrays)`` may return an ``Estimate`` or a plain number. Every
    array has one row per unit, and the same rows are drawn from all of them,
    so a unit's covariates, treatment and outcome stay together. A row of a
    panel is a unit's whole history, so panels are resampled by unit. Bind any
    other argument with a lambda. Everything the estimator does is repeated
    on each resample, including fitting a propensity model.

    The standard error is the standard deviation of the replicates. Three
    95% intervals:

    - ``"percentile"``: the middle 95% of the replicates. Can be lopsided,
      and stays inside any limits the estimate itself respects.
    - ``"basic"``: the percentile interval mirrored around the estimate.
    - ``"normal"``: the estimate plus or minus 1.96 bootstrap standard errors.

    Resampling accounts for sampling noise only. A biased estimator stays
    exactly as biased. It is also not valid for every estimator: in
    particular not for ``propensity_score_matching``, because a resample
    contains copies of the same unit and nearest-neighbour matching does not
    behave smoothly under that (Abadie and Imbens, 2008). Use its analytic
    standard error instead.

    If the estimator fails on a resample, for example because a small arm was
    drawn fewer than two times, the error is raised rather than the resample
    skipped: dropping the awkward draws would make the interval too narrow.
    """
    if kind not in _KINDS:
        raise ValueError('kind must be "percentile", "basic" or "normal"')
    if n_resamples < 2:
        raise ValueError("n_resamples must be at least 2")
    if not arrays:
        raise ValueError("give at least one array to resample")
    arrays = tuple(np.asarray(array) for array in arrays)
    if any(array.ndim == 0 for array in arrays):
        raise ValueError("every array needs one row per unit; bind other arguments with a lambda")
    n = arrays[0].shape[0]
    if any(array.shape[0] != n for array in arrays):
        raise ValueError("all arrays must have the same number of rows")
    if n < 2:
        raise ValueError("need at least two units")

    original = estimator(*arrays)
    if isinstance(original, Estimate):
        value, method = original.value, original.method
    else:
        value, method = float(original), getattr(estimator, "__name__", "estimator")

    rng = np.random.default_rng(seed)
    replicates = np.empty(n_resamples)
    for b in range(n_resamples):
        rows = rng.integers(0, n, size=n)
        try:
            result = estimator(*(array[rows] for array in arrays))
        except (ValueError, np.linalg.LinAlgError) as error:
            raise ValueError(f"the estimator failed on resample {b}: {error}") from error
        replicates[b] = result.value if isinstance(result, Estimate) else result
    if not np.isfinite(replicates).all():
        raise ValueError("the estimator returned a value that is not finite on some resamples")

    return BootstrapEstimate(
        value=float(value),
        se=float(replicates.std(ddof=1)),
        n=int(n),
        method=f"bootstrap_{method}",
        replicates=replicates,
        kind=kind,
    )
