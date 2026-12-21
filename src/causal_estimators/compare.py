"""Run every cross-sectional estimator on one dataset and line them up.

Each estimator answers the same question under different assumptions, so
putting their answers side by side is a quick way to see which assumptions
the data is sensitive to. When they agree, the conclusion does not hinge on
how the confounding is modelled. When they disagree, the table says which
assumption to look at next; it does not say which answer is right.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .estimators import (
    Estimate,
    _check_inputs,
    aipw,
    difference_in_means,
    inverse_propensity_weighting,
    regression_adjustment,
)
from .heterogeneity import t_learner
from .matching import propensity_score_matching


@dataclass(frozen=True)
class _Method:
    label: str
    estimand: str
    run: Callable[[np.ndarray, np.ndarray, np.ndarray], Estimate]


METHODS: dict[str, _Method] = {
    "difference_in_means": _Method(
        "difference in means", "ATE", lambda X, t, y: difference_in_means(t, y)
    ),
    "regression_adjustment": _Method("regression adjustment", "ATE", regression_adjustment),
    "ipw_hajek": _Method(
        "IPW (Hajek)", "ATE", lambda X, t, y: inverse_propensity_weighting(X, t, y, kind="hajek")
    ),
    "ipw_horvitz_thompson": _Method(
        "IPW (Horvitz-Thompson)",
        "ATE",
        lambda X, t, y: inverse_propensity_weighting(X, t, y, kind="horvitz-thompson"),
    ),
    "aipw": _Method("AIPW (doubly robust)", "ATE", aipw),
    "matching_ate": _Method(
        "propensity matching",
        "ATE",
        lambda X, t, y: propensity_score_matching(X, t, y, estimand="ate"),
    ),
    "matching_att": _Method(
        "propensity matching",
        "ATT",
        lambda X, t, y: propensity_score_matching(X, t, y, estimand="att"),
    ),
    "t_learner": _Method("T-learner (average)", "ATE", lambda X, t, y: t_learner(X, t, y).ate),
}
"""The estimators ``compare`` runs, in the order it prints them.

The S-learner is left out: with no modifiers it is regression adjustment.
"""


@dataclass(frozen=True)
class ComparisonRow:
    """One estimator's result, or the reason it has none.

    Attributes:
        name: the key in ``METHODS``.
        label: a readable name for the table.
        estimand: ``"ATE"`` or ``"ATT"``.
        estimate: the result, or ``None`` if the estimator failed.
        error: why it failed, or ``None``.
        warnings: messages of any warnings it raised, such as a separation
            warning from the propensity model.
    """

    name: str
    label: str
    estimand: str
    estimate: Estimate | None
    error: str | None = None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class Comparison:
    """Every estimator's answer for one dataset.

    Attributes:
        rows: one per estimator, in the order run.
        n: number of units.
        truth: the true effect if known (simulated data), else ``None``.
    """

    rows: tuple[ComparisonRow, ...]
    n: int
    truth: float | None = None

    def __getitem__(self, name: str) -> Estimate:
        for row in self.rows:
            if row.name == name:
                if row.estimate is None:
                    raise KeyError(f"{name} failed: {row.error}")
                return row.estimate
        raise KeyError(name)

    @property
    def estimates(self) -> dict[str, Estimate]:
        """The estimates that succeeded, by method name."""
        return {row.name: row.estimate for row in self.rows if row.estimate is not None}

    @property
    def spread(self) -> float:
        """Largest minus smallest ATE estimate, a rough measure of disagreement."""
        values = [
            row.estimate.value
            for row in self.rows
            if row.estimate is not None and row.estimand == "ATE"
        ]
        if not values:
            return float("nan")
        return float(max(values) - min(values))

    def __str__(self) -> str:
        width = max(len("method"), *(len(row.label) for row in self.rows))
        header = f"{'method':<{width}}  {'target':<6}  {'estimate':>9}  {'se':>7}  {'95% interval':>18}"
        if self.truth is not None:
            header += "  covers"
        lines = [header]
        notes = []
        for row in self.rows:
            line = f"{row.label:<{width}}  {row.estimand:<6}"
            if row.estimate is None:
                line += f"  failed: {row.error}"
            else:
                low, high = row.estimate.ci
                interval = f"[{low:.3f}, {high:.3f}]"
                line += f"  {row.estimate.value:>9.3f}  {row.estimate.se:>7.3f}  {interval:>18}"
                if self.truth is not None:
                    line += f"  {'yes' if row.estimate.covers(self.truth) else 'no':>6}"
            if row.warnings:
                line += "  !"
                notes.extend(f"! {row.label} ({row.estimand}): {w}" for w in row.warnings)
            lines.append(line)
        footer = f"{self.n} units"
        if self.truth is not None:
            footer += f"; true effect {self.truth:g}"
        lines.append(footer)
        lines.extend(notes)
        return "\n".join(lines)


def compare(
    X: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
    methods: Sequence[str] | None = None,
    truth: float | None = None,
) -> Comparison:
    """Run each estimator in ``methods`` (all of ``METHODS`` by default) on one dataset.

    Every estimator gets the same covariates, treatment and outcome, with
    its default settings. One that cannot handle the data (too few units in
    an arm for its regressions, say) gets a row saying why instead of
    stopping the rest. Warnings are recorded on the row rather than printed.

    Pass ``truth`` when the true effect is known, as with simulated data, to
    add a column saying whether each interval covers it.
    """
    names = list(METHODS) if methods is None else list(methods)
    unknown = [name for name in names if name not in METHODS]
    if unknown:
        raise ValueError(f"unknown methods {unknown}; choose from {list(METHODS)}")
    if not names:
        raise ValueError("choose at least one method")

    t, y = _check_inputs(t, y)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2 or X.shape[0] != y.shape[0]:
        raise ValueError("X must have one row per unit")

    rows = []
    for name in names:
        method = METHODS[name]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                estimate, error = method.run(X, t, y), None
            except (ValueError, np.linalg.LinAlgError) as exc:
                estimate, error = None, str(exc)
        messages = tuple(dict.fromkeys(str(w.message) for w in caught))
        rows.append(
            ComparisonRow(name, method.label, method.estimand, estimate, error, messages)
        )
    return Comparison(rows=tuple(rows), n=int(y.shape[0]), truth=truth)
