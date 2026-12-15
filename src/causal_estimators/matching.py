"""Nearest-neighbour matching on the propensity score.

Weighting uses every unit and scales it; matching instead pairs each unit
with the units in the other group that had the most similar chance of being
treated, and uses their outcomes as the missing potential outcome. Units with
the same propensity score have, on average, the same covariates, so the
comparison inside a matched set is a fair one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .estimators import Estimate, _check_inputs
from .logistic import fit_logistic


@dataclass(frozen=True)
class MatchingEstimate(Estimate):
    """An ``Estimate`` that also says how many units found a match.

    Attributes:
        n_matched: units whose effect was estimated (the treated for the ATT,
            everyone for the ATE), after the caliper.
        n_dropped: units left out because no match was close enough.
    """

    n_matched: int
    n_dropped: int


def _nearest(donors: np.ndarray, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The ``k`` donors closest to each query on a line.

    Returns donor indices and distances, both of shape (len(queries), k),
    nearest first. On a line the k nearest values sit within k places of
    where the query would be inserted into the sorted donors, so one sort and
    one binary search replace a full distance matrix.
    """
    order = np.argsort(donors, kind="stable")
    ranked = donors[order]
    position = np.searchsorted(ranked, queries)
    candidates = position[:, None] + np.arange(-k, k)[None, :]
    in_range = (candidates >= 0) & (candidates < ranked.size)
    candidates = np.clip(candidates, 0, ranked.size - 1)
    distance = np.abs(ranked[candidates] - queries[:, None])
    distance[~in_range] = np.inf
    pick = np.argsort(distance, axis=1, kind="stable")[:, :k]
    return (
        order[np.take_along_axis(candidates, pick, axis=1)],
        np.take_along_axis(distance, pick, axis=1),
    )


def _outcome_variance(score: np.ndarray, y: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Noise variance of each unit's outcome, from its closest same-group unit.

    Two units in the same group with nearly the same score differ in outcome
    only by noise, so half their squared difference estimates the variance.
    Each single estimate is crude; only their weighted sum is used.
    """
    index = np.flatnonzero(rows)
    pair, _ = _nearest(score[index], score[index], 2)
    own = np.arange(index.size)
    other = np.where(pair[:, 0] == own, pair[:, 1], pair[:, 0])
    out = np.zeros(y.size)
    out[index] = 0.5 * (y[index] - y[index][other]) ** 2
    return out


def propensity_score_matching(
    X: np.ndarray | None,
    t: np.ndarray,
    y: np.ndarray,
    estimand: str = "ate",
    n_neighbors: int = 1,
    caliper: float | None = None,
    propensity: np.ndarray | None = None,
) -> MatchingEstimate:
    """Match each unit to its nearest neighbours in the other group.

    Units are matched on the log-odds of the propensity score, with
    replacement: one control can serve as the match for several treated
    units. A unit's missing potential outcome is the mean outcome of its
    ``n_neighbors`` matches.

    - ``estimand="att"`` matches only the treated, and averages their
      observed-minus-matched differences: the effect on the units that were
      actually treated.
    - ``estimand="ate"`` also matches every control to treated units, and
      averages over everyone.

    The two agree when the effect is the same for everyone and differ when it
    varies with something that also drives treatment.

    ``caliper`` is a maximum matching distance, in standard deviations of the
    log-odds (0.2 is a common choice). A unit with any of its matches further
    away than that is dropped rather than given a poor match. This protects
    against comparing units that are not alike, and changes the question to
    "the effect among the units that could be matched"; ``n_dropped`` says
    how many were lost.

    Identifies the effect under no unmeasured confounding and overlap, and
    like weighting it leans on the propensity model rather than an outcome
    model. More neighbours trade a little bias (matches are further away) for
    less noise.

    The propensity is estimated by logistic regression on ``X`` unless
    ``propensity`` is given, in which case ``X`` is ignored and may be
    ``None``.

    The standard error is the Abadie-Imbens (2006) one for matching with
    replacement: the spread of the unit-level differences plus a term for how
    often each unit was reused as a match. It treats the propensity score as
    known. With an estimated score that makes the ATE interval somewhat
    conservative; for the ATT it can err in either direction.
    """
    t, y = _check_inputs(t, y)
    n = y.size
    if estimand not in ("ate", "att"):
        raise ValueError('estimand must be "ate" or "att"')
    if n_neighbors < 1:
        raise ValueError("n_neighbors must be at least 1")
    if caliper is not None and caliper <= 0:
        raise ValueError("caliper must be positive")

    if propensity is None:
        if X is None:
            raise ValueError("give either X or propensity")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        if X.ndim != 2 or X.shape[0] != n:
            raise ValueError("X must have one row per unit")
        e = fit_logistic(X, t).predict_proba(X)
    else:
        e = np.asarray(propensity, dtype=float)
        if e.shape != (n,):
            raise ValueError("propensity must have one entry per unit")
    if not ((e > 0) & (e < 1)).all():
        raise ValueError("propensities must be strictly between 0 and 1")

    treated = t == 1
    if n_neighbors > min(treated.sum(), n - treated.sum()):
        raise ValueError("n_neighbors exceeds the size of a treatment group")

    score = np.log(e) - np.log1p(-e)
    limit = np.inf if caliper is None else caliper * score.std()

    matched_mean = np.full(n, np.nan)
    times_used = np.zeros(n)
    arms = (1, 0) if estimand == "ate" else (1,)
    for arm in arms:
        focal = np.flatnonzero(t == arm)
        donors = np.flatnonzero(t != arm)
        index, distance = _nearest(score[donors], score[focal], n_neighbors)
        close = distance[:, -1] <= limit
        matches = donors[index[close]]
        matched_mean[focal[close]] = y[matches].mean(axis=1)
        np.add.at(times_used, matches.ravel(), 1.0 / n_neighbors)

    kept = ~np.isnan(matched_mean)
    eligible = n if estimand == "ate" else int(treated.sum())
    n_matched = int(kept.sum())
    if n_matched == 0:
        raise ValueError("no unit has a match inside the caliper")

    sign = np.where(treated, 1.0, -1.0)
    differences = sign[kept] * (y[kept] - matched_mean[kept])
    value = differences.mean()

    noise = _outcome_variance(score, y, treated) + _outcome_variance(score, y, ~treated)
    if estimand == "ate":
        reuse = times_used**2 + (2 * n_neighbors - 1) / n_neighbors * times_used
    else:
        reuse = times_used * (times_used - 1.0 / n_neighbors)
    variance = (np.sum((differences - value) ** 2) + np.sum(reuse * noise)) / n_matched**2

    return MatchingEstimate(
        value=float(value),
        se=float(np.sqrt(variance)),
        n=int(n),
        method=f"psm_{estimand}",
        n_matched=n_matched,
        n_dropped=eligible - n_matched,
    )
