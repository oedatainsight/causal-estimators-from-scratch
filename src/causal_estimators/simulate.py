"""Synthetic data with a known treatment effect.

Every estimator in this package is tested against data where the truth is
known, because that is the only setting in which "did it recover the effect?"
has an answer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Dataset:
    """One simulated observational study.

    Attributes:
        X: covariates, shape (n, p). All of them confound treatment and outcome.
        t: binary treatment indicator, shape (n,).
        y: observed outcome, shape (n,).
        propensity: true probability of treatment for each unit, shape (n,).
        true_ate: the average treatment effect used to generate ``y``.
    """

    X: np.ndarray
    t: np.ndarray
    y: np.ndarray
    propensity: np.ndarray
    true_ate: float


def simulate_confounded(
    n: int = 2000,
    ate: float = 1.0,
    confounding: float = 1.0,
    n_covariates: int = 3,
    noise: float = 1.0,
    seed: int | None = None,
) -> Dataset:
    """Simulate a study where the covariates drive both treatment and outcome.

    The outcome model is linear with a constant effect::

        y = ate * t + X @ b + noise

    and treatment is assigned with probability ``sigmoid(confounding * X @ a)``.
    With ``confounding = 0`` this is a randomised experiment (propensity 0.5 for
    everyone); larger values make treated and control units more different, so
    a naive comparison of group means drifts further from ``ate``.
    """
    if n < 2:
        raise ValueError("n must be at least 2")
    if n_covariates < 1:
        raise ValueError("n_covariates must be at least 1")
    if noise < 0:
        raise ValueError("noise must be non-negative")

    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_covariates))
    treatment_weights = np.linspace(1.0, 0.5, n_covariates)
    outcome_weights = np.linspace(1.0, 0.5, n_covariates)

    propensity = 1.0 / (1.0 + np.exp(-confounding * (X @ treatment_weights)))
    t = rng.binomial(1, propensity)
    y = ate * t + X @ outcome_weights + rng.normal(scale=noise, size=n)

    return Dataset(X=X, t=t, y=y, propensity=propensity, true_ate=float(ate))


@dataclass(frozen=True)
class MisspecifiedDataset(Dataset):
    """A ``Dataset`` whose true models may not be linear in ``X``.

    Attributes:
        features: ``X`` with the curved term added as a last column, shape
            (n, p + 1). Both true models are linear in these, so an estimator
            given ``features`` instead of ``X`` is correctly specified.
    """

    features: np.ndarray


def simulate_misspecified(
    n: int = 2000,
    ate: float = 1.0,
    outcome_curve: float = 3.0,
    treatment_curve: float = 2.5,
    n_covariates: int = 3,
    noise: float = 1.0,
    seed: int | None = None,
) -> MisspecifiedDataset:
    """Simulate a study where models that are linear in ``X`` can be wrong.

    The first covariate also acts through an S-shaped term,
    ``s = tanh(2 * X[:, 0])``, in either or both of the true models::

        y = ate * t + X @ b + outcome_curve * s + noise
        propensity = sigmoid(X @ a - treatment_curve * s)

    Each curve switches one kind of misspecification on:

    - ``outcome_curve`` other than 0 makes a linear outcome model wrong.
    - ``treatment_curve`` other than 0 makes a logistic propensity model wrong.

    With both at 0 this is the same design as ``simulate_confounded``. Nothing
    is hidden: every confounder is in ``X``, so the bias that appears comes
    from the shape of the model alone, and goes away when the estimator is
    given ``features``.
    """
    if n < 2:
        raise ValueError("n must be at least 2")
    if n_covariates < 1:
        raise ValueError("n_covariates must be at least 1")
    if noise < 0:
        raise ValueError("noise must be non-negative")

    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_covariates))
    weights = np.linspace(1.0, 0.5, n_covariates)
    curve = np.tanh(2.0 * X[:, 0])

    propensity = 1.0 / (1.0 + np.exp(-(X @ weights - treatment_curve * curve)))
    t = rng.binomial(1, propensity)
    y = ate * t + X @ weights + outcome_curve * curve + rng.normal(scale=noise, size=n)

    return MisspecifiedDataset(
        X=X,
        t=t,
        y=y,
        propensity=propensity,
        true_ate=float(ate),
        features=np.column_stack([X, curve]),
    )


@dataclass(frozen=True)
class PanelDataset:
    """One simulated panel: the same units observed over several periods.

    Attributes:
        y: outcomes, shape (n_units, n_periods). Row ``i`` is unit ``i``.
        group: 1 for units that are treated from ``treatment_start`` on, 0 for
            units that are never treated, shape (n_units,).
        treatment_start: first treated period. Periods before it are "pre",
            periods from it on are "post".
        unit_effect: each unit's fixed level, shape (n_units,). Unobserved in
            a real study; kept here so tests can see the confounding.
        true_att: the effect of treatment on the treated units in every post
            period.
    """

    y: np.ndarray
    group: np.ndarray
    treatment_start: int
    unit_effect: np.ndarray
    true_att: float


def simulate_panel(
    n_units: int = 500,
    n_periods: int = 6,
    treatment_start: int = 3,
    att: float = 1.0,
    selection: float = 1.0,
    trend_gap: float = 0.0,
    noise: float = 1.0,
    seed: int | None = None,
) -> PanelDataset:
    """Simulate a two-group panel where treatment switches on part way through.

    Each unit has a fixed level ``a_i`` and every period has a shock ``l_t``
    shared by all units::

        y[i, t] = a_i + l_t + trend_gap * g_i * t + att * g_i * (t >= start) + noise

    Units join the treated group (``g_i = 1``) with probability
    ``sigmoid(selection * a_i)``, so with ``selection > 0`` the treated start
    out higher, and comparing the two groups after treatment is biased. The
    fixed levels are never observed, but they are the same in every period, so
    differencing each unit against its own past removes them.

    ``trend_gap`` lets the treated group drift away from the controls by that
    much per period even without treatment. At 0 the two groups have parallel
    trends, the assumption difference-in-differences rests on; anything else
    breaks it.
    """
    if n_units < 4:
        raise ValueError("n_units must be at least 4")
    if n_periods < 2:
        raise ValueError("n_periods must be at least 2")
    if not 1 <= treatment_start <= n_periods - 1:
        raise ValueError("treatment_start must leave at least one pre and one post period")
    if noise < 0:
        raise ValueError("noise must be non-negative")

    rng = np.random.default_rng(seed)
    unit_effect = rng.normal(size=n_units)
    group = rng.binomial(1, 1.0 / (1.0 + np.exp(-selection * unit_effect)))
    periods = np.arange(n_periods)
    shocks = 0.3 * periods + rng.normal(scale=0.5, size=n_periods)

    g = group[:, None]
    y = (
        unit_effect[:, None]
        + shocks[None, :]
        + trend_gap * g * periods[None, :]
        + att * g * (periods >= treatment_start)[None, :]
        + rng.normal(scale=noise, size=(n_units, n_periods))
    )
    return PanelDataset(
        y=y,
        group=group,
        treatment_start=int(treatment_start),
        unit_effect=unit_effect,
        true_att=float(att),
    )


@dataclass(frozen=True)
class IVDataset:
    """One simulated study with an unmeasured confounder and an instrument.

    Attributes:
        Z: instruments, shape (n, n_instruments). Each is a fair coin flip
            (think of a randomised encouragement) that moves the treatment
            and touches the outcome only through it.
        X: measured covariates, shape (n, n_covariates). They affect both the
            treatment and the outcome, and belong in both stages.
        t: treatment dose, shape (n,). Continuous, not binary.
        y: observed outcome, shape (n,).
        confounder: the unmeasured confounder, shape (n,). Unobserved in a
            real study; kept here so tests can see it.
        true_effect: the change in ``y`` per unit of ``t``, the same for
            everyone.
    """

    Z: np.ndarray
    X: np.ndarray
    t: np.ndarray
    y: np.ndarray
    confounder: np.ndarray
    true_effect: float


def simulate_iv(
    n: int = 2_000,
    effect: float = 1.0,
    strength: float = 1.0,
    confounding: float = 1.0,
    n_instruments: int = 1,
    n_covariates: int = 2,
    noise: float = 1.0,
    seed: int | None = None,
) -> IVDataset:
    """Simulate a study that no covariate adjustment can fix, and an instrument.

    An unmeasured confounder ``u`` raises both the treatment dose and the
    outcome::

        t = strength * Z.sum(axis=1) + X @ g + confounding * u + v
        y = effect * t + X @ b + confounding * u + noise

    so regressing ``y`` on ``t`` and ``X`` is biased upward however many units
    there are. The instruments ``Z`` are coin flips that shift ``t`` by
    ``strength`` each and have no other route to ``y``, which is what an
    instrumental-variables estimator needs.

    ``strength`` is the first-stage coefficient on every instrument. Near 0
    the instruments are weak: they barely move the treatment, and the IV
    estimate becomes noisy and drifts back toward the biased regression.
    """
    if n < 10:
        raise ValueError("n must be at least 10")
    if n_instruments < 1:
        raise ValueError("n_instruments must be at least 1")
    if n_covariates < 0:
        raise ValueError("n_covariates must be non-negative")
    if noise < 0:
        raise ValueError("noise must be non-negative")

    rng = np.random.default_rng(seed)
    Z = rng.binomial(1, 0.5, size=(n, n_instruments)).astype(float)
    X = rng.normal(size=(n, n_covariates))
    u = rng.normal(size=n)
    treatment_weights = np.linspace(0.5, 0.25, n_covariates)
    outcome_weights = np.linspace(1.0, 0.5, n_covariates)

    t = strength * Z.sum(axis=1) + X @ treatment_weights + confounding * u + rng.normal(size=n)
    y = effect * t + X @ outcome_weights + confounding * u + rng.normal(scale=noise, size=n)
    return IVDataset(Z=Z, X=X, t=t, y=y, confounder=u, true_effect=float(effect))


@dataclass(frozen=True)
class HiddenConfounderDataset:
    """One simulated study with a binary outcome and a hidden binary confounder.

    Attributes:
        t: binary treatment indicator, shape (n,).
        y: binary outcome, shape (n,).
        confounder: the hidden confounder, 0 or 1, shape (n,). Unobserved in a
            real study; kept here so tests can see it.
        true_risk_ratio: what treatment multiplies everyone's risk by.
        rr_treatment: how many times more common one level of the confounder is
            in one treatment group than in the other, in the population.
        rr_outcome: how many times the confounder multiplies the risk.
        confounded_risk_ratio: what the raw comparison of the two groups
            converges to, in closed form.
    """

    t: np.ndarray
    y: np.ndarray
    confounder: np.ndarray
    true_risk_ratio: float
    rr_treatment: float
    rr_outcome: float
    confounded_risk_ratio: float


def simulate_hidden_confounder(
    n: int = 5_000,
    risk_ratio: float = 1.0,
    treated_if_exposed: float = 0.8,
    treated_if_unexposed: float = 0.2,
    rr_outcome: float = 3.0,
    base_risk: float = 0.1,
    seed: int | None = None,
) -> HiddenConfounderDataset:
    """Simulate a binary outcome whose only confounder is never observed.

    Half the units carry a hidden trait ``u``. Carriers are treated with
    probability ``treated_if_exposed`` and the rest with
    ``treated_if_unexposed``; the outcome has risk::

        P(y = 1) = base_risk * risk_ratio ** t * rr_outcome ** u

    With the default ``risk_ratio = 1`` the treatment does nothing, and any
    difference between the groups is the confounder's work.
    """
    if n < 10:
        raise ValueError("n must be at least 10")
    if not (0 < treated_if_exposed < 1 and 0 < treated_if_unexposed < 1):
        raise ValueError("treatment probabilities must be strictly between 0 and 1")
    if risk_ratio <= 0:
        raise ValueError("risk_ratio must be positive")
    if rr_outcome < 1:
        raise ValueError("rr_outcome must be at least 1")
    if not 0 < base_risk * max(risk_ratio, 1.0) * rr_outcome <= 1:
        raise ValueError("base_risk is out of range: some unit's risk would not be in (0, 1]")

    rng = np.random.default_rng(seed)
    u = rng.binomial(1, 0.5, size=n)
    t = rng.binomial(1, np.where(u == 1, treated_if_exposed, treated_if_unexposed))
    y = rng.binomial(1, base_risk * risk_ratio**t * rr_outcome**u)

    # Share of carriers among the treated and among the controls.
    a, b = treated_if_exposed, treated_if_unexposed
    share1 = a / (a + b)
    share0 = (1 - a) / (2 - a - b)
    ratios = (share1 / share0, (1 - share1) / (1 - share0))
    inflation = (1 + (rr_outcome - 1) * share1) / (1 + (rr_outcome - 1) * share0)
    return HiddenConfounderDataset(
        t=t,
        y=y,
        confounder=u,
        true_risk_ratio=float(risk_ratio),
        rr_treatment=float(max(*ratios, 1 / ratios[0], 1 / ratios[1])),
        rr_outcome=float(rr_outcome),
        confounded_risk_ratio=float(risk_ratio * inflation),
    )


@dataclass(frozen=True)
class HeterogeneousDataset(Dataset):
    """A ``Dataset`` where the effect differs between units.

    ``true_ate`` is the average effect in the population; the average over
    the units drawn is ``effect.mean()``.

    Attributes:
        effect: each unit's own treatment effect, shape (n,). Unobserved in a
            real study, where only one of the two outcomes is ever seen.
    """

    effect: np.ndarray


def simulate_heterogeneous(
    n: int = 2000,
    ate: float = 1.0,
    modification: float = 1.0,
    confounding: float = 1.0,
    treatment_offset: float = -1.0,
    n_covariates: int = 3,
    noise: float = 1.0,
    seed: int | None = None,
) -> HeterogeneousDataset:
    """Simulate a study where the first covariate changes the effect.

    The design is that of ``simulate_confounded`` with an effect that depends
    on ``X[:, 0]``::

        effect = ate + modification * X[:, 0]
        y = effect * t + X @ b + noise
        propensity = sigmoid(treatment_offset + confounding * X @ a)

    The covariates have mean 0, so the population average effect is ``ate``.
    With ``modification`` as large as ``ate``, the treatment harms the units
    whose first covariate is below -1.

    A negative ``treatment_offset`` makes the treated the smaller group. That
    matters for methods that assume one constant effect: they average the
    effects with most weight where treated and controls overlap best, and
    with an offset that is no longer the middle of the population.
    """
    if n < 2:
        raise ValueError("n must be at least 2")
    if n_covariates < 1:
        raise ValueError("n_covariates must be at least 1")
    if noise < 0:
        raise ValueError("noise must be non-negative")

    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_covariates))
    weights = np.linspace(1.0, 0.5, n_covariates)

    propensity = 1.0 / (1.0 + np.exp(-(treatment_offset + confounding * (X @ weights))))
    t = rng.binomial(1, propensity)
    effect = ate + modification * X[:, 0]
    y = effect * t + X @ weights + rng.normal(scale=noise, size=n)

    return HeterogeneousDataset(
        X=X, t=t, y=y, propensity=propensity, true_ate=float(ate), effect=effect
    )


@dataclass(frozen=True)
class StudyDataset:
    """One simulated study with enough in it to run every estimator.

    Attributes:
        X: measured covariates, shape (n, n_covariates). They confound.
        z: a randomised encouragement, 0 or 1, shape (n,). It makes treatment
            more likely and has no other route to the outcome.
        t: binary treatment indicator, shape (n,). Treatment runs from
            ``treatment_start`` on.
        y: outcomes, shape (n, n_periods), one column per period.
        treatment_start: first treated period.
        confounder: a second kind of confounder, fixed over time and never
            measured, shape (n,). Unobserved in a real study; kept here so an
            analysis can be repeated with it to see what it was doing.
        true_effect: the effect of treatment on every unit in every period
            from ``treatment_start`` on, so it is the ATE and the ATT.
    """

    X: np.ndarray
    z: np.ndarray
    t: np.ndarray
    y: np.ndarray
    treatment_start: int
    confounder: np.ndarray
    true_effect: float


def simulate_study(
    n: int = 5_000,
    effect: float = 1.0,
    hidden: float = 1.0,
    encouragement: float = 1.5,
    n_periods: int = 6,
    treatment_start: int = 3,
    n_covariates: int = 3,
    noise: float = 1.0,
    seed: int | None = None,
) -> StudyDataset:
    """Simulate one study that every estimator in the package can be run on.

    It has measured covariates ``X``, an unmeasured trait ``u``, a randomised
    encouragement ``z``, and outcomes before and after treatment::

        P(t = 1) = sigmoid(X @ a + hidden * u + encouragement * (z - 0.5))
        y[i, k] = X_i @ b + hidden * u_i + l_k + effect * t_i * (k >= start) + noise

    with a shock ``l_k`` shared by all units in period ``k``. What each kind
    of estimator can do with it depends on ``hidden``:

    - Adjusting for ``X`` is enough only at ``hidden = 0``.
    - Difference-in-differences works at any value, because ``u`` and ``X``
      have the same influence in every period.
    - Instrumental variables work at any value, because ``z`` is random and
      reaches ``y`` only through ``t``.

    So with ``hidden`` other than 0, the estimators split by which assumption
    they make, not by how carefully they model the covariates.
    """
    if n < 10:
        raise ValueError("n must be at least 10")
    if n_covariates < 1:
        raise ValueError("n_covariates must be at least 1")
    if n_periods < 2:
        raise ValueError("n_periods must be at least 2")
    if not 1 <= treatment_start <= n_periods - 1:
        raise ValueError("treatment_start must leave at least one pre and one post period")
    if noise < 0:
        raise ValueError("noise must be non-negative")

    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_covariates))
    u = rng.normal(size=n)
    z = rng.binomial(1, 0.5, size=n)
    treatment_weights = np.linspace(0.6, 0.3, n_covariates)
    outcome_weights = np.linspace(1.0, 0.5, n_covariates)

    log_odds = X @ treatment_weights + hidden * u + encouragement * (z - 0.5)
    t = rng.binomial(1, 1.0 / (1.0 + np.exp(-log_odds)))
    periods = np.arange(n_periods)
    shocks = 0.3 * periods + rng.normal(scale=0.5, size=n_periods)
    y = (
        (X @ outcome_weights + hidden * u)[:, None]
        + shocks[None, :]
        + effect * t[:, None] * (periods >= treatment_start)[None, :]
        + rng.normal(scale=noise, size=(n, n_periods))
    )
    return StudyDataset(
        X=X,
        z=z,
        t=t,
        y=y,
        treatment_start=int(treatment_start),
        confounder=u,
        true_effect=float(effect),
    )
