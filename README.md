# causal-estimators-from-scratch

Causal effect estimators written out in plain NumPy, each one tested against
simulated data where the true effect is known.

Libraries like DoWhy and EconML are what I reach for in real work. This repo is
the other half: writing each estimator by hand to be sure I know what it
assumes, and checking that it recovers a known truth when the assumptions hold
and fails in the expected way when they don't.

**Contents:**
[Worked notebook](#worked-notebook) ·
[Estimators](#whats-here) ·
[Varying effects](#who-benefits-the-t-learner-and-the-s-learner) ·
[Panel data](#panel-data-difference-in-differences) ·
[Instruments](#unmeasured-confounders-instrumental-variables) ·
[Sensitivity](#how-strong-would-an-unmeasured-confounder-have-to-be) ·
[Where each breaks](#where-each-estimator-breaks) ·
[Compare command](#every-estimator-at-once-compare) ·
[Supporting pieces](#supporting-pieces)

## Install

```bash
pip install -e ".[dev]"
pytest -q
```

## Example

```python
from causal_estimators import (
    simulate_confounded,
    aipw,
    difference_in_means,
    inverse_propensity_weighting,
    regression_adjustment,
)

data = simulate_confounded(n=20_000, ate=1.0, confounding=1.0, seed=2)
naive = difference_in_means(data.t, data.y)

print(data.true_ate)   # 1.0
print(naive.value)     # well above 1.0: the groups differ before treatment
print(naive.ci)

adjusted = regression_adjustment(data.X, data.t, data.y)
print(adjusted.value)  # close to 1.0
print(adjusted.ci)     # covers 1.0

weighted = inverse_propensity_weighting(data.X, data.t, data.y)
print(weighted.value)  # close to 1.0, without modelling the outcome
print(weighted.ci)     # covers 1.0, wider than the regression interval

robust = aipw(data.X, data.t, data.y)
print(robust.value)    # close to 1.0, using both models
print(robust.ci)       # covers 1.0, narrower than the weighting interval
```

Set `confounding=0.0` and the same estimator is unbiased, because treatment is
then a fair coin flip.

## Worked notebook

[One dataset, every estimator](notebooks/one_dataset_every_estimator.ipynb)
runs everything here on a single simulated study and says what each estimator
assumed. One confounder is never measured, so the methods that adjust for
covariates agree with each other on the wrong answer, while
difference-in-differences and instrumental variables recover the right one.
The outputs are saved in the file, so it can be read on GitHub without running
it, and the tests re-run it and check that they still match.

The data comes from `simulate_study`, which has measured covariates, a hidden
confounder, a randomised encouragement and outcomes before and after treatment.

## What's here

| Estimator | Function | Assumes |
| --- | --- | --- |
| Difference in means | `difference_in_means` | Randomised treatment |
| Regression adjustment | `regression_adjustment` | No unmeasured confounding; outcome linear in the covariates |
| Inverse propensity weighting (Horvitz-Thompson, Hajek) | `inverse_propensity_weighting` | No unmeasured confounding; overlap; a correct propensity model |
| Doubly robust (AIPW) | `aipw` | No unmeasured confounding; overlap; a correct outcome model or a correct propensity model |
| Nearest-neighbour matching on the propensity score (ATE, ATT) | `propensity_score_matching` | No unmeasured confounding; overlap; a correct propensity model |
| T-learner and S-learner (effects that vary with the covariates) | `t_learner`, `s_learner` | No unmeasured confounding; overlap; outcome linear in the covariates within each arm |
| Difference-in-differences (ATT, panel data) | `difference_in_differences` | Parallel trends: without treatment, both groups would have changed by the same amount |
| Instrumental variables (Wald, two-stage least squares) | `wald_estimate`, `two_stage_least_squares` | An instrument that moves the treatment, reaches the outcome only through it, and is as good as random |

`aipw` combines the two approaches above: arm-by-arm outcome regressions,
corrected by the propensity-weighted residuals. It stays on target when either
model is right. The tests show each half: hand it a deliberately wrong
propensity (a coin flip) on linear data and it still recovers the effect; give
it an S-shaped outcome that a straight line cannot fit and the fitted
propensity rescues it, while plain regression adjustment is off by about a
quarter of the effect. With both models wrong it is biased like anything else.

`propensity_score_matching` pairs each unit with the units in the other group
whose propensity score is closest (with replacement, on the log-odds scale)
and uses their outcomes as the missing potential outcome. It answers either
question: `estimand="ate"` for everyone, `estimand="att"` for the units that
were treated. The tests use a study where the effect grows with a confounder,
so the two truths are about 0.4 apart, and each estimand lands on its own.

```python
from causal_estimators import propensity_score_matching

matched = propensity_score_matching(data.X, data.t, data.y)
print(matched.value)   # close to 1.0
print(matched.ci)      # covers 1.0, wider than the AIPW interval

poor = simulate_confounded(n=2_000, confounding=2.5, seed=0)
strict = propensity_score_matching(poor.X, poor.t, poor.y, caliper=0.1)
print(strict.n_dropped)  # units with no match within 0.1 sd of the log-odds
```

A caliper refuses matches that are too far apart instead of forcing them.
With poor overlap that roughly halves the spread of the estimate in the
tests, at the price of answering for the matched units only. The standard
error is the Abadie-Imbens one for matching with replacement and treats the
propensity score as known.

## Who benefits: the T-learner and the S-learner

The estimators above give one number for everyone. `t_learner` and
`s_learner` estimate the effect as a function of the covariates: they predict
each unit's outcome with and without treatment and subtract. The T-learner
fits two regressions, one per arm. The S-learner fits one, with treatment as a
feature, and the effect varies only with the columns named as `modifiers`.

```python
from causal_estimators import s_learner, simulate_heterogeneous, t_learner

varied = simulate_heterogeneous(n=20_000, ate=1.0, modification=1.0, seed=1)
model = t_learner(varied.X, varied.t, varied.y)
people = [[-2, 0, 0], [0, 0, 0], [2, 0, 0]]
print(model.predict(people))   # close to -1, 1 and 3: some are harmed
print(model.interval(people))  # lower and upper ends, one per row
print(model.ate.value)         # close to 1.0

flat = s_learner(varied.X, varied.t, varied.y)
print(flat.predict(people))    # about 1.29 three times
named = s_learner(varied.X, varied.t, varied.y, modifiers=[0])
print(named.predict(people))   # close to -1, 1 and 3 again
```

With no modifiers the S-learner is regression adjustment, and the tests check
that it misses twice here: it cannot show that the effect varies, and its
single number is not the average effect either. It weights units by how well
treated and controls overlap, and in this study that favours the units who
gain more. With every column as a modifier it gives the T-learner's
predictions. With only the right one it is more precise than the T-learner;
with the wrong one it reports no variation along the column that matters.

Both assume no unmeasured confounding, overlap, and outcomes linear in the
covariates within each arm. The intervals are for the average effect among
units with those covariates, not for one person's effect, and they are
pointwise: look at enough of them and some will miss.

## Panel data: difference-in-differences

Every estimator above needs the confounders to be measured. With the same
units observed before and after treatment, `difference_in_differences`
compares each unit with its own past instead, so anything fixed about a unit
cancels whether it was measured or not. It estimates the effect on the
treated: their change from the pre periods to the post periods, minus the
controls' change over the same time.

```python
from causal_estimators import difference_in_differences, simulate_panel

panel = simulate_panel(n_units=5_000, att=1.0, selection=1.5, seed=1)
print(panel.y.shape)   # (5000, 6): units by periods, treatment from period 3

after = difference_in_means(panel.group, panel.y[:, -1])
print(after.value)     # well above 1.0: the treated group started higher

did = difference_in_differences(panel.y, panel.group, panel.treatment_start)
print(did.value)       # close to 1.0
print(did.ci)          # covers 1.0
```

In `simulate_panel` each unit has a fixed level that is never observed, and
units with higher levels are more likely to be treated (`selection`). The
standard error treats each unit's change as one observation, which is what
clustering by unit does in the regression version; the tests check that the
estimate equals the two-way fixed-effects coefficient and that the interval
covers the truth about 95% of the time.

The assumption is parallel trends. Set `trend_gap=0.1` and the treated group
drifts 0.1 a period away from the controls on its own; the estimate is then
off by 0.1 times half the number of periods, and the tests check that amount.

`event_study` is the usual check. It reports, for every period, how far the
gap between the groups has moved since the last period before treatment.
Before treatment those gaps should be zero up to noise; a joint Wald test
says whether they are, with a chi-square p-value computed in plain Python.

```python
from causal_estimators import event_study

drifting = simulate_panel(n_units=20_000, trend_gap=0.1, seed=2)
study = event_study(drifting.y, drifting.group, drifting.treatment_start)
print(study)                    # one row per period, the reference row marked
print(study.values[study.pre])  # close to -0.2 and -0.1: the drift shows early
print(study.pretrend_p_value)   # below 0.001
```

Passing the check is weaker evidence than failing it. In the tests the same
0.1 drift, which moves the estimate by a third of the true effect, is caught
only about half the time with 1,000 units, and almost always with 5,000. And
parallel trends before treatment say nothing certain about after.

## Unmeasured confounders: instrumental variables

When a confounder was never measured and does change over time, neither
adjustment nor differencing removes it. An instrument is a variable that
moves the treatment, has no other route to the outcome, and is as good as
randomly assigned, such as a randomised encouragement. Two-stage least
squares keeps only the part of the treatment the instruments explain, and
that part is free of the confounder.

```python
from causal_estimators import simulate_iv, two_stage_least_squares, wald_estimate

study = simulate_iv(n=20_000, effect=1.0, confounding=1.0, seed=1)

naive = two_stage_least_squares(study.t, study.t, study.y, study.X)
print(naive.value)     # well above 1.0: t as its own instrument is plain regression

iv = two_stage_least_squares(study.Z, study.t, study.y, study.X)
print(iv.value)        # close to 1.0
print(iv.ci)           # covers 1.0
print(iv.first_stage_f)

wald = wald_estimate(study.Z[:, 0], study.t, study.y)
print(wald.value)      # close to 1.0: change in y over change in t across z
```

In `simulate_iv` an unmeasured confounder raises both the treatment dose and
the outcome, so a regression of `y` on `t` and `X` overshoots, and the tests
check that more data does not shrink that bias. The instruments are coin
flips that shift the dose by `strength` each. `wald_estimate` is the
one-binary-instrument case, the effect of `z` on `y` divided by its effect on
`t`; the tests check it equals two-stage least squares there. Both intervals
cover the truth about 95% of the time in the tests.

Only one of the three assumptions can be checked from the data: that the
instruments move the treatment. `first_stage_f` tests that, and both
estimators raise a `WeakInstrumentWarning` when it is below 10. The warning
matters. With ten instruments that each barely move the dose, the tests show
two-stage least squares drifting back toward the confounded regression,
keeping more than half of its bias, and its intervals covering the truth
less than 90% of the time. The other two assumptions, no other route to the
outcome and no link to the confounder, have to be argued rather than tested.

## How strong would an unmeasured confounder have to be?

"No unmeasured confounding" cannot be tested, but it can be put on a scale:
how badly would it have to fail before the conclusion changed?

For a binary outcome, `e_value` answers with a single number. It is the
smallest risk ratio a hidden confounder would need with both the treatment
and the outcome to produce the observed ratio when the treatment does nothing.

```python
from causal_estimators import e_value, risk_ratio, simulate_hidden_confounder

hidden = simulate_hidden_confounder(n=50_000, risk_ratio=1.0, seed=1)
observed = risk_ratio(hidden.t, hidden.y)
print(observed.value)            # about 1.87, though the treatment does nothing
print(observed.ci)               # nowhere near 1

needed = e_value(observed)
print(needed.point)              # about 3.2: what a confounder would need
print(needed.interval)           # about 3.0: to bring the interval to 1
print(hidden.rr_treatment)       # 4.0: the hidden one clears it
print(hidden.rr_outcome)         # 3.0
```

A confounder with both associations below the E-value cannot explain the
result on its own. One that clears it could, which is not the same as did.
`confounding_bias_factor` is the bound underneath: the most a confounder of a
given strength can inflate a risk ratio. The tests check that no confounder
in a grid of simulated ones beats the bound, and that it is reached when
every treated unit carries the confounder.

For `regression_adjustment`, `omitted_confounder_bound` asks the same question
in partial R-squareds: the share of the leftover variation in the treatment,
and in the outcome, that the missing covariate would explain. Here the
strongest confounder is hidden on purpose:

```python
import numpy as np
from causal_estimators import omitted_confounder_bound, partial_r2

hidden, measured = data.X[:, 0], data.X[:, 1:]
bound = omitted_confounder_bound(measured, data.t, data.y)
print(bound.estimate.value)      # about 1.8, the true effect is 1.0
print(bound.robustness_value)    # about 0.46: needed on both sides to reach zero
print(bound.covariate_r2)        # the measured covariates' own two figures

on_t = partial_r2(data.t, hidden, measured)
on_y = partial_r2(data.y, hidden, np.column_stack([data.t, measured]))
print(bound.worst_case(on_t, on_y).ci)  # covers 1.0
```

For one omitted covariate the formula is an identity, not an approximation:
the tests check that it gives the estimate and standard error of the full
regression exactly. For several it is an upper limit. The robustness value
says this effect would not vanish entirely unless the hidden confounder
explained 46% of what is left on each side. It does not say the estimate is
right, and here it is off by 0.8.

## Where each estimator breaks

`simulate_misspecified` adds an S-shaped term in one covariate to the true
outcome model, the true treatment model, or both. Every confounder is still
measured; only the straight-line shape the estimators assume is wrong. Over
40 simulated studies of 5,000 units, with the tests checking each cell:

| True shape is curved in | Regression | IPW (Hajek) | Matching | AIPW |
| --- | --- | --- | --- | --- |
| Neither model | fine | fine | fine | fine |
| Outcome only | biased | fine | fine | fine |
| Treatment only | fine | biased | biased | fine |
| Both | biased | biased | biased | biased |

"Fine" means an average error under 0.04 on a true effect of 1.0.

```python
from causal_estimators import simulate_misspecified

curved = simulate_misspecified(n=50_000, seed=1)     # both models curved
wrong = aipw(curved.X, curved.t, curved.y)
print(wrong.covers(curved.true_ate))                 # False, with a small se

right = aipw(curved.features, curved.t, curved.y)    # X plus the curved term
print(right.covers(curved.true_ate))                 # True
```

A confidence interval accounts for noise, not for a wrong model: more data
only narrows it around the wrong number. Set `outcome_curve=0.0` or
`treatment_curve=0.0` to make that model right again.

## Every estimator at once: `compare`

`compare` runs every estimator that takes covariates, a treatment and an
outcome on the same data, with default settings, and lines the answers up.
It is also a command:

```bash
causal-estimators compare study.csv --treatment treated --outcome spend
causal-estimators compare --simulate --n 2000 --confounding 2.5 --seed 0
```

The CSV file needs a header row and numbers only; the covariates are every
other column unless `--covariates` names them, and `--methods` picks a subset.
With `--simulate` the data comes from `simulate_confounded` and the true
effect is known, so the table says which intervals cover it. That second
command, a study with poor overlap, prints:

```
method                  target   estimate       se        95% interval  covers
difference in means     ATE         2.891    0.061      [2.772, 3.010]      no
regression adjustment   ATE         1.015    0.064      [0.889, 1.141]     yes
IPW (Hajek)             ATE         1.429    0.126      [1.182, 1.677]      no
IPW (Horvitz-Thompson)  ATE         1.378    0.085      [1.211, 1.545]      no
AIPW (doubly robust)    ATE         1.101    0.085      [0.935, 1.267]     yes
propensity matching     ATE         1.308    0.154      [1.007, 1.610]      no
propensity matching     ATT         1.320    0.258      [0.813, 1.826]     yes
T-learner (average)     ATE         1.014    0.065      [0.887, 1.140]     yes
2000 units; true effect 1
```

Here the outcome really is linear, so the estimators that model it hold up,
and the ones that lean on the propensity score alone struggle with a few
huge weights or poor matches. The tests check that the adjusting estimators
agree within 0.05 of each other in a large study with moderate confounding,
and that with poor overlap they spread at least three times as far apart as
with good overlap. With real data there is no `covers`
column: disagreement says which assumption to look at, not which answer is
right.

```python
from causal_estimators import compare

table = compare(data.X, data.t, data.y, truth=data.true_ate)
print(table)
print(table["aipw"].ci)  # each row's Estimate, by method name
print(table.spread)      # largest minus smallest ATE estimate
```

The S-learner is left out because with no modifiers it is regression
adjustment, and difference-in-differences and instrumental variables are left
out because they need panel data or an instrument. An estimator that cannot
run on the data, such as AIPW with fewer treated units than regression
coefficients, gets a row saying why instead of stopping the others, and any
warning it raised, such as perfect separation in the propensity model, is
listed under the table.

## Supporting pieces

- `simulate_confounded` generates a study with a known effect and a known
  propensity score.
- `fit_logistic` is logistic regression by Newton's method, used for the
  propensity score. It warns instead of returning a quiet answer when the
  covariates separate the treated from the controls perfectly.

```python
from causal_estimators import fit_logistic

fit = fit_logistic(data.X, data.t)
propensity = fit.predict_proba(data.X)  # close to data.propensity
```

- Overlap diagnostics, for checking a weighted estimate before trusting it:
  `propensity_histogram` bins the propensities of each group (print it for a
  back-to-back text plot), `effective_sample_size` says how many equally
  weighted units the weighted sample is worth, `overlap_summary` collects the
  headline numbers, and `trim_mask` picks out the units inside a propensity
  range.

```python
from causal_estimators import overlap_summary, propensity_histogram, trim_mask

poor = simulate_confounded(n=5_000, confounding=2.0, seed=4)
print(propensity_histogram(poor.t, poor.propensity))
summary = overlap_summary(poor.t, poor.propensity)
print(summary.ess_treated, summary.n_treated)  # far fewer effective units than units

keep = trim_mask(poor.propensity)              # propensity in [0.1, 0.9]
trimmed = inverse_propensity_weighting(
    None, poor.t[keep], poor.y[keep], propensity=poor.propensity[keep]
)
```

Trimming changes the question to "the effect among the units that were kept".
In this simulator the effect is the same for everyone, so the answer does not
move; in general it can.

- `balance_table` checks whether the weighting did its job: standardised mean
  differences between treated and controls for each covariate, before and
  after weighting, with anything still above 0.1 flagged. It never looks at
  the outcome.

```python
from causal_estimators import balance_table

print(balance_table(data.X, data.t, names=["age", "income", "visits"]))
# covariate    before     after
# age           0.803     0.005
# income        0.590    -0.008
# visits        0.369    -0.000
# * weighted difference above 0.1
```

Balance on the measured covariates says nothing about confounders that were
never measured.

- `bootstrap` gives any estimator an interval by resampling units with
  replacement and running it again, instead of relying on a derived standard
  error. That covers quantities with no formula in this package, such as a
  difference in medians.

```python
import numpy as np
from causal_estimators import bootstrap

again = bootstrap(aipw, data.X, data.t, data.y, n_resamples=500, seed=0)
print(again.se, robust.se)     # both about 0.018
print(again.ci)                # covers 1.0

def median_gap(t, y):
    return np.median(y[t == 1]) - np.median(y[t == 0])

trial = simulate_confounded(n=2_000, confounding=0.0, seed=3)
print(bootstrap(median_gap, trial.t, trial.y, seed=0).ci)  # covers 1.0
```

The interval can be `"percentile"` (the default), `"basic"` or `"normal"`.
Resampling measures noise, not bias: the tests bootstrap the naive comparison
under confounding and its interval still misses the truth. It is not valid
for nearest-neighbour matching, which should keep its analytic standard error.

[ROADMAP.md](ROADMAP.md) lists what was planned; all of it is done.

## Conventions

- Every estimator gives an `Estimate` with a value, a standard error and a 95%
  interval. The two learners return a model of the effect, with the average as
  its `.ate`.
- Every estimator has a test that recovers a known effect, and a coverage test
  showing its interval contains the truth about as often as it claims.
- The Python examples on this page are run by the tests in order, and the
  results marked "close to 1.0" or "covers 1.0" are checked.
- Only NumPy at runtime (the command line uses the standard library).

## License

MIT
