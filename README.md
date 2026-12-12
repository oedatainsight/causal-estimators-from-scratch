# causal-estimators-from-scratch

Causal effect estimators written out in plain NumPy, each one tested against
simulated data where the true effect is known.

Libraries like DoWhy and EconML are what I reach for in real work. This repo is
the other half: writing each estimator by hand to be sure I know what it
assumes, and checking that it recovers a known truth when the assumptions hold
and fails in the expected way when they don't.

## Install

```bash
pip install -e ".[dev]"
pytest -q
```

## Example

```python
from causal_estimators import (
    simulate_confounded,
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
```

Set `confounding=0.0` and the same estimator is unbiased, because treatment is
then a fair coin flip.

## What's here

| Estimator | Assumes | Status |
| --- | --- | --- |
| Difference in means | Randomised treatment | Done |
| Regression adjustment | No unmeasured confounding; outcome linear in the covariates | Done |
| Inverse propensity weighting (Horvitz-Thompson, Hajek) | No unmeasured confounding; overlap; a correct propensity model | Done |

Supporting pieces:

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

See [ROADMAP.md](ROADMAP.md) for what comes next.

## Conventions

- Every estimator returns an `Estimate` with a value, a standard error and a
  95% interval.
- Every estimator has a test that recovers a known effect, and a coverage test
  showing its interval contains the truth about as often as it claims.
- Only NumPy at runtime.

## License

MIT
