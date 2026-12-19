# Roadmap

Each item is one estimator (or one piece of supporting machinery) with tests
that check it against simulated data where the true effect is known.

- [x] Simulator with a known average treatment effect and tunable confounding
- [x] Difference in means (the baseline, and why it fails under confounding)
- [x] Regression adjustment with robust standard errors
- [x] Logistic regression fitted by Newton's method (for propensity scores)
- [x] Inverse propensity weighting (Horvitz-Thompson and Hajek)
- [x] Overlap diagnostics: propensity histograms, effective sample size, trimming
- [x] Covariate balance table (standardised mean differences before and after weighting)
- [x] Doubly robust estimator (AIPW)
- [x] Nearest-neighbour matching on the propensity score
- [x] Simulator with a misspecified outcome model, to show where each estimator breaks
- [x] Difference-in-differences with a panel simulator and a parallel-trends check
- [x] Instrumental variables (Wald and two-stage least squares) with a weak-instrument warning
- [x] Sensitivity analysis: E-values for a risk ratio
- [x] Sensitivity analysis: a simple omitted-confounder bound for regression
- [ ] Heterogeneous effects: T-learner and S-learner on a simulator with effect modification
- [ ] Bootstrap confidence intervals as an alternative to the analytic ones
- [ ] `compare` command that runs every estimator on one dataset and prints a table
- [ ] Worked notebook: one dataset, every estimator, what each one assumes
