"""Causal effect estimators from scratch, tested against known truths."""

from .balance import BalanceTable, balance_table, standardized_mean_differences
from .bootstrap import BootstrapEstimate, bootstrap
from .compare import METHODS, Comparison, ComparisonRow, compare
from .did import EventStudy, difference_in_differences, event_study
from .estimators import (
    Estimate,
    aipw,
    difference_in_means,
    inverse_propensity_weighting,
    regression_adjustment,
)
from .heterogeneity import EffectModel, s_learner, t_learner
from .iv import (
    IVEstimate,
    WeakInstrumentWarning,
    first_stage_f,
    two_stage_least_squares,
    wald_estimate,
)
from .logistic import LogisticFit, fit_logistic, sigmoid
from .matching import MatchingEstimate, propensity_score_matching
from .overlap import (
    OverlapSummary,
    PropensityHistogram,
    effective_sample_size,
    ipw_weights,
    overlap_summary,
    propensity_histogram,
    trim_mask,
)
from .sensitivity import (
    EValue,
    OmittedConfounderBound,
    RiskRatio,
    confounding_bias_factor,
    e_value,
    omitted_confounder_bound,
    partial_r2,
    risk_ratio,
)
from .simulate import (
    Dataset,
    HeterogeneousDataset,
    HiddenConfounderDataset,
    IVDataset,
    MisspecifiedDataset,
    PanelDataset,
    simulate_confounded,
    simulate_heterogeneous,
    simulate_hidden_confounder,
    simulate_iv,
    simulate_misspecified,
    simulate_panel,
)

__all__ = [
    "METHODS",
    "BalanceTable",
    "BootstrapEstimate",
    "Comparison",
    "ComparisonRow",
    "Dataset",
    "EValue",
    "EffectModel",
    "Estimate",
    "EventStudy",
    "HeterogeneousDataset",
    "HiddenConfounderDataset",
    "IVDataset",
    "IVEstimate",
    "LogisticFit",
    "MatchingEstimate",
    "MisspecifiedDataset",
    "OmittedConfounderBound",
    "OverlapSummary",
    "PanelDataset",
    "PropensityHistogram",
    "RiskRatio",
    "WeakInstrumentWarning",
    "aipw",
    "balance_table",
    "bootstrap",
    "compare",
    "confounding_bias_factor",
    "difference_in_differences",
    "difference_in_means",
    "e_value",
    "effective_sample_size",
    "event_study",
    "first_stage_f",
    "fit_logistic",
    "inverse_propensity_weighting",
    "ipw_weights",
    "omitted_confounder_bound",
    "overlap_summary",
    "partial_r2",
    "propensity_histogram",
    "propensity_score_matching",
    "regression_adjustment",
    "risk_ratio",
    "s_learner",
    "sigmoid",
    "simulate_confounded",
    "simulate_heterogeneous",
    "simulate_hidden_confounder",
    "simulate_iv",
    "simulate_misspecified",
    "simulate_panel",
    "standardized_mean_differences",
    "t_learner",
    "trim_mask",
    "two_stage_least_squares",
    "wald_estimate",
]
__version__ = "0.1.0"
