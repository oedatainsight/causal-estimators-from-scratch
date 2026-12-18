"""Causal effect estimators from scratch, tested against known truths."""

from .balance import BalanceTable, balance_table, standardized_mean_differences
from .did import EventStudy, difference_in_differences, event_study
from .estimators import (
    Estimate,
    aipw,
    difference_in_means,
    inverse_propensity_weighting,
    regression_adjustment,
)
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
from .simulate import (
    Dataset,
    IVDataset,
    MisspecifiedDataset,
    PanelDataset,
    simulate_confounded,
    simulate_iv,
    simulate_misspecified,
    simulate_panel,
)

__all__ = [
    "BalanceTable",
    "Dataset",
    "Estimate",
    "EventStudy",
    "IVDataset",
    "IVEstimate",
    "LogisticFit",
    "MatchingEstimate",
    "MisspecifiedDataset",
    "OverlapSummary",
    "PanelDataset",
    "PropensityHistogram",
    "WeakInstrumentWarning",
    "aipw",
    "balance_table",
    "difference_in_differences",
    "difference_in_means",
    "effective_sample_size",
    "event_study",
    "first_stage_f",
    "fit_logistic",
    "inverse_propensity_weighting",
    "ipw_weights",
    "overlap_summary",
    "propensity_histogram",
    "propensity_score_matching",
    "regression_adjustment",
    "sigmoid",
    "simulate_confounded",
    "simulate_iv",
    "simulate_misspecified",
    "simulate_panel",
    "standardized_mean_differences",
    "trim_mask",
    "two_stage_least_squares",
    "wald_estimate",
]
__version__ = "0.1.0"
