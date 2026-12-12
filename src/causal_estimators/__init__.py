"""Causal effect estimators from scratch, tested against known truths."""

from .estimators import (
    Estimate,
    difference_in_means,
    inverse_propensity_weighting,
    regression_adjustment,
)
from .logistic import LogisticFit, fit_logistic, sigmoid
from .simulate import Dataset, simulate_confounded

__all__ = [
    "Dataset",
    "Estimate",
    "LogisticFit",
    "difference_in_means",
    "fit_logistic",
    "inverse_propensity_weighting",
    "regression_adjustment",
    "sigmoid",
    "simulate_confounded",
]
__version__ = "0.1.0"
