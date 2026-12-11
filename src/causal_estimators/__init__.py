"""Causal effect estimators from scratch, tested against known truths."""

from .estimators import Estimate, difference_in_means, regression_adjustment
from .simulate import Dataset, simulate_confounded

__all__ = [
    "Dataset",
    "Estimate",
    "difference_in_means",
    "regression_adjustment",
    "simulate_confounded",
]
__version__ = "0.1.0"
