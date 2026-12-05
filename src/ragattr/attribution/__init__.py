"""Passage level attribution methods. Each takes a CountingView `v` (callable on a coalition)."""
from .exact import exact_shapley
from .kernel_shap import kernel_shap
from .loo import leave_one_out
from .monte_carlo import monte_carlo_shapley

METHODS = ("exact", "loo", "monte_carlo", "kernel_shap")
__all__ = ["METHODS", "exact_shapley", "kernel_shap", "leave_one_out", "monte_carlo_shapley"]
