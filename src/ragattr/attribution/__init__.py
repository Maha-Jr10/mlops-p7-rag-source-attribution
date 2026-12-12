"""Passage level attribution methods. Each takes a CountingView `v` (callable on a coalition)."""
from .beta_shapley import beta_shapley, beta_shapley_exact
from .context_cite import context_cite
from .exact import exact_shapley
from .interaction import interaction_matrix
from .kernel_shap import kernel_shap
from .loo import leave_one_out
from .monte_carlo import monte_carlo_shapley
from .tmc import tmc_shapley

METHODS = ("exact", "loo", "monte_carlo", "kernel_shap", "tmc", "beta_shapley", "context_cite")
__all__ = ["METHODS", "beta_shapley", "beta_shapley_exact", "context_cite", "exact_shapley", "interaction_matrix",
           "kernel_shap", "leave_one_out", "monte_carlo_shapley", "tmc_shapley"]
