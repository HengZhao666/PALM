"""
Laplace Noise Optimization Package

This package implements an optimization solver for finding optimal noise scales
in a privacy-preserving mechanism. The optimization problem minimizes the sum
of noise scales while ensuring privacy constraints are satisfied.
"""

from .optimizer import optimize_noise, compare_with_baseline
from .utils import (
    log_sum_exp,
    compute_weight_differences,
    compute_constraint_value,
    validate_solution,
    compute_uniform_baseline
)
from .plot import (
    plot_objective_vs_epsilon,
    plot_noise_scales,
    plot_constraint_violations
)

__version__ = '0.1.0' 