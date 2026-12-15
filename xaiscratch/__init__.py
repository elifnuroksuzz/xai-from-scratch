"""Model explanation methods implemented from scratch with NumPy."""

from .shapley import exact_shapley, kernel_shap
from .lime import lime_tabular
from .permutation import permutation_importance
from .partial_dependence import partial_dependence, ice_curves
from .integrated_gradients import integrated_gradients
from .stability import attribution_stability

__all__ = [
    "exact_shapley",
    "kernel_shap",
    "lime_tabular",
    "permutation_importance",
    "partial_dependence",
    "ice_curves",
    "integrated_gradients",
    "attribution_stability",
]
