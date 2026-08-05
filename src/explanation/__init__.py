"""SHAP-based model explanation API.

Explanations describe how the fitted model uses features. They are not
clinical interpretations, diagnoses, or treatment recommendations.
"""

from explanation.exceptions import UnsupportedModelError
from explanation.plotting import save_global_importance_plot, save_local_explanation_plot
from explanation.service import (
    ExplanationService,
    GlobalImportance,
    LocalExplanation,
    SUPPORTED_MODELS,
    is_supported_estimator,
)

__all__ = [
    "SUPPORTED_MODELS",
    "ExplanationService",
    "GlobalImportance",
    "LocalExplanation",
    "UnsupportedModelError",
    "is_supported_estimator",
    "save_global_importance_plot",
    "save_local_explanation_plot",
]
