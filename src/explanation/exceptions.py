"""Exceptions for the SHAP explanation layer."""

from __future__ import annotations


class UnsupportedModelError(ValueError):
    """Raised when the fitted estimator has no supported SHAP explainer.

    Supported estimators: ``LogisticRegression``, ``RandomForestClassifier``,
    and ``XGBClassifier``. Other types fail closed with this error instead of
    inventing attributions.
    """

