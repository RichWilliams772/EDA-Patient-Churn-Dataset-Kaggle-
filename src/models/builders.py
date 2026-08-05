"""Model builders for Logistic Regression, Random Forest, and XGBoost."""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from data.schema import RANDOM_STATE
from features.preprocess import build_feature_pipeline


def build_logistic_regression(**model_kwargs: Any) -> Pipeline:
    """Full train pipeline with balanced Logistic Regression."""
    defaults: dict[str, Any] = {
        "max_iter": 2000,
        "class_weight": "balanced",
        "random_state": RANDOM_STATE,
    }
    defaults.update(model_kwargs)
    return Pipeline(
        steps=[
            ("features_preprocess", build_feature_pipeline(scale_numeric=True)),
            ("model", LogisticRegression(**defaults)),
        ]
    )


def build_random_forest(**model_kwargs: Any) -> Pipeline:
    """Full train pipeline with class-balanced Random Forest."""
    defaults: dict[str, Any] = {
        "n_estimators": 300,
        "max_depth": 10,
        "random_state": RANDOM_STATE,
        "class_weight": "balanced",
        "n_jobs": -1,
    }
    defaults.update(model_kwargs)
    return Pipeline(
        steps=[
            ("features_preprocess", build_feature_pipeline(scale_numeric=True)),
            ("model", RandomForestClassifier(**defaults)),
        ]
    )


def build_xgboost(**model_kwargs: Any) -> Pipeline:
    """Full train pipeline with XGBoost classifier.

    ``scale_pos_weight`` should typically be set from the training label
    ratio (neg/pos). Callers may pass it via ``model_kwargs``.
    """
    defaults: dict[str, Any] = {
        "n_estimators": 300,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "random_state": RANDOM_STATE,
        "eval_metric": "logloss",
        "n_jobs": -1,
    }
    defaults.update(model_kwargs)
    return Pipeline(
        steps=[
            ("features_preprocess", build_feature_pipeline(scale_numeric=True)),
            ("model", XGBClassifier(**defaults)),
        ]
    )


def get_model_builders() -> dict[str, Any]:
    """Return name → builder callables for the supported estimators."""
    return {
        "logistic_regression": build_logistic_regression,
        "random_forest": build_random_forest,
        "xgboost": build_xgboost,
    }
