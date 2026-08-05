"""Reusable SHAP explanation service for fitted churn pipelines.

Attributions describe *model behavior* on transformed features. They are not
clinical findings and must not be treated as causal or diagnostic statements.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from explanation.exceptions import UnsupportedModelError

try:
    import shap
except ImportError as exc:  # pragma: no cover - exercised when shap missing
    shap = None  # type: ignore[assignment]
    _SHAP_IMPORT_ERROR = exc
else:
    _SHAP_IMPORT_ERROR = None


SUPPORTED_TREE_MODELS: tuple[type, ...] = (
    RandomForestClassifier,
    XGBClassifier,
)
SUPPORTED_LINEAR_MODELS: tuple[type, ...] = (LogisticRegression,)
SUPPORTED_MODELS: tuple[type, ...] = SUPPORTED_TREE_MODELS + SUPPORTED_LINEAR_MODELS


@dataclass(frozen=True)
class GlobalImportance:
    """Mean absolute SHAP values per feature (global importance)."""

    feature_names: tuple[str, ...]
    mean_abs_shap: np.ndarray
    explainer_type: str

    def as_dataframe(self) -> pd.DataFrame:
        """Return a sorted importance table (highest mean |SHAP| first)."""
        frame = pd.DataFrame(
            {
                "feature": list(self.feature_names),
                "mean_abs_shap": np.asarray(self.mean_abs_shap, dtype=float),
            }
        )
        return frame.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


@dataclass(frozen=True)
class LocalExplanation:
    """Per-feature SHAP values for a single prediction."""

    row_index: int
    feature_names: tuple[str, ...]
    shap_values: np.ndarray
    feature_values: np.ndarray
    base_value: float
    model_probability: float
    explainer_type: str

    def as_dataframe(self) -> pd.DataFrame:
        """Return feature contributions sorted by absolute SHAP magnitude."""
        frame = pd.DataFrame(
            {
                "feature": list(self.feature_names),
                "feature_value": np.asarray(self.feature_values, dtype=float),
                "shap_value": np.asarray(self.shap_values, dtype=float),
            }
        )
        frame["abs_shap"] = frame["shap_value"].abs()
        return frame.sort_values("abs_shap", ascending=False).reset_index(drop=True)


def is_supported_estimator(estimator: Any) -> bool:
    """Return True if ``estimator`` has a supported SHAP backend."""
    return isinstance(estimator, SUPPORTED_MODELS)


class ExplanationService:
    """Compute global and local SHAP explanations for a fitted churn pipeline.

    The service explains the final estimator on the *preprocessed* feature
    matrix produced by ``features_preprocess``. Callers must pass raw feature
    rows matching the training schema; transformation is handled internally.

    Parameters
    ----------
    pipeline:
        Fitted sklearn ``Pipeline`` with steps ``features_preprocess`` and
        ``model`` (as produced by ``models.builders``).
    background_data:
        Raw feature rows used as the SHAP background / reference set.
        Typically a sample of the training features.
    max_background:
        Cap on background rows for LinearExplainer (and Kernel fallbacks).
    """

    def __init__(
        self,
        pipeline: Pipeline,
        background_data: pd.DataFrame,
        *,
        max_background: int = 100,
    ) -> None:
        if shap is None:
            raise ImportError(
                "The 'shap' package is required for ExplanationService. "
                "Install with: pip install shap"
            ) from _SHAP_IMPORT_ERROR

        if not isinstance(pipeline, Pipeline):
            raise TypeError(f"Expected sklearn Pipeline, got {type(pipeline)!r}")
        if "features_preprocess" not in pipeline.named_steps:
            raise ValueError("Pipeline must contain a 'features_preprocess' step.")
        if "model" not in pipeline.named_steps:
            raise ValueError("Pipeline must contain a 'model' step.")

        self.pipeline = pipeline
        self.preprocessor: Pipeline = pipeline.named_steps["features_preprocess"]
        self.estimator = pipeline.named_steps["model"]
        self.max_background = max_background

        if not is_supported_estimator(self.estimator):
            raise UnsupportedModelError(
                f"SHAP explanations are not configured for estimator type "
                f"{type(self.estimator).__name__}. Supported: "
                + ", ".join(t.__name__ for t in SUPPORTED_MODELS)
            )

        bg = background_data
        if len(bg) > max_background:
            bg = bg.sample(n=max_background, random_state=42)
        self._background_raw = bg.reset_index(drop=True)
        self._background_matrix = self._transform(self._background_raw)
        self._feature_names = self._resolve_feature_names()
        self._explainer, self._explainer_type = self._build_explainer()

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Transformed feature names aligned with SHAP value columns."""
        return self._feature_names

    @property
    def explainer_type(self) -> str:
        """Name of the SHAP explainer backend in use."""
        return self._explainer_type

    def global_importance(self, X: pd.DataFrame) -> GlobalImportance:
        """Compute mean |SHAP| per feature over rows in ``X``.

        Parameters
        ----------
        X:
            Raw feature rows (same schema as training features).

        Returns
        -------
        GlobalImportance
            Global attribution summary. Values reflect model sensitivity on
            this sample, not clinical importance.
        """
        matrix = self._transform(X)
        shap_values = self._positive_class_shap(matrix)
        mean_abs = np.mean(np.abs(shap_values), axis=0)
        return GlobalImportance(
            feature_names=self._feature_names,
            mean_abs_shap=np.asarray(mean_abs, dtype=float),
            explainer_type=self._explainer_type,
        )

    def explain_instance(
        self,
        X: pd.DataFrame,
        *,
        row_index: int = 0,
    ) -> LocalExplanation:
        """Explain a single prediction with per-feature SHAP values.

        Parameters
        ----------
        X:
            Raw feature rows. ``row_index`` selects which row to explain.
        row_index:
            Integer position within ``X`` (iloc-style).

        Returns
        -------
        LocalExplanation
            Local attributions for the selected row. Positive SHAP values
            push the model toward the positive (churn) class *relative to
            the background*; they are not clinical diagnoses.
        """
        if row_index < 0 or row_index >= len(X):
            raise IndexError(
                f"row_index={row_index} out of range for X with len={len(X)}"
            )

        row = X.iloc[[row_index]]
        matrix = self._transform(row)
        shap_values = self._positive_class_shap(matrix)[0]
        proba = float(self.pipeline.predict_proba(row)[0, 1])
        base_value = self._base_value()

        return LocalExplanation(
            row_index=row_index,
            feature_names=self._feature_names,
            shap_values=np.asarray(shap_values, dtype=float),
            feature_values=np.asarray(matrix[0], dtype=float),
            base_value=float(base_value),
            model_probability=proba,
            explainer_type=self._explainer_type,
        )

    def _transform(self, X: pd.DataFrame) -> np.ndarray:
        transformed = self.preprocessor.transform(X)
        return np.asarray(transformed, dtype=float)

    def _resolve_feature_names(self) -> tuple[str, ...]:
        preprocess = self.preprocessor.named_steps["preprocess"]
        names = preprocess.get_feature_names_out()
        return tuple(str(n) for n in names)

    def _build_explainer(self) -> tuple[Any, str]:
        if isinstance(self.estimator, RandomForestClassifier):
            return shap.TreeExplainer(self.estimator), "tree"

        if isinstance(self.estimator, XGBClassifier):
            try:
                return shap.TreeExplainer(self.estimator), "tree"
            except Exception as exc:  # noqa: BLE001 - version skew between shap/xgboost
                # XGBoost 2+/3+ base_score serialization can break TreeExplainer.
                # Fall back to a model-agnostic explainer on predict_proba[:, 1].
                fallback = shap.Explainer(
                    self._predict_positive_proba,
                    self._background_matrix,
                    algorithm="permutation",
                )
                self._tree_fallback_reason = str(exc)
                return fallback, "permutation_fallback"

        if isinstance(self.estimator, SUPPORTED_LINEAR_MODELS):
            return (
                shap.LinearExplainer(self.estimator, self._background_matrix),
                "linear",
            )
        # Defensive: constructor already validates, but keep fail-closed.
        raise UnsupportedModelError(
            f"No SHAP explainer for {type(self.estimator).__name__}"
        )

    def _predict_positive_proba(self, matrix: np.ndarray) -> np.ndarray:
        """Positive-class probabilities for model-agnostic explainers."""
        return np.asarray(self.estimator.predict_proba(matrix)[:, 1], dtype=float)

    def _positive_class_shap(self, matrix: np.ndarray) -> np.ndarray:
        raw = self._explainer.shap_values(matrix) if hasattr(
            self._explainer, "shap_values"
        ) else self._explainer(matrix)
        return _coerce_positive_class_shap(raw, n_rows=matrix.shape[0])

    def _base_value(self) -> float:
        expected = getattr(self._explainer, "expected_value", None)
        if expected is None:
            # Explainer / Explanation API may expose base values only after a call.
            return float(
                np.mean(self._predict_positive_proba(self._background_matrix))
            )
        if isinstance(expected, (list, tuple, np.ndarray)):
            arr = np.asarray(expected, dtype=float).ravel()
            if arr.size == 0:
                return 0.0
            if arr.size == 1:
                return float(arr[0])
            # Binary classifiers: use positive-class expected value when present.
            return float(arr[-1])
        return float(expected)


def _coerce_positive_class_shap(raw: Any, *, n_rows: int) -> np.ndarray:
    """Normalize SHAP outputs to a 2D array of shape (n_rows, n_features)."""
    # New shap.Explanation API
    if hasattr(raw, "values"):
        values = np.asarray(raw.values, dtype=float)
    elif isinstance(raw, list):
        # Older TreeExplainer API: list per class.
        values = np.asarray(raw[-1], dtype=float)
    else:
        values = np.asarray(raw, dtype=float)

    if values.ndim == 3:
        # (n_rows, n_features, n_classes) → positive class
        values = values[:, :, -1]
    elif values.ndim == 1:
        values = values.reshape(1, -1)

    if values.ndim != 2:
        raise ValueError(f"Unexpected SHAP value shape: {values.shape}")
    if values.shape[0] != n_rows:
        raise ValueError(
            f"SHAP rows ({values.shape[0]}) do not match input rows ({n_rows})"
        )
    return values
