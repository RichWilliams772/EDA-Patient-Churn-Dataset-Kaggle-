"""Model registry: load pipeline, metrics, and privacy-safe SHAP background."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from api.privacy import anonymize_patient_ids
from data.schema import ID_COLUMN, RAW_COLUMNS, TARGET_COLUMN
from explanation.service import ExplanationService, is_supported_estimator
from models.persist import load_pipeline

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = Path("artifacts/best_model.joblib")
DEFAULT_BACKGROUND_PATH = Path("artifacts/explain_background.csv")


@dataclass
class ModelRegistry:
    """In-memory model assets for the API (no patient identifier store)."""

    pipeline: Pipeline | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    background: pd.DataFrame | None = None
    model_path: Path | None = None
    metrics_path: Path | None = None
    model_name: str | None = None

    @property
    def ready(self) -> bool:
        return self.pipeline is not None

    @property
    def explain_ready(self) -> bool:
        if self.pipeline is None or self.background is None:
            return False
        estimator = self.pipeline.named_steps.get("model")
        return estimator is not None and is_supported_estimator(estimator)

    def predict_proba(self, X: pd.DataFrame) -> Any:
        if self.pipeline is None:
            raise RuntimeError("Model is not loaded")
        return self.pipeline.predict_proba(X)

    def build_explainer(self) -> ExplanationService:
        if not self.explain_ready:
            raise RuntimeError(
                "SHAP explanations are unavailable: model or background missing, "
                "or estimator type is unsupported"
            )
        assert self.pipeline is not None
        assert self.background is not None
        return ExplanationService(self.pipeline, self.background)


def resolve_model_path(explicit: str | Path | None = None) -> Path:
    """Resolve model path from argument or ``PATIENT_CHURN_MODEL_PATH``."""
    if explicit is not None:
        return Path(explicit)
    env = os.environ.get("PATIENT_CHURN_MODEL_PATH")
    if env:
        return Path(env)
    return DEFAULT_MODEL_PATH


def resolve_background_path(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit)
    env = os.environ.get("PATIENT_CHURN_BACKGROUND_PATH")
    if env:
        return Path(env)
    return DEFAULT_BACKGROUND_PATH


def load_metadata(model_path: Path) -> tuple[dict[str, Any], Path | None]:
    """Load ``*.meta.json`` next to the joblib artifact if present."""
    meta_path = model_path.with_name(model_path.stem + ".meta.json")
    if not meta_path.exists():
        logger.warning("Model metadata not found at %s", meta_path)
        return {}, None
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    return data, meta_path


def load_background(path: Path) -> pd.DataFrame | None:
    """Load SHAP background CSV and force anonymized IDs."""
    if not path.exists():
        logger.warning("Explain background not found at %s", path)
        return None
    df = pd.read_csv(path)
    # Drop target if present; keep feature schema for the pipeline.
    if TARGET_COLUMN in df.columns:
        df = df.drop(columns=[TARGET_COLUMN])
    df = anonymize_patient_ids(df)
    required = [c for c in RAW_COLUMNS if c != TARGET_COLUMN]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Background file {path} is missing required columns: {missing}"
        )
    return df.loc[:, required]


def load_registry(
    model_path: str | Path | None = None,
    background_path: str | Path | None = None,
) -> ModelRegistry:
    """Load pipeline, metadata, and optional background into a registry."""
    mpath = resolve_model_path(model_path)
    bpath = resolve_background_path(background_path)
    registry = ModelRegistry(model_path=mpath)

    if not mpath.exists():
        logger.error(
            "Model artifact missing at %s. Train a model or set PATIENT_CHURN_MODEL_PATH.",
            mpath,
        )
        return registry

    registry.pipeline = load_pipeline(mpath)
    metadata, meta_path = load_metadata(mpath)
    registry.metadata = metadata
    registry.metrics_path = meta_path
    registry.model_name = str(metadata.get("best_model") or mpath.stem)

    try:
        registry.background = load_background(bpath)
    except ValueError as exc:
        logger.error("Failed to load explain background: %s", exc)
        registry.background = None

    if ID_COLUMN in (registry.background.columns if registry.background is not None else []):
        # Ensure we never keep non-anonymous IDs in memory from disk.
        registry.background = anonymize_patient_ids(registry.background)

    logger.info(
        "Loaded model registry",
        extra={
            "model_name": registry.model_name,
            "model_loaded": registry.ready,
            "explain_ready": registry.explain_ready,
            "metrics_loaded": bool(registry.metadata),
        },
    )
    return registry
