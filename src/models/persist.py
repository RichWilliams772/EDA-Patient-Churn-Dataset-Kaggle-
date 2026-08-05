"""Persist and load trained pipelines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline


def save_pipeline(
    pipeline: Pipeline,
    path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a fitted sklearn Pipeline and optional JSON metadata sidecar.

    Parameters
    ----------
    pipeline:
        Fitted end-to-end pipeline (features + preprocess + model).
    path:
        Destination ``.joblib`` path.
    metadata:
        Optional dict written next to the model as ``*.meta.json``.

    Returns
    -------
    Path
        Path to the saved joblib artifact.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out)

    if metadata is not None:
        meta_path = out.with_suffix(out.suffix + ".meta.json")
        if out.suffix == ".joblib":
            meta_path = out.with_name(out.stem + ".meta.json")
        meta_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")

    return out


def load_pipeline(path: str | Path) -> Pipeline:
    """Load a previously saved pipeline artifact."""
    artifact = Path(path)
    if not artifact.exists():
        raise FileNotFoundError(f"Model artifact not found: {artifact}")
    pipeline = joblib.load(artifact)
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"Expected sklearn Pipeline, got {type(pipeline)!r}")
    return pipeline
