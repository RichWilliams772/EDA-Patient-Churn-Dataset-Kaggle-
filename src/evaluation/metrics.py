"""Evaluation metrics for binary churn classification."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


def evaluate_classifier(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute ROC-AUC, precision, recall, F1, and confusion matrix.

    Parameters
    ----------
    model:
        Fitted pipeline exposing ``predict_proba``.
    X:
        Feature rows (raw schema expected by the pipeline).
    y:
        True binary labels.
    threshold:
        Probability cutoff for hard predictions (default 0.5).

    Returns
    -------
    dict
        Metric dictionary including nested confusion-matrix counts.
    """
    y_true = np.asarray(y).astype(int)
    proba = model.predict_proba(X)[:, 1]
    y_pred = (proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "threshold": threshold,
        "n_samples": int(len(y_true)),
    }


def metrics_to_frame(results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Flatten per-model metric dicts into a comparison table."""
    rows: list[dict[str, Any]] = []
    for name, metrics in results.items():
        cm = metrics.get("confusion_matrix", {})
        rows.append(
            {
                "model": name,
                "roc_auc": metrics.get("roc_auc"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "f1": metrics.get("f1"),
                "tn": cm.get("tn"),
                "fp": cm.get("fp"),
                "fn": cm.get("fn"),
                "tp": cm.get("tp"),
            }
        )
    return pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(
        drop=True
    )
