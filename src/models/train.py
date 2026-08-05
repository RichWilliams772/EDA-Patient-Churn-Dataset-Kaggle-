"""Train Logistic Regression, Random Forest, and XGBoost; persist the best."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from data.load import load_raw_data, split_features_target
from data.schema import RANDOM_STATE
from data.split import stratified_train_test_split
from evaluation.metrics import evaluate_classifier, metrics_to_frame
from models.builders import (
    build_logistic_regression,
    build_random_forest,
    build_xgboost,
)
from models.persist import save_pipeline
from api.privacy import anonymize_patient_ids


def _scale_pos_weight(y_train: pd.Series) -> float:
    """Compute XGBoost ``scale_pos_weight`` as neg/pos from training labels."""
    pos = float((y_train == 1).sum())
    neg = float((y_train == 0).sum())
    if pos == 0:
        return 1.0
    return neg / pos


def build_candidate_models(y_train: pd.Series) -> dict[str, Pipeline]:
    """Instantiate the three unfitted candidate pipelines."""
    return {
        "logistic_regression": build_logistic_regression(),
        "random_forest": build_random_forest(),
        "xgboost": build_xgboost(scale_pos_weight=_scale_pos_weight(y_train)),
    }


def train_and_evaluate(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[str, Pipeline, dict[str, dict[str, Any]], pd.DataFrame]:
    """Fit all candidates on train; score on test; return the best by ROC-AUC.

    Preprocessing is nested inside each Pipeline, so imputers, encoders,
    scalers, and the recency ``as_of`` date are fit on ``X_train`` only.
    """
    candidates = build_candidate_models(y_train)
    results: dict[str, dict[str, Any]] = {}
    fitted: dict[str, Pipeline] = {}

    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        fitted[name] = pipeline
        results[name] = evaluate_classifier(pipeline, X_test, y_test)

    comparison = metrics_to_frame(results)
    best_name = str(comparison.iloc[0]["model"])
    best_pipeline = fitted[best_name]
    return best_name, best_pipeline, results, comparison


def run_training(
    data_path: str | Path,
    artifacts_dir: str | Path = "artifacts",
    *,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
    explain: bool = False,
    explain_output_dir: str | Path = "docs/images",
) -> dict[str, Any]:
    """End-to-end training entry: load → split → train → evaluate → save.

    Parameters
    ----------
    data_path:
        Path to ``patient_churn_dataset.csv``.
    artifacts_dir:
        Directory for the best model joblib and metrics JSON.
    test_size:
        Stratified holdout fraction.
    random_state:
        Split seed.
    explain:
        When True, attempt SHAP global/local plots after training. Unsupported
        estimators are skipped with a warning (training still succeeds).
    explain_output_dir:
        Directory for SHAP plots (default ``docs/images``).

    Returns
    -------
    dict
        Summary with best model name, metrics, and artifact paths.
    """
    df = load_raw_data(data_path)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = stratified_train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    best_name, best_pipeline, results, comparison = train_and_evaluate(
        X_train, X_test, y_train, y_test
    )

    artifacts = Path(artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    model_path = artifacts / "best_model.joblib"
    metadata = {
        "best_model": best_name,
        "selection_metric": "roc_auc",
        "test_metrics": results[best_name],
        "all_models": results,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "class_balance_train": {
            "pos": int((y_train == 1).sum()),
            "neg": int((y_train == 0).sum()),
        },
        "data_path": str(data_path),
        "random_state": random_state,
        "test_size": test_size,
    }
    save_pipeline(best_pipeline, model_path, metadata=metadata)

    # Privacy-safe SHAP background for the API (no real PatientIDs).
    background_path = artifacts / "explain_background.csv"
    background = anonymize_patient_ids(X_train.head(min(100, len(X_train))).copy())
    background.to_csv(background_path, index=False)

    comparison_path = artifacts / "model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    print(comparison.to_string(index=False))
    print(f"\nBest model: {best_name}")
    print(f"Saved pipeline → {model_path}")
    print(f"Explain background → {background_path}")
    print(f"Comparison CSV → {comparison_path}")

    explanation_paths: dict[str, str] | None = None
    if explain:
        explanation_paths = _maybe_explain(
            model_path=model_path,
            data_path=data_path,
            output_dir=explain_output_dir,
        )

    return {
        "best_model": best_name,
        "metrics": results[best_name],
        "comparison": comparison,
        "model_path": str(model_path),
        "pipeline": best_pipeline,
        "explanation_paths": explanation_paths,
    }


def _maybe_explain(
    *,
    model_path: Path,
    data_path: str | Path,
    output_dir: str | Path,
) -> dict[str, str] | None:
    """Generate SHAP plots or report unsupported models without failing train."""
    from explanation.exceptions import UnsupportedModelError
    from explanation.explain import generate_explanation_artifacts

    try:
        paths = generate_explanation_artifacts(
            pipeline_path=model_path,
            data_path=data_path,
            output_dir=output_dir,
        )
    except UnsupportedModelError as exc:
        print(f"Skipping SHAP explanations (unsupported model): {exc}")
        return None
    except Exception as exc:  # noqa: BLE001 - surface explain failures without aborting train
        print(f"Skipping SHAP explanations (error): {exc}")
        return None

    print(f"SHAP plots → {output_dir}")
    return paths


def predict_churn(
    pipeline: Pipeline,
    X: pd.DataFrame,
    *,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Score raw feature rows with a fitted pipeline.

    Parameters
    ----------
    pipeline:
        Fitted end-to-end pipeline.
    X:
        Raw feature dataframe (same schema as training features).
    threshold:
        Probability cutoff for binary predictions.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(labels, probabilities)`` for the positive (churn) class.
    """
    proba = pipeline.predict_proba(X)[:, 1]
    labels = (proba >= threshold).astype(int)
    return labels, proba


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for training."""
    parser = argparse.ArgumentParser(
        description="Train patient churn models and save the best pipeline."
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/raw/patient_churn_dataset.csv",
        help="Path to patient_churn_dataset.csv",
    )
    parser.add_argument(
        "--artifacts",
        type=str,
        default="artifacts",
        help="Output directory for model artifacts",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Write SHAP global/local plots to --explain-output (model attributions only)",
    )
    parser.add_argument(
        "--explain-output",
        type=str,
        default="docs/images",
        help="Directory for SHAP plots when --explain is set",
    )
    args = parser.parse_args(argv)

    run_training(
        data_path=args.data,
        artifacts_dir=args.artifacts,
        test_size=args.test_size,
        random_state=args.random_state,
        explain=args.explain,
        explain_output_dir=args.explain_output,
    )


if __name__ == "__main__":
    main()
