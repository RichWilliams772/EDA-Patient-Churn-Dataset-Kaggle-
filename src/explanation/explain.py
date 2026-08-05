"""CLI to generate SHAP plots for a saved churn pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.load import load_raw_data, split_features_target
from data.split import stratified_train_test_split
from explanation.exceptions import UnsupportedModelError
from explanation.plotting import save_global_importance_plot, save_local_explanation_plot
from explanation.service import ExplanationService, is_supported_estimator
from models.persist import load_pipeline


def generate_explanation_artifacts(
    pipeline_path: str | Path,
    data_path: str | Path,
    output_dir: str | Path = "docs/images",
    *,
    row_index: int = 0,
    max_background: int = 100,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, str]:
    """Fit an explanation service and write global/local plots + JSON tables.

    Uses a stratified holdout solely to pick a stable background (train) and
    explanation sample (test). Does not retrain the model.

    Returns
    -------
    dict
        Paths to written artifacts. Empty dict if the estimator is unsupported
        (failure is reported via print, not a crash of callers that catch
        ``UnsupportedModelError``).
    """
    pipeline = load_pipeline(pipeline_path)
    estimator = pipeline.named_steps.get("model")
    if estimator is None or not is_supported_estimator(estimator):
        raise UnsupportedModelError(
            f"Cannot explain estimator type "
            f"{type(estimator).__name__ if estimator is not None else 'missing'}"
        )

    df = load_raw_data(data_path)
    X, y = split_features_target(df)
    X_train, X_test, _, _ = stratified_train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    service = ExplanationService(
        pipeline, X_train, max_background=max_background
    )
    # Cap rows for plotting speed (especially permutation fallbacks).
    explain_rows = X_test.head(min(80, len(X_test)))
    importance = service.global_importance(explain_rows)
    safe_row = min(row_index, len(explain_rows) - 1)
    local = service.explain_instance(explain_rows, row_index=safe_row)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    global_plot = save_global_importance_plot(
        importance, out / "shap_global_importance.png"
    )
    local_plot = save_local_explanation_plot(
        local, out / "shap_local_explanation.png"
    )

    importance_csv = out / "shap_global_importance.csv"
    local_csv = out / "shap_local_explanation.csv"
    importance.as_dataframe().to_csv(importance_csv, index=False)
    local.as_dataframe().to_csv(local_csv, index=False)

    meta = {
        "explainer_type": service.explainer_type,
        "n_features": len(service.feature_names),
        "global_plot": str(global_plot),
        "local_plot": str(local_plot),
        "row_index": safe_row,
        "model_probability": local.model_probability,
        "note": (
            "SHAP values describe model attributions on transformed features. "
            "They are not clinical interpretations."
        ),
    }
    meta_path = out / "shap_explanation_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "global_plot": str(global_plot),
        "local_plot": str(local_plot),
        "importance_csv": str(importance_csv),
        "local_csv": str(local_csv),
        "meta": str(meta_path),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns 0 on success, 2 on unsupported model."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate SHAP global/local explanation plots for a saved pipeline. "
            "Outputs describe model behavior only — not clinical advice."
        )
    )
    parser.add_argument(
        "--model",
        type=str,
        default="artifacts/best_model.joblib",
        help="Path to fitted pipeline joblib",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/raw/patient_churn_dataset.csv",
        help="Path to patient_churn_dataset.csv",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="docs/images",
        help="Directory for plots and CSV summaries",
    )
    parser.add_argument("--row-index", type=int, default=0)
    parser.add_argument("--max-background", type=int, default=100)
    args = parser.parse_args(argv)

    try:
        paths = generate_explanation_artifacts(
            pipeline_path=args.model,
            data_path=args.data,
            output_dir=args.output,
            row_index=args.row_index,
            max_background=args.max_background,
        )
    except UnsupportedModelError as exc:
        print(f"Unsupported model for SHAP: {exc}")
        return 2

    print("Wrote explanation artifacts:")
    for key, path in paths.items():
        print(f"  {key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
