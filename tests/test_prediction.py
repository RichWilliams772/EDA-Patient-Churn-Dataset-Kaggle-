"""Tests for training, prediction, and artifact round-trips."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.load import split_features_target
from data.split import stratified_train_test_split
from data.synthetic import make_synthetic_dataset, write_synthetic_csv
from evaluation.metrics import evaluate_classifier
from models.builders import build_logistic_regression
from models.persist import load_pipeline, save_pipeline
from models.train import predict_churn, run_training, train_and_evaluate


@pytest.fixture
def split_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    df = make_synthetic_dataset(n_samples=160, random_state=7)
    X, y = split_features_target(df)
    return stratified_train_test_split(X, y, test_size=0.25, random_state=7)


def test_logistic_regression_predict_proba_shape(split_data) -> None:
    X_train, X_test, y_train, y_test = split_data
    model = build_logistic_regression()
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)

    assert proba.shape == (len(X_test), 2)
    assert np.all((proba >= 0) & (proba <= 1))


def test_evaluate_classifier_keys(split_data) -> None:
    X_train, X_test, y_train, y_test = split_data
    model = build_logistic_regression()
    model.fit(X_train, y_train)
    metrics = evaluate_classifier(model, X_test, y_test)

    for key in ("roc_auc", "precision", "recall", "f1", "confusion_matrix"):
        assert key in metrics
    cm = metrics["confusion_matrix"]
    assert set(cm) == {"tn", "fp", "fn", "tp"}
    assert sum(cm.values()) == len(y_test)


def test_predict_churn_matches_threshold(split_data) -> None:
    X_train, X_test, y_train, _ = split_data
    model = build_logistic_regression()
    model.fit(X_train, y_train)

    labels, proba = predict_churn(model, X_test, threshold=0.5)
    assert labels.shape == (len(X_test),)
    np.testing.assert_array_equal(labels, (proba >= 0.5).astype(int))


def test_save_load_pipeline_roundtrip(split_data, tmp_path: Path) -> None:
    X_train, X_test, y_train, _ = split_data
    model = build_logistic_regression()
    model.fit(X_train, y_train)

    path = tmp_path / "model.joblib"
    save_pipeline(model, path, metadata={"note": "test"})
    loaded = load_pipeline(path)

    proba_a = model.predict_proba(X_test)[:, 1]
    proba_b = loaded.predict_proba(X_test)[:, 1]
    np.testing.assert_allclose(proba_a, proba_b)


def test_train_and_evaluate_selects_best(split_data) -> None:
    X_train, X_test, y_train, y_test = split_data
    best_name, best_pipeline, results, comparison = train_and_evaluate(
        X_train, X_test, y_train, y_test
    )

    assert best_name in results
    assert set(results) == {
        "logistic_regression",
        "random_forest",
        "xgboost",
    }
    assert comparison.iloc[0]["model"] == best_name
    assert hasattr(best_pipeline, "predict_proba")


def test_run_training_writes_artifacts(tmp_path: Path) -> None:
    csv_path = write_synthetic_csv(tmp_path / "patient_churn_dataset.csv", n_samples=180)
    artifacts = tmp_path / "artifacts"
    summary = run_training(csv_path, artifacts_dir=artifacts)

    assert Path(summary["model_path"]).exists()
    assert (artifacts / "model_comparison.csv").exists()
    assert (artifacts / "best_model.meta.json").exists()
    assert (artifacts / "explain_background.csv").exists()

    loaded = load_pipeline(summary["model_path"])
    df = make_synthetic_dataset(n_samples=20, random_state=99)
    X, _ = split_features_target(df)
    labels, proba = predict_churn(loaded, X)
    assert len(labels) == len(X)
    assert len(proba) == len(X)
