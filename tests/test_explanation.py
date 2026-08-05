"""Tests for SHAP explanation service, plots, and unsupported models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from data.load import split_features_target
from data.split import stratified_train_test_split
from data.synthetic import make_synthetic_dataset, write_synthetic_csv
from explanation.exceptions import UnsupportedModelError
from explanation.explain import generate_explanation_artifacts
from explanation.plotting import save_global_importance_plot, save_local_explanation_plot
from explanation.service import ExplanationService, is_supported_estimator
from features.preprocess import build_feature_pipeline
from models.builders import (
    build_logistic_regression,
    build_random_forest,
    build_xgboost,
)
from models.persist import save_pipeline
from models.train import run_training


@pytest.fixture
def fitted_rf() -> tuple[Pipeline, pd.DataFrame, pd.DataFrame]:
    df = make_synthetic_dataset(n_samples=140, random_state=11)
    X, y = split_features_target(df)
    X_train, X_test, y_train, _ = stratified_train_test_split(
        X, y, test_size=0.3, random_state=11
    )
    model = build_random_forest(n_estimators=40, max_depth=4)
    model.fit(X_train, y_train)
    return model, X_train, X_test


@pytest.fixture
def fitted_logreg() -> tuple[Pipeline, pd.DataFrame, pd.DataFrame]:
    df = make_synthetic_dataset(n_samples=140, random_state=12)
    X, y = split_features_target(df)
    X_train, X_test, y_train, _ = stratified_train_test_split(
        X, y, test_size=0.3, random_state=12
    )
    model = build_logistic_regression()
    model.fit(X_train, y_train)
    return model, X_train, X_test


def test_is_supported_estimator(fitted_rf, fitted_logreg) -> None:
    rf, _, _ = fitted_rf
    lr, _, _ = fitted_logreg
    assert is_supported_estimator(rf.named_steps["model"])
    assert is_supported_estimator(lr.named_steps["model"])
    assert not is_supported_estimator(DummyClassifier())


def test_unsupported_model_raises() -> None:
    df = make_synthetic_dataset(n_samples=80, random_state=3)
    X, y = split_features_target(df)
    bad = Pipeline(
        steps=[
            ("features_preprocess", build_feature_pipeline()),
            ("model", DummyClassifier(strategy="most_frequent")),
        ]
    )
    bad.fit(X, y)
    with pytest.raises(UnsupportedModelError, match="DummyClassifier"):
        ExplanationService(bad, X)


def test_global_importance_shape(fitted_rf) -> None:
    model, X_train, X_test = fitted_rf
    service = ExplanationService(model, X_train, max_background=40)
    importance = service.global_importance(X_test.head(30))

    assert len(importance.feature_names) == len(importance.mean_abs_shap)
    assert importance.mean_abs_shap.ndim == 1
    assert np.all(importance.mean_abs_shap >= 0)
    assert importance.explainer_type == "tree"
    table = importance.as_dataframe()
    assert list(table.columns) == ["feature", "mean_abs_shap"]
    assert table["mean_abs_shap"].is_monotonic_decreasing


def test_local_explanation_shape(fitted_rf) -> None:
    model, X_train, X_test = fitted_rf
    service = ExplanationService(model, X_train, max_background=40)
    local = service.explain_instance(X_test, row_index=0)

    assert local.shap_values.shape == (len(local.feature_names),)
    assert local.feature_values.shape == (len(local.feature_names),)
    assert 0.0 <= local.model_probability <= 1.0
    table = local.as_dataframe()
    assert {"feature", "feature_value", "shap_value", "abs_shap"} <= set(table.columns)


def test_linear_explainer_for_logreg(fitted_logreg) -> None:
    model, X_train, X_test = fitted_logreg
    service = ExplanationService(model, X_train, max_background=40)
    assert service.explainer_type == "linear"
    importance = service.global_importance(X_test.head(20))
    assert importance.mean_abs_shap.sum() >= 0


def test_xgboost_tree_explainer() -> None:
    df = make_synthetic_dataset(n_samples=120, random_state=5)
    X, y = split_features_target(df)
    X_train, X_test, y_train, _ = stratified_train_test_split(
        X, y, test_size=0.3, random_state=5
    )
    model = build_xgboost(n_estimators=30, max_depth=3, scale_pos_weight=0.5)
    model.fit(X_train, y_train)
    service = ExplanationService(model, X_train, max_background=30)
    assert service.explainer_type in {"tree", "permutation_fallback"}
    local = service.explain_instance(X_test, row_index=1)
    assert local.shap_values.shape[0] == len(service.feature_names)


def test_save_plots(fitted_rf, tmp_path: Path) -> None:
    model, X_train, X_test = fitted_rf
    service = ExplanationService(model, X_train, max_background=30)
    importance = service.global_importance(X_test.head(20))
    local = service.explain_instance(X_test, row_index=0)

    global_path = save_global_importance_plot(
        importance, tmp_path / "shap_global_importance.png"
    )
    local_path = save_local_explanation_plot(
        local, tmp_path / "shap_local_explanation.png"
    )
    assert global_path.exists() and global_path.stat().st_size > 0
    assert local_path.exists() and local_path.stat().st_size > 0


def test_generate_explanation_artifacts(tmp_path: Path) -> None:
    csv_path = write_synthetic_csv(tmp_path / "data.csv", n_samples=160)
    artifacts = tmp_path / "artifacts"
    summary = run_training(csv_path, artifacts_dir=artifacts)
    out = tmp_path / "docs" / "images"
    paths = generate_explanation_artifacts(
        pipeline_path=summary["model_path"],
        data_path=csv_path,
        output_dir=out,
        row_index=0,
        max_background=40,
    )
    assert Path(paths["global_plot"]).exists()
    assert Path(paths["local_plot"]).exists()
    assert Path(paths["meta"]).exists()


def test_explain_instance_out_of_range(fitted_rf) -> None:
    model, X_train, X_test = fitted_rf
    service = ExplanationService(model, X_train, max_background=20)
    with pytest.raises(IndexError):
        service.explain_instance(X_test, row_index=len(X_test))
