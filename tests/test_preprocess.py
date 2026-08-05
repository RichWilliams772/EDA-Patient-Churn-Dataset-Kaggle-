"""Tests for feature engineering and preprocessing leakage safety."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.synthetic import make_synthetic_dataset
from data.load import split_features_target
from data.split import stratified_train_test_split
from features.engineer import FeatureEngineer
from features.preprocess import build_feature_pipeline


@pytest.fixture
def split_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    df = make_synthetic_dataset(n_samples=120, random_state=0)
    X, y = split_features_target(df)
    return stratified_train_test_split(X, y, test_size=0.25, random_state=0)


def test_feature_engineer_creates_expected_columns(split_data) -> None:
    X_train, X_test, _, _ = split_data
    engineer = FeatureEngineer().fit(X_train)
    out = engineer.transform(X_test)

    assert "Missed_Rate" in out.columns
    assert "Portal_Usage_Per_Visit" in out.columns
    assert "Avg_Satisfaction_Score" in out.columns
    assert "Days_Since_Last_Interaction" in out.columns
    assert "PatientID" not in out.columns
    assert "Last_Interaction_Date" not in out.columns
    assert "Churned" not in out.columns


def test_as_of_date_fit_on_train_only(split_data) -> None:
    X_train, X_test, _, _ = split_data
    # Push a later interaction date into the test fold only.
    X_test = X_test.copy()
    X_test.iloc[0, X_test.columns.get_loc("Last_Interaction_Date")] = "2099-12-31"

    engineer = FeatureEngineer().fit(X_train)
    train_max = pd.to_datetime(X_train["Last_Interaction_Date"]).max()
    assert engineer.as_of_date_ == pd.Timestamp(train_max)
    assert engineer.as_of_date_ < pd.Timestamp("2099-12-31")

    # Transform still works; recency for the injected row is negative relative
    # to the train-fitted as_of date (acceptable; production would clamp).
    transformed = engineer.transform(X_test)
    assert transformed.shape[0] == len(X_test)


def test_preprocessor_fit_transform_shapes(split_data) -> None:
    X_train, X_test, y_train, _ = split_data
    pipe = build_feature_pipeline(scale_numeric=True)
    Xt_train = pipe.fit_transform(X_train, y_train)
    Xt_test = pipe.transform(X_test)

    assert Xt_train.shape[0] == len(X_train)
    assert Xt_test.shape[0] == len(X_test)
    assert Xt_train.shape[1] == Xt_test.shape[1]
    assert np.isfinite(Xt_train).all()
    assert np.isfinite(Xt_test).all()


def test_missed_rate_formula() -> None:
    df = make_synthetic_dataset(n_samples=5, random_state=1)
    X, _ = split_features_target(df)
    out = FeatureEngineer().fit(X).transform(X)
    expected = X["Missed_Appointments"] / (X["Visits_Last_Year"] + 1)
    np.testing.assert_allclose(out["Missed_Rate"].to_numpy(), expected.to_numpy())
