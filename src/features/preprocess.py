"""Preprocessing pipelines fitted only on training data via sklearn Pipeline."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data.schema import CATEGORICAL_COLUMNS, NUMERIC_FEATURE_COLUMNS
from features.engineer import FeatureEngineer


def build_preprocessor(*, scale_numeric: bool = True) -> ColumnTransformer:
    """Build impute / scale / one-hot transforms for engineered features.

    Parameters
    ----------
    scale_numeric:
        When True, apply ``StandardScaler`` to numeric columns (recommended
        for Logistic Regression). Tree models tolerate scaling; keeping it
        on for a shared preprocessor simplifies comparison.

    Returns
    -------
    ColumnTransformer
        Unfitted preprocessor operating on post-``FeatureEngineer`` columns.
    """
    numeric_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_transformer = Pipeline(steps=numeric_steps)
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, list(NUMERIC_FEATURE_COLUMNS)),
            ("cat", categorical_transformer, list(CATEGORICAL_COLUMNS)),
        ],
        remainder="drop",
    )


def build_feature_pipeline(*, scale_numeric: bool = True) -> Pipeline:
    """Feature engineering + preprocessing (no estimator).

    Fitting this pipeline on training data only prevents leakage: the
    recency ``as_of`` date and all imputers/encoders/scalers see train rows.
    """
    return Pipeline(
        steps=[
            ("features", FeatureEngineer()),
            ("preprocess", build_preprocessor(scale_numeric=scale_numeric)),
        ]
    )
