"""Row-level feature engineering with train-only fit for recency.

``Days_Since_Last_Interaction`` uses an ``as_of`` date learned during ``fit``
from the training fold only, avoiding leakage from the test set maximum date.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from data.schema import (
    DATE_COLUMN,
    FEATURE_COLUMNS,
    ID_COLUMN,
    SATISFACTION_COLUMNS,
)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Create engagement and satisfaction features; drop ID and raw date.

    Fitted attributes
    -----------------
    as_of_date_ :
        Reference timestamp for recency, set to the max of
        ``Last_Interaction_Date`` observed on the training data (or an
        explicit override passed to ``__init__``).
    feature_names_out_ :
        Ordered feature columns produced by ``transform``.
    """

    def __init__(self, as_of_date: pd.Timestamp | None = None) -> None:
        """
        Parameters
        ----------
        as_of_date:
            Optional fixed reference date. When ``None``, ``fit`` learns the
            training-set maximum interaction date.
        """
        self.as_of_date = as_of_date

    def fit(self, X: pd.DataFrame, y: Any = None) -> FeatureEngineer:
        """Learn the recency reference date from training rows only."""
        X_df = self._as_dataframe(X)
        if DATE_COLUMN not in X_df.columns:
            raise ValueError(f"Expected column '{DATE_COLUMN}' in input features.")

        dates = pd.to_datetime(X_df[DATE_COLUMN], errors="coerce")
        if self.as_of_date is not None:
            self.as_of_date_ = pd.Timestamp(self.as_of_date)
        else:
            max_date = dates.max()
            if pd.isna(max_date):
                raise ValueError("Cannot determine as_of date; all dates are NaT.")
            self.as_of_date_ = pd.Timestamp(max_date)

        self.feature_names_out_ = list(FEATURE_COLUMNS)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply engineered features using the fitted ``as_of_date_``."""
        check_is_fitted(self, attributes=["as_of_date_", "feature_names_out_"])
        X_df = self._as_dataframe(X).copy()

        dates = pd.to_datetime(X_df[DATE_COLUMN], errors="coerce")
        X_df["Days_Since_Last_Interaction"] = (self.as_of_date_ - dates).dt.days

        visits = X_df["Visits_Last_Year"].astype(float)
        X_df["Missed_Rate"] = X_df["Missed_Appointments"].astype(float) / (visits + 1.0)
        X_df["Portal_Usage_Per_Visit"] = X_df["Portal_Usage"].astype(float) / (
            visits + 1.0
        )
        X_df["Avg_Satisfaction_Score"] = X_df.loc[:, list(SATISFACTION_COLUMNS)].mean(
            axis=1
        )

        drop_cols = [c for c in (ID_COLUMN, DATE_COLUMN) if c in X_df.columns]
        X_df = X_df.drop(columns=drop_cols)

        missing = [c for c in self.feature_names_out_ if c not in X_df.columns]
        if missing:
            raise ValueError(f"Feature engineering missing columns: {missing}")

        return X_df.loc[:, self.feature_names_out_]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return output feature names after transform."""
        check_is_fitted(self, attributes=["feature_names_out_"])
        return np.asarray(self.feature_names_out_, dtype=object)

    @staticmethod
    def _as_dataframe(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        raise TypeError("FeatureEngineer expects a pandas DataFrame input.")
