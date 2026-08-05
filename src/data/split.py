"""Train/test splitting helpers."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from data.schema import RANDOM_STATE, TEST_SIZE


def stratified_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split to preserve class balance.

    Parameters
    ----------
    X:
        Feature matrix.
    y:
        Binary target.
    test_size:
        Fraction of rows held out for testing.
    random_state:
        Reproducibility seed.

    Returns
    -------
    tuple
        ``X_train``, ``X_test``, ``y_train``, ``y_test``.
    """
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
