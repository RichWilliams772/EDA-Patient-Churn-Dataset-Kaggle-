"""Load and validate the patient churn CSV."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from data.schema import RAW_COLUMNS, TARGET_COLUMN


def load_raw_data(path: str | Path) -> pd.DataFrame:
    """Load the patient churn dataset and validate required columns.

    Parameters
    ----------
    path:
        Path to ``patient_churn_dataset.csv``.

    Returns
    -------
    pd.DataFrame
        Raw dataframe with expected columns present.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If required columns are missing.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. "
            "Place patient_churn_dataset.csv under data/raw/ "
            "(see README for Kaggle download instructions)."
        )

    df = pd.read_csv(csv_path)
    missing = [col for col in RAW_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    return df.loc[:, list(RAW_COLUMNS)].copy()


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate feature matrix ``X`` and target ``y``.

    Parameters
    ----------
    df:
        Raw or partially processed dataframe containing ``Churned``.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        Features (all columns except the target) and the binary target.
    """
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found.")
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].astype(int)
    return X, y
