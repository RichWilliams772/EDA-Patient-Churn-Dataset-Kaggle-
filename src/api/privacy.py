"""Privacy helpers: never persist or echo real patient identifiers."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from data.schema import ID_COLUMN

logger = logging.getLogger(__name__)

ANON_ID_PREFIX = "ANON"


def anonymize_patient_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Replace ``PatientID`` with positional placeholders; never keep source IDs.

    Parameters
    ----------
    df:
        Feature frame that may contain a ``PatientID`` column.

    Returns
    -------
    pd.DataFrame
        Copy with synthetic IDs ``ANON_0``, ``ANON_1``, … when the column exists
        or is created for schema compatibility with the training pipeline.
    """
    out = df.copy()
    if ID_COLUMN in out.columns:
        # Do not log or retain original values.
        n = len(out)
        out[ID_COLUMN] = [f"{ANON_ID_PREFIX}_{i}" for i in range(n)]
    else:
        out.insert(
            0,
            ID_COLUMN,
            [f"{ANON_ID_PREFIX}_{i}" for i in range(len(out))],
        )
    return out


def drop_identifier_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy without identifier columns (for responses / exports)."""
    cols = [c for c in df.columns if c != ID_COLUMN]
    return df.loc[:, cols].copy()


def safe_log_extra(**kwargs: Any) -> dict[str, Any]:
    """Build a logging extras dict that refuses identifier-like keys."""
    blocked = {ID_COLUMN.lower(), "patient_id", "patientid", "mrn", "ssn"}
    cleaned: dict[str, Any] = {}
    for key, value in kwargs.items():
        if key.lower() in blocked:
            logger.debug("Dropped identifier key from log extras: %s", key)
            continue
        cleaned[key] = value
    return cleaned
