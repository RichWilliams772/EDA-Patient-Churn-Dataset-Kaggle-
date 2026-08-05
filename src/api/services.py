"""Shared conversion and scoring helpers for API routes."""

from __future__ import annotations

import io
import logging
from typing import Any

import pandas as pd

from api.privacy import anonymize_patient_ids, safe_log_extra
from api.schemas import PatientFeatures, PredictionResult, ShapContribution
from data.schema import ID_COLUMN, RAW_COLUMNS, TARGET_COLUMN

logger = logging.getLogger(__name__)

FEATURE_REQUEST_COLUMNS: tuple[str, ...] = tuple(
    c for c in RAW_COLUMNS if c not in {ID_COLUMN, TARGET_COLUMN}
)


def features_to_frame(features: PatientFeatures | list[PatientFeatures]) -> pd.DataFrame:
    """Convert Pydantic feature payload(s) to a model-ready DataFrame.

    Invents ephemeral anonymized ``PatientID`` values; never accepts caller IDs.
    """
    rows = features if isinstance(features, list) else [features]
    records = [row.model_dump() for row in rows]
    frame = pd.DataFrame.from_records(records)
    return anonymize_patient_ids(frame)


def score_frame(
    pipeline: Any,
    X: pd.DataFrame,
    *,
    threshold: float,
) -> list[PredictionResult]:
    """Score rows and return identifier-free prediction results."""
    proba = pipeline.predict_proba(X)[:, 1]
    results: list[PredictionResult] = []
    for i, p in enumerate(proba):
        pred = 1 if float(p) >= threshold else 0
        results.append(
            PredictionResult(
                row_index=i,
                churn_probability=float(p),
                churn_prediction=pred,  # type: ignore[arg-type]
                threshold=threshold,
            )
        )
    return results


def parse_batch_csv(content: bytes) -> tuple[pd.DataFrame, list[str]]:
    """Parse an uploaded CSV in memory; strip identifiers; validate columns.

    Returns
    -------
    tuple
        Anonymized feature frame and list of discarded identifier column names.
    """
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            f"Could not parse CSV upload: {exc}. Provide a UTF-8 CSV with a header row."
        ) from exc

    if df.empty:
        raise ValueError("CSV upload is empty; include at least one data row.")

    discarded: list[str] = []
    for col in list(df.columns):
        if col == ID_COLUMN or col.lower() in {"patient_id", "patientid", "mrn"}:
            discarded.append(col)
            df = df.drop(columns=[col])

    if TARGET_COLUMN in df.columns:
        df = df.drop(columns=[TARGET_COLUMN])

    missing = [c for c in FEATURE_REQUEST_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            "CSV is missing required feature columns: "
            + ", ".join(missing)
            + ". Do not include Churned; PatientID is optional and will be discarded."
        )

    extra = [c for c in df.columns if c not in FEATURE_REQUEST_COLUMNS]
    if extra:
        logger.info(
            "Dropping unexpected CSV columns",
            extra=safe_log_extra(n_extra=len(extra)),
        )
        df = df.drop(columns=extra)

    ordered = df.loc[:, list(FEATURE_REQUEST_COLUMNS)]
    return anonymize_patient_ids(ordered), discarded


def top_contributions(
    feature_names: tuple[str, ...],
    feature_values: Any,
    shap_values: Any,
    *,
    top_n: int,
) -> list[ShapContribution]:
    """Build sorted SHAP contribution payloads (no clinical narrative)."""
    frame = pd.DataFrame(
        {
            "feature": list(feature_names),
            "feature_value": feature_values,
            "shap_value": shap_values,
        }
    )
    frame["abs_shap"] = frame["shap_value"].abs()
    frame = frame.sort_values("abs_shap", ascending=False).head(top_n)
    return [
        ShapContribution(
            feature=str(row.feature),
            feature_value=float(row.feature_value),
            shap_value=float(row.shap_value),
        )
        for row in frame.itertuples(index=False)
    ]
