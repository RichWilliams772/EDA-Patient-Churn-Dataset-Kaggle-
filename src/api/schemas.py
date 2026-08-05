"""Pydantic request/response models for the churn prediction API."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PatientFeatures(BaseModel):
    """One patient feature vector for scoring.

    ``PatientID`` is intentionally omitted from the public API so callers are
    not encouraged to send identifiers. The service invents ephemeral
    placeholders for pipeline compatibility and never stores them.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "Age": 41,
                "Gender": "Female",
                "State": "PA",
                "Tenure_Months": 62,
                "Specialty": "Pediatrics",
                "Insurance_Type": "Medicaid",
                "Visits_Last_Year": 1,
                "Missed_Appointments": 0,
                "Days_Since_Last_Visit": 564,
                "Last_Interaction_Date": "2023-01-15",
                "Overall_Satisfaction": 3.5,
                "Wait_Time_Satisfaction": 4.9,
                "Staff_Satisfaction": 3.8,
                "Provider_Rating": 4.2,
                "Avg_Out_Of_Pocket_Cost": 306,
                "Billing_Issues": 0,
                "Portal_Usage": 0,
                "Referrals_Made": 3,
                "Distance_To_Facility_Miles": 21.4,
            }
        }
    )

    Age: int = Field(..., ge=0, le=120, description="Age in years")
    Gender: str = Field(..., min_length=1, description="Gender category")
    State: str = Field(..., min_length=1, description="US state code or name")
    Tenure_Months: int = Field(..., ge=0, description="Months as a patient")
    Specialty: str = Field(..., min_length=1)
    Insurance_Type: str = Field(..., min_length=1)
    Visits_Last_Year: int = Field(..., ge=0)
    Missed_Appointments: int = Field(..., ge=0)
    Days_Since_Last_Visit: int = Field(..., ge=0)
    Last_Interaction_Date: str = Field(
        ...,
        description="Last interaction date (YYYY-MM-DD or parseable ISO date)",
    )
    Overall_Satisfaction: float = Field(..., ge=0, le=5)
    Wait_Time_Satisfaction: float = Field(..., ge=0, le=5)
    Staff_Satisfaction: float = Field(..., ge=0, le=5)
    Provider_Rating: float = Field(..., ge=0, le=5)
    Avg_Out_Of_Pocket_Cost: float = Field(..., ge=0)
    Billing_Issues: int = Field(..., ge=0, le=1)
    Portal_Usage: int = Field(..., ge=0)
    Referrals_Made: int = Field(..., ge=0)
    Distance_To_Facility_Miles: float = Field(..., ge=0)

    @field_validator("Last_Interaction_Date")
    @classmethod
    def validate_date(cls, value: str) -> str:
        """Accept ISO dates; reject empty / unparseable strings."""
        text = value.strip()
        if not text:
            raise ValueError("Last_Interaction_Date must be a non-empty date string")
        try:
            datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            try:
                date.fromisoformat(text[:10])
            except ValueError as exc:
                raise ValueError(
                    "Last_Interaction_Date must be ISO format (YYYY-MM-DD)"
                ) from exc
        return text


class PredictRequest(BaseModel):
    """Single-patient prediction request."""

    features: PatientFeatures
    threshold: float = Field(
        0.5,
        ge=0.0,
        le=1.0,
        description="Probability cutoff for the binary churn label",
    )


class PredictionResult(BaseModel):
    """Model score for one row (no patient identifiers)."""

    row_index: int = Field(..., ge=0, description="0-based row index in the request")
    churn_probability: float = Field(..., ge=0.0, le=1.0)
    churn_prediction: Literal[0, 1]
    threshold: float


class PredictResponse(BaseModel):
    """Single-patient prediction response."""

    model_name: str
    result: PredictionResult
    disclaimer: str = (
        "Model output only — not clinical advice or a care recommendation."
    )


class BatchPredictResponse(BaseModel):
    """Batch prediction response for an uploaded CSV."""

    model_name: str
    n_rows: int
    threshold: float
    results: list[PredictionResult]
    discarded_identifier_columns: list[str] = Field(
        default_factory=list,
        description="Identifier columns present in the upload that were ignored",
    )
    disclaimer: str = (
        "Model output only — not clinical advice. Uploaded identifiers are not stored."
    )


class ShapContribution(BaseModel):
    """One transformed-feature SHAP contribution."""

    feature: str
    feature_value: float
    shap_value: float


class ExplainRequest(BaseModel):
    """Individual SHAP explanation request for one patient feature vector."""

    features: PatientFeatures
    top_n: int = Field(
        15,
        ge=1,
        le=100,
        description="Maximum number of feature contributions to return",
    )
    threshold: float = Field(0.5, ge=0.0, le=1.0)


class ExplainResponse(BaseModel):
    """Local SHAP explanation (model attributions, not clinical findings)."""

    model_name: str
    explainer_type: str
    churn_probability: float
    churn_prediction: Literal[0, 1]
    threshold: float
    base_value: float
    contributions: list[ShapContribution]
    disclaimer: str = (
        "SHAP values describe model behavior on transformed features. "
        "They are not clinical interpretations or diagnoses."
    )


class ConfusionMatrixCounts(BaseModel):
    tn: int
    fp: int
    fn: int
    tp: int


class ModelMetricsResponse(BaseModel):
    """Holdout metrics from the training metadata sidecar."""

    best_model: str
    selection_metric: str
    test_metrics: dict[str, Any]
    n_train: int | None = None
    n_test: int | None = None
    all_models: dict[str, Any] | None = None
    source: str = Field(
        ...,
        description="Path or label of the metadata file used",
    )


class HealthResponse(BaseModel):
    """Liveness / readiness summary."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_name: str | None = None
    metrics_loaded: bool
    explain_ready: bool
    summary_ready: bool = Field(
        False,
        description="True when GEMINI_API_KEY is set (fallback summary always available)",
    )
    version: str = "0.1.0"


class ErrorResponse(BaseModel):
    """Uniform error payload."""

    detail: str
    error_code: str | None = None


class SummaryRequest(BaseModel):
    """Request an optional AI-assisted operational summary of ML outputs.

    Send model scores only. Do not include names, emails, MRNs, or other IDs.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "churn_probability": 0.82,
                "churn_prediction": 1,
                "threshold": 0.5,
                "model_name": "random_forest",
                "top_feature_names": [
                    "num__Days_Since_Last_Visit",
                    "num__Overall_Satisfaction",
                ],
            }
        }
    )

    churn_probability: float = Field(..., ge=0.0, le=1.0)
    churn_prediction: Literal[0, 1]
    threshold: float = Field(..., ge=0.0, le=1.0)
    model_name: str = Field(..., min_length=1, max_length=120)
    top_feature_names: list[str] = Field(
        default_factory=list,
        max_length=20,
        description="Optional SHAP feature names only (no identifier values)",
    )


class SummaryResponse(BaseModel):
    """AI-assisted or fallback operational summary."""

    label: str
    summary: str
    source: Literal["gemini", "fallback"]
    ml_probability: float = Field(
        ...,
        description="Echo of the authoritative ML churn probability",
    )
    ml_prediction: Literal[0, 1]
    approved_interventions: list[str]
    gemini_available: bool
    disclaimer: str
