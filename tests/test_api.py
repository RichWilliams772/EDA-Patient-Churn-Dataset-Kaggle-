"""Unit tests for the FastAPI patient churn service."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import create_app, set_registry_override
from api.privacy import anonymize_patient_ids
from api.registry import ModelRegistry, load_registry
from api.schemas import PatientFeatures
from data.load import split_features_target
from data.synthetic import make_synthetic_dataset, write_synthetic_csv
from models.train import run_training


SAMPLE_FEATURES = {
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


@pytest.fixture(scope="module")
def trained_artifacts(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("api_artifacts")
    csv_path = write_synthetic_csv(root / "data.csv", n_samples=160)
    artifacts = root / "artifacts"
    run_training(csv_path, artifacts_dir=artifacts)
    assert (artifacts / "best_model.joblib").exists()
    assert (artifacts / "explain_background.csv").exists()
    # Ensure background IDs are anonymous.
    bg = pd.read_csv(artifacts / "explain_background.csv")
    assert bg["PatientID"].astype(str).str.startswith("ANON").all()
    return artifacts


@pytest.fixture
def client(trained_artifacts: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PATIENT_CHURN_MODEL_PATH", str(trained_artifacts / "best_model.joblib"))
    monkeypatch.setenv(
        "PATIENT_CHURN_BACKGROUND_PATH",
        str(trained_artifacts / "explain_background.csv"),
    )
    registry = load_registry(
        trained_artifacts / "best_model.joblib",
        trained_artifacts / "explain_background.csv",
    )
    set_registry_override(registry)
    application = create_app()
    with TestClient(application) as test_client:
        yield test_client
    set_registry_override(None)


@pytest.fixture
def client_without_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("PATIENT_CHURN_MODEL_PATH", str(tmp_path / "missing.joblib"))
    set_registry_override(ModelRegistry())
    application = create_app()
    with TestClient(application) as test_client:
        yield test_client
    set_registry_override(None)


def test_health_ok(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["explain_ready"] is True
    assert "X-Request-ID" in response.headers


def test_health_degraded_without_model(client_without_model: TestClient) -> None:
    response = client_without_model.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["model_loaded"] is False


def test_predict_one(client: TestClient) -> None:
    response = client.post(
        "/predict",
        json={"features": SAMPLE_FEATURES, "threshold": 0.5},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert "result" in body
    assert 0.0 <= body["result"]["churn_probability"] <= 1.0
    assert body["result"]["churn_prediction"] in (0, 1)
    # Never echo identifiers.
    payload = json.dumps(body)
    assert "PatientID" not in payload
    assert "C20000" not in payload


def test_predict_validation_error(client: TestClient) -> None:
    bad = dict(SAMPLE_FEATURES)
    bad["Age"] = -3
    response = client.post("/predict", json={"features": bad})
    assert response.status_code == 422


def test_predict_rejects_patient_id_field(client: TestClient) -> None:
    """Extra PatientID must not be accepted as a first-class field."""
    features = dict(SAMPLE_FEATURES)
    features["PatientID"] = "REAL-SECRET-ID"
    # Pydantic v2 default ignores extras unless configured otherwise.
    response = client.post("/predict", json={"features": features})
    assert response.status_code == 200
    assert "REAL-SECRET-ID" not in response.text


def test_predict_batch_csv(client: TestClient) -> None:
    df = make_synthetic_dataset(n_samples=5, random_state=21)
    # Include a real-looking ID column that must be discarded.
    df["PatientID"] = [f"REAL-{i}" for i in range(len(df))]
    X, _ = split_features_target(df)
    buf = io.BytesIO()
    X.to_csv(buf, index=False)
    buf.seek(0)

    response = client.post(
        "/predict/batch",
        files={"file": ("batch.csv", buf.getvalue(), "text/csv")},
        params={"threshold": 0.5},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["n_rows"] == 5
    assert len(body["results"]) == 5
    assert "PatientID" in body["discarded_identifier_columns"]
    assert "REAL-0" not in response.text


def test_predict_batch_missing_columns(client: TestClient) -> None:
    csv_bytes = b"Age,Gender\n41,Female\n"
    response = client.post(
        "/predict/batch",
        files={"file": ("bad.csv", csv_bytes, "text/csv")},
    )
    assert response.status_code == 400
    assert "missing required feature columns" in response.json()["detail"].lower()


def test_model_metrics(client: TestClient) -> None:
    response = client.get("/model/metrics")
    assert response.status_code == 200, response.text
    body = response.json()
    assert "best_model" in body
    assert "test_metrics" in body
    assert "roc_auc" in body["test_metrics"]


def test_explain(client: TestClient) -> None:
    response = client.post(
        "/explain",
        json={"features": SAMPLE_FEATURES, "top_n": 5},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["explainer_type"]
    assert len(body["contributions"]) <= 5
    assert "clinical" not in body["disclaimer"].lower() or "not clinical" in body["disclaimer"].lower()
    assert "PatientID" not in json.dumps(body)


def test_openapi_docs(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    paths = schema["paths"]
    for route in (
        "/health",
        "/predict",
        "/predict/batch",
        "/model/metrics",
        "/explain",
        "/summary",
    ):
        assert route in paths
    assert "/explain/global" not in paths
    # PatientID should not be a required request property.
    patient = schema["components"]["schemas"]["PatientFeatures"]["properties"]
    assert "PatientID" not in patient


def test_predict_without_model_returns_503(client_without_model: TestClient) -> None:
    response = client_without_model.post(
        "/predict",
        json={"features": SAMPLE_FEATURES},
    )
    assert response.status_code == 503


def test_patient_features_model_roundtrip() -> None:
    features = PatientFeatures(**SAMPLE_FEATURES)
    assert features.Age == 41


def test_anonymize_never_keeps_source_ids() -> None:
    df = pd.DataFrame({"PatientID": ["SECRET-1", "SECRET-2"], "Age": [1, 2]})
    out = anonymize_patient_ids(df)
    assert list(out["PatientID"]) == ["ANON_0", "ANON_1"]
    assert "SECRET-1" not in out["PatientID"].astype(str).tolist()
