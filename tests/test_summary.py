"""Tests for optional Gemini operational summaries and fallbacks."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from api.main import create_app, set_registry_override
from api.registry import ModelRegistry
from llm.interventions import APPROVED_INTERVENTION_CATEGORIES, SUMMARY_LABEL
from llm.summary import (
    assert_no_identifiers,
    build_fallback_summary,
    generate_operational_summary,
)


def test_assert_no_identifiers_rejects_email() -> None:
    with pytest.raises(ValueError, match="identifier"):
        assert_no_identifiers({"email": "a@b.com", "churn_probability": 0.2})


def test_assert_no_identifiers_allows_model_fields() -> None:
    assert_no_identifiers(
        {
            "churn_probability": 0.8,
            "churn_prediction": 1,
            "model_name": "xgboost",
            "top_feature_names": ["num__Overall_Satisfaction"],
        }
    )


def test_fallback_summary_labels_ai_and_keeps_ml_probability() -> None:
    summary = build_fallback_summary(
        churn_probability=0.81,
        churn_prediction=1,
        threshold=0.5,
        model_name="random_forest",
        top_feature_names=["num__Days_Since_Last_Visit"],
    )
    assert summary.source == "fallback"
    assert summary.ml_probability == 0.81
    assert summary.label == SUMMARY_LABEL
    assert "AI-assisted" in summary.text or "AI-assisted" in summary.label
    assert "0.81" in summary.text or "81.0%" in summary.text
    assert summary.approved_interventions_used == APPROVED_INTERVENTION_CATEGORIES
    assert "diagnos" not in summary.text.lower() or "not" in summary.text.lower()


def test_generate_uses_fallback_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    summary = generate_operational_summary(
        churn_probability=0.4,
        churn_prediction=0,
        threshold=0.5,
        model_name="logistic_regression",
    )
    assert summary.source == "fallback"
    assert summary.gemini_available is False


def test_generate_falls_back_when_gemini_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    with patch("llm.summary._call_gemini", side_effect=RuntimeError("down")):
        summary = generate_operational_summary(
            churn_probability=0.66,
            churn_prediction=1,
            threshold=0.5,
            model_name="xgboost",
            top_feature_names=["num__Missed_Rate"],
        )
    assert summary.source == "fallback"
    assert summary.ml_probability == 0.66


def test_generate_uses_gemini_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    with patch(
        "llm.summary._call_gemini",
        return_value="AI-assisted operational summary: ML P(churn)=70%.",
    ):
        summary = generate_operational_summary(
            churn_probability=0.7,
            churn_prediction=1,
            threshold=0.5,
            model_name="xgboost",
        )
    assert summary.source == "gemini"
    assert summary.ml_probability == 0.7
    assert "AI-assisted" in summary.text


@pytest.fixture
def summary_client():
    set_registry_override(ModelRegistry())
    app = create_app()
    with TestClient(app) as client:
        yield client
    set_registry_override(None)


def test_summary_endpoint_fallback(summary_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    response = summary_client.post(
        "/summary",
        json={
            "churn_probability": 0.77,
            "churn_prediction": 1,
            "threshold": 0.5,
            "model_name": "random_forest",
            "top_feature_names": ["num__Overall_Satisfaction"],
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["source"] == "fallback"
    assert body["ml_probability"] == 0.77
    assert body["label"]
    assert "AI-assisted" in body["label"] or "AI-assisted" in body["summary"]
    assert body["approved_interventions"]
    assert "PatientID" not in response.text


def test_health_includes_summary_ready(
    summary_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    response = summary_client.get("/health")
    assert response.status_code == 200
    assert "summary_ready" in response.json()
    assert response.json()["summary_ready"] is False
