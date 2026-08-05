"""Optional Gemini operational summaries for churn model outputs.

The deterministic ML probability remains authoritative. Gemini may only
restate model outputs and choose from approved intervention categories.
Identifiers are never accepted in the summary payload.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from llm.interventions import (
    APPROVED_INTERVENTION_CATEGORIES,
    FORBIDDEN_PAYLOAD_KEYS,
    SUMMARY_DISCLAIMER,
    SUMMARY_LABEL,
)

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-2.0-flash"


@dataclass(frozen=True)
class OperationalSummary:
    """AI-assisted or fallback operational summary."""

    text: str
    source: Literal["gemini", "fallback"]
    label: str
    ml_probability: float
    ml_prediction: int
    approved_interventions_used: tuple[str, ...]
    disclaimer: str
    gemini_available: bool


def gemini_configured() -> bool:
    """Return True when a Gemini API key is present in the environment."""
    return bool(os.environ.get("GEMINI_API_KEY", "").strip())


def assert_no_identifiers(payload: dict[str, Any]) -> None:
    """Reject payloads that include identifier-like keys.

    Raises
    ------
    ValueError
        If any forbidden key is present (case-insensitive).
    """
    for key in payload:
        normalized = str(key).lower().replace("-", "_").replace(" ", "_")
        if normalized in FORBIDDEN_PAYLOAD_KEYS:
            raise ValueError(
                f"Summary payload must not include identifier field '{key}'. "
                "Do not send names, emails, MRNs, or other PII/PHI."
            )


def build_fallback_summary(
    *,
    churn_probability: float,
    churn_prediction: int,
    threshold: float,
    model_name: str,
    top_feature_names: list[str] | None = None,
) -> OperationalSummary:
    """Deterministic template used when Gemini is unavailable or fails."""
    label = "churn" if churn_prediction == 1 else "retain"
    pct = churn_probability * 100.0
    features = top_feature_names or []
    feature_clause = (
        f" Top model attribution features (names only): {', '.join(features[:5])}."
        if features
        else ""
    )
    interventions = "; ".join(APPROVED_INTERVENTION_CATEGORIES)
    text = (
        f"{SUMMARY_LABEL}: The ML model ({model_name}) estimated "
        f"P(churn)={pct:.1f}% with predicted label '{label}' at threshold "
        f"{threshold:.2f}. The ML probability is authoritative."
        f"{feature_clause} "
        f"Approved operational follow-up categories to consider (not clinical "
        f"orders): {interventions}. Do not invent patient facts or diagnoses."
    )
    return OperationalSummary(
        text=text,
        source="fallback",
        label=SUMMARY_LABEL,
        ml_probability=churn_probability,
        ml_prediction=churn_prediction,
        approved_interventions_used=APPROVED_INTERVENTION_CATEGORIES,
        disclaimer=SUMMARY_DISCLAIMER,
        gemini_available=gemini_configured(),
    )


def _build_prompt(
    *,
    churn_probability: float,
    churn_prediction: int,
    threshold: float,
    model_name: str,
    top_feature_names: list[str],
) -> str:
    interventions = "\n".join(f"- {item}" for item in APPROVED_INTERVENTION_CATEGORIES)
    features = ", ".join(top_feature_names[:8]) if top_feature_names else "(none provided)"
    return f"""You write brief operational summaries for a patient-retention analytics tool.

Hard rules:
- The ML churn probability is the source of truth. Never contradict or replace it.
- Do not diagnose patients, invent symptoms, labs, history, or any clinical findings.
- Do not invent patient facts not present in the MODEL OUTPUTS block.
- Do not mention names, emails, MRNs, phone numbers, or other identifiers.
- You may only recommend interventions from the APPROVED list below (paraphrase allowed, no new categories).
- Clearly write that this is an AI-assisted operational summary.
- Keep to 3-5 short sentences.

MODEL OUTPUTS (authoritative):
- model_name: {model_name}
- churn_probability: {churn_probability:.4f}
- churn_prediction: {churn_prediction}
- threshold: {threshold:.4f}
- top_shap_feature_names: {features}

APPROVED INTERVENTION CATEGORIES:
{interventions}
"""


def _call_gemini(prompt: str, *, timeout_s: float = 20.0) -> str:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")

    model = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent"
    )
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 320,
        },
    }
    with httpx.Client(timeout=timeout_s) as client:
        response = client.post(url, params={"key": api_key}, json=body)
        response.raise_for_status()
        data = response.json()

    try:
        text = data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Unexpected Gemini response shape") from exc
    text = str(text).strip()
    if not text:
        raise RuntimeError("Gemini returned empty text")
    if "AI-assisted" not in text and "ai-assisted" not in text.lower():
        text = f"{SUMMARY_LABEL}. {text}"
    return text


def generate_operational_summary(
    *,
    churn_probability: float,
    churn_prediction: int,
    threshold: float,
    model_name: str,
    top_feature_names: list[str] | None = None,
    extra_payload: dict[str, Any] | None = None,
) -> OperationalSummary:
    """Generate an optional Gemini summary with safe fallback.

    Parameters
    ----------
    churn_probability, churn_prediction, threshold, model_name:
        Authoritative ML outputs.
    top_feature_names:
        Optional SHAP feature *names* only (no patient identifiers).
    extra_payload:
        Optional dict checked for forbidden identifier keys, then ignored
        for generation (only ML fields are sent to Gemini).
    """
    check_payload = {
        "churn_probability": churn_probability,
        "churn_prediction": churn_prediction,
        "threshold": threshold,
        "model_name": model_name,
        "top_feature_names": top_feature_names or [],
    }
    if extra_payload:
        check_payload.update(extra_payload)
    assert_no_identifiers(check_payload)

    features = [str(name) for name in (top_feature_names or [])][:12]
    fallback = build_fallback_summary(
        churn_probability=churn_probability,
        churn_prediction=churn_prediction,
        threshold=threshold,
        model_name=model_name,
        top_feature_names=features,
    )

    if not gemini_configured():
        logger.info("Gemini not configured; using fallback operational summary")
        return fallback

    prompt = _build_prompt(
        churn_probability=churn_probability,
        churn_prediction=churn_prediction,
        threshold=threshold,
        model_name=model_name,
        top_feature_names=features,
    )
    try:
        text = _call_gemini(prompt)
    except Exception as exc:  # noqa: BLE001 - always fall back safely
        logger.warning("Gemini summary unavailable; using fallback: %s", exc)
        return fallback

    return OperationalSummary(
        text=text,
        source="gemini",
        label=SUMMARY_LABEL,
        ml_probability=churn_probability,
        ml_prediction=churn_prediction,
        approved_interventions_used=APPROVED_INTERVENTION_CATEGORIES,
        disclaimer=SUMMARY_DISCLAIMER,
        gemini_available=True,
    )
