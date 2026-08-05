"""FastAPI application for patient churn prediction and SHAP explanations."""

from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.privacy import safe_log_extra
from api.registry import ModelRegistry, load_registry
from api.schemas import (
    BatchPredictResponse,
    ErrorResponse,
    ExplainRequest,
    ExplainResponse,
    HealthResponse,
    ModelMetricsResponse,
    PredictRequest,
    PredictResponse,
    SummaryRequest,
    SummaryResponse,
)
from api.services import (
    features_to_frame,
    parse_batch_csv,
    score_frame,
    top_contributions,
)
from explanation.exceptions import UnsupportedModelError
from llm.interventions import APPROVED_INTERVENTION_CATEGORIES
from llm.summary import gemini_configured, generate_operational_summary

logger = logging.getLogger("api")

# Tests may inject a registry before constructing TestClient.
_REGISTRY_OVERRIDE: ModelRegistry | None = None

API_DESCRIPTION = """
## Patient churn model API

Scores tabular engagement / satisfaction features with a saved sklearn pipeline
and optionally returns **SHAP model attributions**.

### Privacy
- Request bodies **must not** send `PatientID` (field is not part of the schema).
- Uploaded CSV `PatientID` / MRN columns are **discarded in memory** and never stored.
- Responses never include patient identifiers.
- Optional Gemini summaries receive **ML outputs only** (probability, label, feature names) — never names, emails, or MRNs.

### Responsible use
Outputs are **model scores and attributions only** — not clinical advice,
diagnoses, or care recommendations. AI-assisted text is explanatory only;
the deterministic ML probability is authoritative.
"""

router = APIRouter()


def configure_logging() -> None:
    """Configure root logging once for the API process."""
    level_name = os.environ.get("PATIENT_CHURN_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def _cors_origins() -> list[str]:
    raw = os.environ.get("PATIENT_CHURN_CORS_ORIGINS", "*")
    return [part.strip() for part in raw.split(",") if part.strip()]


def set_registry_override(registry: ModelRegistry | None) -> None:
    """Inject a registry for tests (call before constructing TestClient)."""
    global _REGISTRY_OVERRIDE
    _REGISTRY_OVERRIDE = registry


def get_registry(request: Request) -> ModelRegistry:
    """Resolve the process-wide model registry from app state."""
    return request.app.state.registry


def require_model(
    registry: Annotated[ModelRegistry, Depends(get_registry)],
) -> ModelRegistry:
    """Dependency that fails with HTTP 503 when no model is loaded."""
    if not registry.ready or registry.pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Model artifact is not loaded. Train and save "
                "artifacts/best_model.joblib or set PATIENT_CHURN_MODEL_PATH."
            ),
        )
    return registry


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    registry = _REGISTRY_OVERRIDE if _REGISTRY_OVERRIDE is not None else load_registry()
    app.state.registry = registry
    logger.info(
        "API startup complete",
        extra=safe_log_extra(
            model_loaded=registry.ready,
            explain_ready=registry.explain_ready,
        ),
    )
    yield
    logger.info("API shutdown")


@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["health"],
    summary="Service health and model readiness",
)
def health(
    registry: Annotated[ModelRegistry, Depends(get_registry)],
) -> HealthResponse:
    model_loaded = registry.ready
    return HealthResponse(
        status="ok" if model_loaded else "degraded",
        model_loaded=model_loaded,
        model_name=registry.model_name,
        metrics_loaded=bool(registry.metadata),
        explain_ready=registry.explain_ready,
        summary_ready=gemini_configured(),
    )


@router.post(
    "/predict",
    response_model=PredictResponse,
    tags=["predict"],
    summary="Predict churn for one patient feature vector",
)
def predict(
    body: PredictRequest,
    registry: Annotated[ModelRegistry, Depends(require_model)],
) -> PredictResponse:
    X = features_to_frame(body.features)
    results = score_frame(registry.pipeline, X, threshold=body.threshold)
    logger.info(
        "predict ok",
        extra=safe_log_extra(n_rows=1, model_name=registry.model_name),
    )
    return PredictResponse(
        model_name=registry.model_name or "unknown",
        result=results[0],
    )


@router.post(
    "/predict/batch",
    response_model=BatchPredictResponse,
    tags=["predict"],
    summary="Predict churn for a CSV upload (identifiers discarded)",
)
async def predict_batch(
    registry: Annotated[ModelRegistry, Depends(require_model)],
    file: UploadFile = File(
        ..., description="CSV with feature columns (no Churned label)"
    ),
    threshold: float = Query(0.5, ge=0.0, le=1.0),
) -> BatchPredictResponse:
    if file.content_type not in {
        None,
        "text/csv",
        "application/csv",
        "application/vnd.ms-excel",
        "application/octet-stream",
    }:
        logger.info(
            "Unexpected upload content-type; attempting CSV parse",
            extra=safe_log_extra(content_type=file.content_type),
        )

    raw = await file.read()
    try:
        X, discarded = parse_batch_csv(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if len(X) > 5000:
        raise HTTPException(
            status_code=400,
            detail="Batch size exceeds limit of 5000 rows per request.",
        )

    results = score_frame(registry.pipeline, X, threshold=threshold)
    logger.info(
        "predict/batch ok",
        extra=safe_log_extra(
            n_rows=len(results),
            discarded_id_cols=len(discarded),
            model_name=registry.model_name,
        ),
    )
    return BatchPredictResponse(
        model_name=registry.model_name or "unknown",
        n_rows=len(results),
        threshold=threshold,
        results=results,
        discarded_identifier_columns=discarded,
    )


@router.get(
    "/model/metrics",
    response_model=ModelMetricsResponse,
    tags=["model"],
    summary="Return holdout metrics from training metadata",
)
def model_metrics(
    registry: Annotated[ModelRegistry, Depends(require_model)],
) -> ModelMetricsResponse:
    if not registry.metadata:
        raise HTTPException(
            status_code=404,
            detail=(
                "Model metadata file not found. Expected a "
                "*.meta.json sidecar next to the joblib artifact."
            ),
        )
    meta = registry.metadata
    return ModelMetricsResponse(
        best_model=str(meta.get("best_model", registry.model_name or "unknown")),
        selection_metric=str(meta.get("selection_metric", "roc_auc")),
        test_metrics=dict(meta.get("test_metrics") or {}),
        n_train=meta.get("n_train"),
        n_test=meta.get("n_test"),
        all_models=meta.get("all_models"),
        source=str(registry.metrics_path or "in-memory"),
    )


@router.post(
    "/explain",
    response_model=ExplainResponse,
    tags=["explain"],
    summary="Individual SHAP explanation for one feature vector",
)
def explain(
    body: ExplainRequest,
    registry: Annotated[ModelRegistry, Depends(require_model)],
) -> ExplainResponse:
    if not registry.explain_ready:
        raise HTTPException(
            status_code=503,
            detail=(
                "SHAP explanations unavailable. Ensure "
                "artifacts/explain_background.csv exists (anonymized "
                "training sample) and the estimator type is supported."
            ),
        )

    X = features_to_frame(body.features)
    try:
        service = registry.build_explainer()
        local = service.explain_instance(X, row_index=0)
    except UnsupportedModelError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("SHAP explanation failed")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to compute SHAP explanation: {exc}",
        ) from exc

    pred = 1 if local.model_probability >= body.threshold else 0
    contributions = top_contributions(
        local.feature_names,
        local.feature_values,
        local.shap_values,
        top_n=body.top_n,
    )
    logger.info(
        "explain ok",
        extra=safe_log_extra(
            explainer_type=local.explainer_type,
            top_n=body.top_n,
            model_name=registry.model_name,
        ),
    )
    return ExplainResponse(
        model_name=registry.model_name or "unknown",
        explainer_type=local.explainer_type,
        churn_probability=float(local.model_probability),
        churn_prediction=pred,  # type: ignore[arg-type]
        threshold=body.threshold,
        base_value=float(local.base_value),
        contributions=contributions,
    )


@router.post(
    "/summary",
    response_model=SummaryResponse,
    tags=["summary"],
    summary="Optional AI-assisted operational summary of ML outputs",
)
def operational_summary(body: SummaryRequest) -> SummaryResponse:
    """Summarize authoritative ML outputs using Gemini with a safe fallback.

    Does not accept patient identifiers. Does not change the ML probability.
    """
    try:
        result = generate_operational_summary(
            churn_probability=body.churn_probability,
            churn_prediction=body.churn_prediction,
            threshold=body.threshold,
            model_name=body.model_name,
            top_feature_names=body.top_feature_names,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    logger.info(
        "summary ok",
        extra=safe_log_extra(
            source=result.source,
            gemini_available=result.gemini_available,
        ),
    )
    return SummaryResponse(
        label=result.label,
        summary=result.text,
        source=result.source,
        ml_probability=result.ml_probability,
        ml_prediction=result.ml_prediction,  # type: ignore[arg-type]
        approved_interventions=list(APPROVED_INTERVENTION_CATEGORIES),
        gemini_available=result.gemini_available,
        disclaimer=result.disclaimer,
    )


def create_app() -> FastAPI:
    """Build the FastAPI application with CORS, docs, and routes."""
    application = FastAPI(
        title="Patient Churn API",
        version="0.1.0",
        description=API_DESCRIPTION,
        lifespan=lifespan,
        responses={
            400: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins(),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def request_logging_middleware(request: Request, call_next: Any):
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "%s %s -> %s",
            request.method,
            request.url.path,
            response.status_code,
            extra=safe_log_extra(
                request_id=request_id,
                status_code=response.status_code,
                duration_ms=round(elapsed_ms, 2),
            ),
        )
        response.headers["X-Request-ID"] = request_id
        return response

    @application.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail, "error_code": f"http_{exc.status_code}"},
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s", request.url.path)
        return JSONResponse(
            status_code=500,
            content={
                "detail": (
                    "Internal server error. Check server logs "
                    "(no patient identifiers are logged)."
                ),
                "error_code": "internal_error",
            },
        )

    application.include_router(router)
    return application


app = create_app()
