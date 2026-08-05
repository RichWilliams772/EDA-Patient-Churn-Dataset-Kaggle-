# Optional Railway-oriented container for the FastAPI backend.
# Set root directory to repo root. Upload/include artifacts/ on the host
# (model files are gitignored by default).

FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt pyproject.toml README.md ./
COPY src ./src
COPY artifacts ./artifacts

RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir -e .

ENV PYTHONPATH=src
ENV PATIENT_CHURN_MODEL_PATH=artifacts/best_model.joblib
ENV PATIENT_CHURN_BACKGROUND_PATH=artifacts/explain_background.csv

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
