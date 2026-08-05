
# 🏥 AI Patient Retention Analytics Platform

> A full-stack machine learning platform for predicting patient churn, explaining model decisions with SHAP, and providing privacy-conscious operational insights through an interactive dashboard.

---

## 📸 Screenshots

<img width="1440" height="900" alt="Screenshot 2026-08-05 at 4 10 35 PM" src="https://github.com/user-attachments/assets/0719edae-9a21-4925-8790-93561f39a03b" />
<img width="1440" height="900" alt="Screenshot 2026-08-05 at 4 13 00 PM" src="https://github.com/user-attachments/assets/d6fb6f5c-5563-41b6-9657-60fe801ed4a3" />
<img width="1440" height="900" alt="Screenshot 2026-08-05 at 4 13 08 PM" src="https://github.com/user-attachments/assets/a798fe17-edee-4c3b-9110-9d56e1bb4596" />
<img width="1440" height="900" alt="Screenshot 2026-08-05 at 4 12 14 PM" src="https://github.com/user-attachments/assets/c3835e80-eb33-4a3e-b636-cbed53065959" />



---

# 📖 Overview

Patient retention is one of the largest operational challenges facing modern healthcare organizations. Missed appointments, declining engagement, and reduced patient satisfaction often precede patient churn, increasing operational costs and reducing continuity of care.

The AI Patient Retention Analytics Platform demonstrates how machine learning can be integrated into a production-style software application to assist healthcare administrators in identifying patients who may be at elevated risk of leaving a healthcare system.

Unlike a traditional notebook-based machine learning project, this platform combines:

- Machine learning
- Explainable AI (SHAP)
- REST APIs
- Interactive dashboards
- Batch prediction
- Optional LLM-assisted operational summaries

into a complete full-stack application.

> **This project is intended for educational and portfolio purposes and is not a clinical decision-support system.**

---

# ✨ Features

## 🤖 Machine Learning

- Logistic Regression
- Random Forest
- XGBoost
- Automatic best-model selection
- Model comparison metrics
- ROC-AUC evaluation
- Precision, Recall, and F1 scoring

---

## 📊 Explainable AI

Every prediction can be explained using SHAP.

The platform provides:

- Global feature importance
- Local feature contributions
- Individual prediction explanations
- SHAP visualization support

Model explanations describe how the trained model reaches predictions—they are **not clinical interpretations.**

---

## 🏥 Patient Prediction

Predict churn probability for an individual patient using:

- Demographics
- Appointment history
- Satisfaction scores
- Insurance information
- Portal usage
- Billing information
- Provider ratings

The platform returns:

- Churn probability
- Risk level
- Selected model
- SHAP explanation
- Optional AI-assisted operational summary

---

## 📁 Batch Prediction

Upload an entire CSV containing patient features.

The platform automatically provides:

- Churn probabilities
- Risk labels
- Risk distribution
- Average probability
- Batch summary
- Downloadable scored CSV

---

## 📈 Interactive Dashboard

The React dashboard provides:

- Executive overview
- API status
- Model health
- Model comparison
- Confusion matrix
- ROC metrics
- SHAP visualizations
- Risk dashboard
- Prediction history
- Batch analytics

---

## 🤖 AI-Assisted Operational Summaries

When configured with a Google Gemini API key, the platform generates operational summaries describing model outputs.

Important:

- ML predictions remain authoritative.
- Gemini never replaces the deterministic prediction.
- No patient identifiers are transmitted.
- Responses are clearly labeled as AI-assisted.

If Gemini is unavailable, deterministic fallback summaries are automatically returned.

---

# 🏗 System Architecture

```
                Patient Features
                       │
                       ▼
              Feature Engineering
                       │
                       ▼
          Machine Learning Pipeline
       (LogReg • RF • XGBoost)
                       │
        ┌──────────────┴──────────────┐
        ▼                             ▼
 Prediction API                 SHAP Engine
        │                             │
        └──────────────┬──────────────┘
                       ▼
                FastAPI Backend
                       │
         ┌─────────────┴─────────────┐
         ▼                           ▼
 React Dashboard          Gemini (Optional)
```

---

# 🛠 Technology Stack

| Layer | Technologies |
|---------|-------------|
| Frontend | React, Vite, TypeScript |
| Backend | FastAPI, Python |
| Machine Learning | Scikit-Learn, XGBoost |
| Explainability | SHAP |
| Data | Pandas, NumPy |
| API | FastAPI |
| Visualization | Recharts |
| AI | Google Gemini |
| Testing | Pytest |
| Deployment | Vercel + Render |

---

# 📂 Project Structure

```
patient-churn-analysis/

├── frontend/
├── src/
│   ├── api/
│   ├── data/
│   ├── evaluation/
│   ├── explanation/
│   ├── features/
│   ├── models/
│   └── llm/
│
├── artifacts/
├── docs/
├── notebooks/
├── tests/
└── README.md
```

---

# 🚀 Getting Started

## Clone

```bash
git clone https://github.com/RichWilliams772/patient-churn-analysis.git

cd patient-churn-analysis
```

---

## Install

```bash
python -m venv .venv

source .venv/bin/activate

pip install -r requirements.txt

pip install -e .
```

---

## Train the Model
=======
# Patient Churn Analysis

Reusable Python package for predicting patient churn from behavior and satisfaction signals. Refactored from the original Kaggle notebook while **preserving** [`richellew-patientchurn-eda.ipynb`](richellew-patientchurn-eda.ipynb) unchanged.

## Important limitations & responsible use

This project is an **analytical / engineering demo**, not a medical device and not clinical decision-support software.

- **Do not** use scores or SHAP plots to diagnose, treat, discharge, or deny care.
- Model outputs are **statistical associations** learned from tabular features. They are **not causal** and are **not clinical interpretations**.
- SHAP explanations describe how *this fitted model* uses transformed features for a given sample. High SHAP magnitude means strong influence on the **model output**, not proven clinical importance.
- Correlated features (for example recency fields or satisfaction components) can split or inflate attributions; treat rankings as approximate.
- Class imbalance, label definition, and possible leakage from inactivity-related features can distort both metrics and explanations. Validate label semantics before any operational use.
- Results on synthetic smoke data are for testing only and must not be presented as real-world performance.

If you adapt this code for a healthcare setting, involve clinical, privacy, and compliance stakeholders; follow applicable regulation; and document intended use, monitoring, and human oversight.

## Dataset

The notebook uses `patient_churn_dataset.csv` from Kaggle (`/kaggle/input/patientchurndataset/…`).

1. Download the dataset from Kaggle (same source as the original notebook).
2. Place the file at:

```text
data/raw/patient_churn_dataset.csv
```

Expected columns (from the original notebook):

`PatientID`, `Age`, `Gender`, `State`, `Tenure_Months`, `Specialty`, `Insurance_Type`, `Visits_Last_Year`, `Missed_Appointments`, `Days_Since_Last_Visit`, `Last_Interaction_Date`, `Overall_Satisfaction`, `Wait_Time_Satisfaction`, `Staff_Satisfaction`, `Provider_Rating`, `Avg_Out_Of_Pocket_Cost`, `Billing_Issues`, `Portal_Usage`, `Referrals_Made`, `Distance_To_Facility_Miles`, `Churned`

For local smoke tests without Kaggle access, synthetic data matching this schema is generated inside the test suite (`data.synthetic`).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# macOS + XGBoost: OpenMP is required
# brew install libomp
```

## Project layout

```text
src/
  data/          # load, schema, stratified split, synthetic helpers
  features/      # FeatureEngineer + ColumnTransformer preprocessing
  models/        # LogReg / RF / XGBoost builders, train, persist
  evaluation/    # ROC-AUC, precision, recall, F1, confusion matrix
  explanation/   # SHAP ExplanationService + plot writers
  api/           # FastAPI service (predict, batch, metrics, explain, summary)
  llm/           # Optional Gemini operational summaries + fallback
frontend/        # React + Vite console for the API
notebooks/       # thin training notebook (imports the package)
docs/images/     # SHAP global/local plots
tests/
artifacts/       # saved best model (gitignored)
richellew-patientchurn-eda.ipynb   # original notebook (preserved)
```

## Leakage controls

- Stratified train/test split before fitting.
- `FeatureEngineer` learns the recency `as_of` date from **training rows only**.
- Imputation, scaling, and one-hot encoding live inside an sklearn `Pipeline` and are fit on training data only.
- `PatientID` and raw `Last_Interaction_Date` are dropped before modeling.

## Train models

Trains Logistic Regression, Random Forest, and XGBoost; selects the best by test ROC-AUC; saves the full pipeline (features + preprocessing + estimator):
>>>>>>> 79db2e6 (Upgrade patient churn analytics platform)

```bash
PYTHONPATH=src python3 -m models.train \
  --data data/raw/patient_churn_dataset.csv \
  --artifacts artifacts \
  --explain \
  --explain-output docs/images
```

<<<<<<< HEAD
---

## Start Backend

```bash
PYTHONPATH=src uvicorn api.main:app --host 0.0.0.0 --port 8000
```

---

## Start Frontend

```bash
cd frontend

npm install

npm run dev
```

Frontend:

```
http://localhost:5173
```

Backend API:

```
http://localhost:8000
```

Swagger Documentation:

```
http://localhost:8000/docs
```

---

# 📊 Model Performance

| Model | ROC-AUC | Precision | Recall | F1 |
|--------|---------|-----------|--------|----|
| Logistic Regression | 0.614 | 0.761 | 0.619 | 0.683 |
| Random Forest | 0.626 | 0.701 | 0.861 | 0.773 |
| **XGBoost** | **0.646** | **0.752** | **0.766** | **0.759** |

Selected Production Model:

**XGBoost**

---

# 🔒 Privacy & Responsible AI

This platform is designed for educational and engineering purposes.

- No patient identifiers are required for prediction.
- Uploaded identifiers are discarded.
- SHAP values explain model behavior only.
- Outputs are not clinical recommendations.
- AI summaries never replace deterministic model predictions.
- Human review remains essential for operational decisions.

---

# 🚀 Deployment

## Frontend

Deploy with **Vercel**.

## Backend

Deploy with **Render** or **Railway**.

Environment variables:

```
PATIENT_CHURN_MODEL_PATH
PATIENT_CHURN_BACKGROUND_PATH
PATIENT_CHURN_CORS_ORIGINS
GEMINI_API_KEY
GEMINI_MODEL
VITE_API_BASE_URL
```

---

# 🔮 Future Improvements

- Docker deployment
- Authentication and user roles
- PostgreSQL integration
- Real-time monitoring
- Model retraining pipeline
- Drift detection
- CI/CD with GitHub Actions
- Cloud deployment on AWS or Azure

---

# 👩🏽‍💻 Author

**Richelle Williams**

Ph.D. Student, Electrical Engineering & Computer Science  
Florida Atlantic University

**Research Interests**

- Artificial Intelligence
- Machine Learning
- Data Engineering
- Explainable AI
- Intelligent Infrastructure
- Healthcare Analytics



---

⭐ If you found this project interesting, consider giving it a star!
=======
Artifacts:

- `artifacts/best_model.joblib` — fitted pipeline
- `artifacts/best_model.meta.json` — metrics and run metadata
- `artifacts/model_comparison.csv` — side-by-side metrics
- `artifacts/explain_background.csv` — anonymized SHAP background (`ANON_*` IDs only)
- `docs/images/shap_*.png` — SHAP plots when `--explain` is set

## FastAPI service

Serve the saved model over HTTP (OpenAPI docs at `/docs`):

```bash
# Train first so artifacts/best_model.joblib (+ explain_background.csv) exist
PYTHONPATH=src python3 -m models.train --data data/raw/patient_churn_dataset.csv

PYTHONPATH=src uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Environment variables:

| Variable | Purpose |
|---|---|
| `PATIENT_CHURN_MODEL_PATH` | Path to `best_model.joblib` |
| `PATIENT_CHURN_BACKGROUND_PATH` | Anonymized SHAP background CSV |
| `PATIENT_CHURN_CORS_ORIGINS` | Comma-separated CORS origins (default `*`) |
| `PATIENT_CHURN_LOG_LEVEL` | Logging level (default `INFO`) |
| `GEMINI_API_KEY` | Optional; enables Gemini for `/summary` (fallback always works) |
| `GEMINI_MODEL` | Optional Gemini model id (default `gemini-2.0-flash`) |

Endpoints:

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness + model / explain / Gemini readiness |
| `POST` | `/predict` | Score one feature vector (JSON) |
| `POST` | `/predict/batch` | Score a CSV upload (multipart) |
| `GET` | `/model/metrics` | Holdout metrics from training metadata |
| `POST` | `/explain` | Individual SHAP contributions for one vector |
| `POST` | `/summary` | Optional AI-assisted operational summary (ML outputs only) |

### Privacy (API)

- `PatientID` is **not** part of the JSON request schema.
- CSV uploads may include `PatientID` / MRN columns; they are **discarded in memory** and never written to disk or returned.
- Logs record request metadata (path, status, latency, row counts) — **not** patient identifiers or full feature payloads.
- Training writes `explain_background.csv` with `ANON_*` placeholders only.

Example single prediction:

```bash
curl -s http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"features":{"Age":41,"Gender":"Female","State":"PA","Tenure_Months":62,"Specialty":"Pediatrics","Insurance_Type":"Medicaid","Visits_Last_Year":1,"Missed_Appointments":0,"Days_Since_Last_Visit":564,"Last_Interaction_Date":"2023-01-15","Overall_Satisfaction":3.5,"Wait_Time_Satisfaction":4.9,"Staff_Satisfaction":3.8,"Provider_Rating":4.2,"Avg_Out_Of_Pocket_Cost":306,"Billing_Issues":0,"Portal_Usage":0,"Referrals_Made":3,"Distance_To_Facility_Miles":21.4},"threshold":0.5}'
```

## React frontend

A Vite + React console — **AI Patient Retention Analytics Platform** — lives in [`frontend/`](frontend/).

```bash
# terminal 1 — API
PYTHONPATH=src uvicorn api.main:app --host 0.0.0.0 --port 8000

# terminal 2 — UI
cd frontend && npm install && npm run dev
```

Local API default: `http://127.0.0.1:8000` via `VITE_API_BASE_URL` (see `frontend/.env.example`).

Production build:

```bash
cd frontend && npm run build
```

Dashboard highlights: live metrics cards, model comparison chart, confusion matrix, batch risk distribution + CSV download, printable executive report. See [`frontend/README.md`](frontend/README.md).

### Deploy frontend (Vercel)

1. Root directory: `frontend`
2. Env: `VITE_API_BASE_URL=https://<your-api-host>`
3. Uses `frontend/vercel.json` for SPA routing

### Deploy backend (Render or Railway)

- **Render**: use root [`render.yaml`](render.yaml), or create a Web Service with  
  `pip install -r requirements.txt && pip install -e .` and  
  `PYTHONPATH=src uvicorn api.main:app --host 0.0.0.0 --port $PORT`
- **Railway**: use root [`Dockerfile`](Dockerfile), or the same start command
- Upload/include `artifacts/best_model.joblib`, `artifacts/best_model.meta.json`, and `artifacts/explain_background.csv` (gitignored by default)
- Set `PATIENT_CHURN_CORS_ORIGINS` to your Vercel origin
- Optionally set `GEMINI_API_KEY` (summary falls back if unset)
- Do not commit secrets

## Optional AI-assisted operational summary

`POST /summary` accepts **ML outputs only** (probability, predicted label, threshold, model name, optional SHAP feature names). It never accepts names, emails, MRNs, or other identifiers.

- The deterministic ML probability remains the source of truth (echoed back as `ml_probability`).
- Gemini may only discuss those outputs and an allow-listed set of operational intervention categories.
- If `GEMINI_API_KEY` is missing or the Gemini call fails, a deterministic **fallback** summary is returned.
- Responses are labeled as an **AI-assisted operational summary** and include a non-clinical disclaimer.

## Predict

```python
from models.persist import load_pipeline
from models.train import predict_churn
from data.load import load_raw_data, split_features_target

pipeline = load_pipeline("artifacts/best_model.joblib")
X, _ = split_features_target(load_raw_data("data/raw/patient_churn_dataset.csv"))
labels, proba = predict_churn(pipeline, X)
```

## SHAP explainability

Reusable service: `explanation.ExplanationService`.

- **Global importance** — mean `|SHAP|` over a sample (`global_importance`).
- **Individual explanations** — per-feature SHAP values for one row (`explain_instance`).
- **Plots** — written under `docs/images/` (global bar chart + local contribution chart).
- **Supported estimators** — `LogisticRegression` (linear explainer), `RandomForestClassifier` (tree explainer), and `XGBClassifier` (tree explainer, with automatic permutation fallback if the installed SHAP/XGBoost pair cannot load the booster).
- **Unsupported models** — raise `UnsupportedModelError` (or are skipped when training with `--explain`); no fabricated attributions.

```python
from explanation import ExplanationService
from explanation.plotting import save_global_importance_plot, save_local_explanation_plot

service = ExplanationService(pipeline, X_train, max_background=100)
importance = service.global_importance(X_test)
local = service.explain_instance(X_test, row_index=0)

save_global_importance_plot(importance, "docs/images/shap_global_importance.png")
save_local_explanation_plot(local, "docs/images/shap_local_explanation.png")
```

Or via CLI after a model is saved:

```bash
PYTHONPATH=src python3 -m explanation.explain \
  --model artifacts/best_model.joblib \
  --data data/raw/patient_churn_dataset.csv \
  --output docs/images
```

SHAP plot titles and footnotes state that outputs are **model attributions only**, not clinical advice.

## Tests

```bash
PYTHONPATH=src pytest -q
```

## Notebooks

- `richellew-patientchurn-eda.ipynb` — original Kaggle EDA (do not treat as the training source of truth).
- `notebooks/train_and_evaluate.ipynb` — thin notebook that calls the package APIs.
