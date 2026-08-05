# 🏥 AI Patient Retention Analytics Platform

> A full-stack machine learning platform for predicting patient churn, explaining model decisions with SHAP, and providing privacy-conscious operational insights through an interactive dashboard.

---

## 🎥 Demo

### Live Demo
> *(Coming Soon – Vercel + Render Deployment)*

### Demo Video
> *(Add Loom or YouTube link here)*

---

## 📸 Screenshots

### Executive Dashboard

![Dashboard](docs/images/dashboard.png)

### Patient Risk Prediction

![Prediction](docs/images/prediction.png)

### SHAP Explainability

![SHAP](docs/images/shap.png)

### Batch Prediction

![Batch](docs/images/batch.png)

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

```bash
PYTHONPATH=src python3 -m models.train \
  --data data/raw/patient_churn_dataset.csv \
  --artifacts artifacts \
  --explain \
  --explain-output docs/images
```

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
