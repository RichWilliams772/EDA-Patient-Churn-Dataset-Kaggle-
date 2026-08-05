# Patient Churn Frontend

React + Vite UI for the **AI Patient Retention Analytics Platform** FastAPI service.

## Features

- Executive dashboard cards from live `/model/metrics` (selected model, ROC-AUC, precision, recall, F1, holdout n, session count)
- Model comparison bar chart + selected-model confusion matrix
- Single-patient prediction form (no `PatientID`) with risk band, gauge, and top SHAP contributors
- Batch CSV upload with risk distribution, preview, and scored CSV download
- Recent predictions table (browser session only)
- Optional AI-assisted operational summary (ML outputs only; labeled; fallback when Gemini unavailable)
- Print / download non-clinical executive report
- Responsive, keyboard-accessible layout with skip link

## Local run

```bash
# terminal 1 — API (repo root)
PYTHONPATH=src uvicorn api.main:app --host 0.0.0.0 --port 8000

# terminal 2 — UI
cd frontend
cp .env.example .env.local   # optional; defaults to http://127.0.0.1:8000
npm install
npm run dev
```

Default API base: `http://127.0.0.1:8000` (override with `VITE_API_BASE_URL`).

## Build

```bash
cd frontend
npm run build
npm run preview
```

## Vercel deployment

1. Import the GitHub repo in Vercel.
2. Set **Root Directory** to `frontend`.
3. Build command: `npm run build` · Output: `dist`.
4. Set environment variable `VITE_API_BASE_URL` to your public API origin (Render/Railway), e.g. `https://your-api.onrender.com` (no trailing slash).
5. Deploy. SPA rewrites are in `vercel.json`.

## Privacy

This UI never asks for patient identifiers. Recent scores are stored in `localStorage` without IDs. Batch uploads may contain ID columns; the API discards them in memory. Reports and downloads exclude names, emails, and MRNs.
