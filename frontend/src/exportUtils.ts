import type { PredictionResult, SummaryResponse } from './types'
import { classifyRisk, riskBandLabel } from './risk'

function downloadBlob(filename: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime })
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = filename
  anchor.click()
  URL.revokeObjectURL(url)
}

/** Download scored batch rows as CSV (no patient identifiers). */
export function downloadBatchCsv(
  results: PredictionResult[],
  modelName: string,
): void {
  const header = [
    'row_index',
    'churn_probability',
    'churn_prediction',
    'risk_band',
    'threshold',
    'model_name',
  ]
  const lines = [header.join(',')]
  for (const row of results) {
    const band = classifyRisk(row.churn_probability)
    lines.push(
      [
        row.row_index,
        row.churn_probability.toFixed(6),
        row.churn_prediction,
        band,
        row.threshold,
        modelName,
      ].join(','),
    )
  }
  downloadBlob('batch_churn_scores.csv', `${lines.join('\n')}\n`, 'text/csv;charset=utf-8')
}

/** Build a printable non-clinical executive summary and open print dialog. */
export function printExecutiveReport(input: {
  modelName: string
  metrics: {
    roc_auc?: number
    precision?: number
    recall?: number
    f1?: number
    n_test?: number | null
  }
  recentCount: number
  lastProbability: number | null
  lastPrediction: 0 | 1 | null
  opsSummary: SummaryResponse | null
}): void {
  const pct = (v: number | undefined) =>
    v === undefined || Number.isNaN(v) ? '—' : `${(v * 100).toFixed(1)}%`
  const win = window.open('', '_blank', 'noopener,noreferrer,width=800,height=900')
  if (!win) return

  const aiBlock = input.opsSummary
    ? `<section>
        <h2>${input.opsSummary.label} (${input.opsSummary.source})</h2>
        <p>${escapeHtml(input.opsSummary.summary)}</p>
        <p><strong>Authoritative ML P(churn):</strong> ${pct(input.opsSummary.ml_probability)}</p>
        <p class="disclaimer">${escapeHtml(input.opsSummary.disclaimer)}</p>
      </section>`
    : '<p>No AI-assisted summary in this session.</p>'

  win.document.write(`<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Executive summary — AI Patient Retention Analytics Platform</title>
  <style>
    body { font-family: Georgia, serif; margin: 2rem; color: #1c2b24; line-height: 1.45; }
    h1 { font-size: 1.4rem; }
    h2 { font-size: 1.1rem; margin-top: 1.4rem; }
    .disclaimer { color: #5b6b63; font-size: 0.9rem; }
    ul { padding-left: 1.2rem; }
  </style>
</head>
<body>
  <h1>AI Patient Retention Analytics Platform</h1>
  <p class="disclaimer">
    Non-clinical executive summary for operational review. Model scores are statistical
    outputs only — not diagnoses, treatment advice, or care directives. No patient
    identifiers are included.
  </p>
  <section>
    <h2>Selected model metrics (holdout)</h2>
    <ul>
      <li>Selected model: ${escapeHtml(input.modelName || '—')}</li>
      <li>ROC-AUC: ${pct(input.metrics.roc_auc)}</li>
      <li>Precision: ${pct(input.metrics.precision)}</li>
      <li>Recall: ${pct(input.metrics.recall)}</li>
      <li>F1: ${pct(input.metrics.f1)}</li>
      <li>Holdout sample size: ${input.metrics.n_test ?? '—'}</li>
      <li>Session prediction count: ${input.recentCount}</li>
    </ul>
  </section>
  <section>
    <h2>Latest session score</h2>
    <ul>
      <li>Churn probability: ${input.lastProbability === null ? '—' : pct(input.lastProbability)}</li>
      <li>Predicted label: ${
        input.lastPrediction === null
          ? '—'
          : input.lastPrediction === 1
            ? 'Churn (1)'
            : 'Retain (0)'
      }</li>
      <li>Risk band: ${
        input.lastProbability === null
          ? '—'
          : riskBandLabel(classifyRisk(input.lastProbability))
      }</li>
    </ul>
  </section>
  ${aiBlock}
  <p class="disclaimer">Generated ${new Date().toISOString()} · Deterministic ML result remains authoritative.</p>
  <script>window.onload = () => window.print()</script>
</body>
</html>`)
  win.document.close()
}

function escapeHtml(value: string): string {
  return value
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
}
