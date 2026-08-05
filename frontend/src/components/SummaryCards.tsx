import type { HealthResponse, ModelMetricsResponse } from '../types'

interface SummaryCardsProps {
  health: HealthResponse | null
  metrics: ModelMetricsResponse | null
  recentCount: number
}

function formatPct(value: number | undefined): string {
  if (value === undefined || Number.isNaN(value)) return '—'
  return `${(value * 100).toFixed(1)}%`
}

export function SummaryCards({
  health,
  metrics,
  recentCount,
}: SummaryCardsProps) {
  const tm = metrics?.test_metrics

  const cards = [
    {
      label: 'Selected model',
      value: metrics?.best_model ?? health?.model_name ?? '—',
      meta: health
        ? `API ${health.status}${health.explain_ready ? ' · SHAP ready' : ''}`
        : 'Waiting for API',
    },
    {
      label: 'ROC-AUC',
      value: formatPct(tm?.roc_auc),
      meta: 'Holdout discrimination',
    },
    {
      label: 'Precision',
      value: formatPct(tm?.precision),
      meta: 'Holdout positive predictive value',
    },
    {
      label: 'Recall',
      value: formatPct(tm?.recall),
      meta: 'Holdout sensitivity',
    },
    {
      label: 'F1 score',
      value: formatPct(tm?.f1),
      meta: 'Holdout F1',
    },
    {
      label: 'Holdout sample size',
      value: metrics?.n_test != null ? String(metrics.n_test) : '—',
      meta: metrics?.n_train != null ? `Train n=${metrics.n_train}` : 'From model metadata',
    },
    {
      label: 'Session prediction count',
      value: String(recentCount),
      meta: 'Browser session only · no identifiers stored',
    },
  ]

  return (
    <section aria-labelledby="summary-heading" className="section">
      <div className="section-head">
        <h2 id="summary-heading">Executive dashboard</h2>
        <p>
          Live values from <code>/model/metrics</code> and session state. Scores
          are model outputs only — not clinical advice.
        </p>
      </div>
      <div className="summary-grid summary-grid-wide" role="list">
        {cards.map((card) => (
          <article className="summary-card" role="listitem" key={card.label}>
            <p className="summary-label">{card.label}</p>
            <p className="summary-value">{card.value}</p>
            <p className="summary-meta">{card.meta}</p>
          </article>
        ))}
      </div>
    </section>
  )
}
