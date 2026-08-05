import type { SummaryResponse } from '../types'

interface OperationalSummaryProps {
  summary: SummaryResponse | null
  enabled: boolean
  onEnabledChange: (value: boolean) => void
  busy: boolean
}

export function OperationalSummaryPanel({
  summary,
  enabled,
  onEnabledChange,
  busy,
}: OperationalSummaryProps) {
  return (
    <section className="panel" aria-labelledby="ops-summary-heading">
      <div className="row-between">
        <h3 id="ops-summary-heading">AI Operational Insights</h3>
        <label className="toggle-inline">
          <input
            type="checkbox"
            checked={enabled}
            disabled={busy}
            onChange={(e) => onEnabledChange(e.target.checked)}
          />
          Request AI-assisted summary
        </label>
      </div>
      <p className="muted">
        Optional. Uses model probability and approved intervention categories
        only. Never sends names, emails, or MRNs. The ML score stays
        authoritative.
      </p>
      {!enabled ? (
        <p className="muted">Enable the checkbox, then run Predict.</p>
      ) : null}
      {summary ? (
        <div className="ai-summary">
          <p className="ai-badge" role="status">
            {summary.label} · source: {summary.source}
          </p>
          <p className="ai-text">{summary.summary}</p>
          <p className="muted">
            Authoritative ML P(churn)={(summary.ml_probability * 100).toFixed(1)}%
            (label {summary.ml_prediction})
          </p>
          <ul className="intervention-list">
            {summary.approved_interventions.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
          <p className="disclaimer">{summary.disclaimer}</p>
        </div>
      ) : null}
    </section>
  )
}
