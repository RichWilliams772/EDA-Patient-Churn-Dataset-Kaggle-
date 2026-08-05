import type { ShapContribution } from '../types'
import { classifyRisk, riskBandClass, riskBandLabel } from '../risk'
import { formatFeatureName } from '../formatFeatureName'

interface RiskDisplayProps {
  probability: number | null
  prediction: 0 | 1 | null
  threshold: number
  modelName?: string
  disclaimer?: string
  topContributors?: ShapContribution[]
  predictedAt?: string | null
}

export function RiskDisplay({
  probability,
  prediction,
  threshold,
  modelName,
  disclaimer,
  topContributors = [],
  predictedAt = null,
}: RiskDisplayProps) {
  if (probability === null || prediction === null) {
    return (
      <section className="panel" aria-labelledby="risk-heading">
        <h3 id="risk-heading">Prediction results</h3>
        <p className="empty-title">No prediction yet</p>
        <p className="muted">
          Run the model to view churn probability, risk band, model name, and
          threshold.
        </p>
      </section>
    )
  }

  const pct = Math.round(probability * 100)
  const band = classifyRisk(probability)
  const bandLabel = riskBandLabel(band)
  const timestampLabel = predictedAt
    ? new Date(predictedAt).toLocaleString()
    : '—'

  return (
    <section className="panel" aria-labelledby="risk-heading">
      <h3 id="risk-heading">Prediction results</h3>
      <div className="risk-layout">
        <div
          className={`risk-meter ${riskBandClass(band)}`}
          role="img"
          aria-label={`Churn probability ${pct} percent, ${bandLabel} risk band`}
        >
          <span className="risk-pct">{pct}%</span>
          <span className="risk-band">{bandLabel} risk</span>
        </div>
        <dl className="risk-details">
          <div>
            <dt>Churn probability</dt>
            <dd>{(probability * 100).toFixed(1)}%</dd>
          </div>
          <div>
            <dt>Predicted label</dt>
            <dd>{prediction === 1 ? 'Churn (1)' : 'Retain (0)'}</dd>
          </div>
          <div>
            <dt>Risk band</dt>
            <dd>{bandLabel}</dd>
          </div>
          <div>
            <dt>Model</dt>
            <dd>{modelName ?? '—'}</dd>
          </div>
          <div>
            <dt>Decision threshold</dt>
            <dd>{threshold.toFixed(2)}</dd>
          </div>
          <div>
            <dt>Prediction timestamp</dt>
            <dd>
              <time dateTime={predictedAt ?? undefined}>{timestampLabel}</time>
            </dd>
          </div>
        </dl>
      </div>
      <div
        className="risk-bar"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={pct}
        aria-label={`Churn probability ${pct} percent`}
      >
        <div className={`risk-bar-fill ${riskBandClass(band)}`} style={{ width: `${pct}%` }} />
        <div
          className="risk-threshold"
          style={{ left: `${threshold * 100}%` }}
          title={`Decision threshold ${threshold}`}
        />
      </div>
      <p className="muted">
        Risk bands (operational): Low below 0.35 · Moderate 0.35–0.64 · High 0.65
        or above. Not clinical severity.
      </p>
      {topContributors.length > 0 ? (
        <div className="top-shap">
          <h4>Top SHAP contributors</h4>
          <ol>
            {topContributors.slice(0, 5).map((item) => (
              <li key={item.feature}>
                <span>{formatFeatureName(item.feature)}</span>
                <span> · SHAP {item.shap_value.toFixed(4)}</span>
              </li>
            ))}
          </ol>
        </div>
      ) : null}
      {disclaimer ? <p className="disclaimer">{disclaimer}</p> : null}
    </section>
  )
}
