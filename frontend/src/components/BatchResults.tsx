import type { BatchPredictResponse, PredictionResult } from '../types'
import { classifyRisk, riskBandLabel } from '../risk'
import { downloadBatchCsv } from '../exportUtils'

interface BatchResultsProps {
  batch: BatchPredictResponse | null
}

export function BatchResults({ batch }: BatchResultsProps) {
  if (!batch) {
    return null
  }

  const bands = { low: 0, moderate: 0, high: 0 }
  let sum = 0
  for (const row of batch.results) {
    bands[classifyRisk(row.churn_probability)] += 1
    sum += row.churn_probability
  }
  const avg = batch.n_rows ? sum / batch.n_rows : 0
  const preview = batch.results.slice(0, 10)
  const maxBand = Math.max(bands.low, bands.moderate, bands.high, 1)

  return (
    <section className="section" aria-labelledby="batch-results-heading">
      <div className="section-head row-between">
        <div>
          <h2 id="batch-results-heading">Batch scoring results</h2>
          <p>
            Aggregates from the latest CSV upload. Identifiers discarded by the
            API are never shown.
          </p>
        </div>
        <button
          type="button"
          className="btn secondary"
          onClick={() => downloadBatchCsv(batch.results, batch.model_name)}
        >
          Download scored CSV
        </button>
      </div>

      <div className="summary-grid summary-grid-wide" role="list">
        <Stat label="Total rows" value={String(batch.n_rows)} />
        <Stat label="Low-risk count" value={String(bands.low)} />
        <Stat label="Moderate-risk count" value={String(bands.moderate)} />
        <Stat label="High-risk count" value={String(bands.high)} />
        <Stat label="Average churn probability" value={`${(avg * 100).toFixed(1)}%`} />
      </div>

      <div className="panel" style={{ marginTop: '1rem' }}>
        <h3>Risk distribution</h3>
        <div className="dist-bars" role="img" aria-label="Batch risk band distribution">
          {(['low', 'moderate', 'high'] as const).map((band) => (
            <div key={band} className="dist-row">
              <span>{riskBandLabel(band)}</span>
              <div className="dist-track">
                <div
                  className={`dist-fill risk-${band === 'low' ? 'low' : band === 'moderate' ? 'mid' : 'high'}`}
                  style={{ width: `${(bands[band] / maxBand) * 100}%` }}
                />
              </div>
              <strong>{bands[band]}</strong>
            </div>
          ))}
        </div>
        {batch.discarded_identifier_columns.length > 0 ? (
          <p className="muted">
            Discarded identifier columns:{' '}
            {batch.discarded_identifier_columns.join(', ')}
          </p>
        ) : null}
        <p className="disclaimer">{batch.disclaimer}</p>
      </div>

      <div className="table-wrap" style={{ marginTop: '1rem' }}>
        <table className="data-table">
          <caption className="sr-only">Preview of scored batch rows</caption>
          <thead>
            <tr>
              <th scope="col">Row</th>
              <th scope="col">P(churn)</th>
              <th scope="col">Label</th>
              <th scope="col">Risk band</th>
              <th scope="col">Threshold</th>
            </tr>
          </thead>
          <tbody>
            {preview.map((row: PredictionResult) => (
              <tr key={row.row_index}>
                <td>{row.row_index}</td>
                <td>{(row.churn_probability * 100).toFixed(1)}%</td>
                <td>{row.churn_prediction === 1 ? 'Churn' : 'Retain'}</td>
                <td>{riskBandLabel(classifyRisk(row.churn_probability))}</td>
                <td>{row.threshold.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <article className="summary-card" role="listitem">
      <p className="summary-label">{label}</p>
      <p className="summary-value">{value}</p>
    </article>
  )
}
