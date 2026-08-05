import type { RecentPrediction } from '../types'

interface RecentPredictionsProps {
  rows: RecentPrediction[]
  onClear: () => void
}

export function RecentPredictions({ rows, onClear }: RecentPredictionsProps) {
  return (
    <section className="section" aria-labelledby="recent-heading">
      <div className="section-head row-between">
        <div>
          <h2 id="recent-heading">Recent predictions</h2>
          <p>
            Stored in this browser only. No patient identifiers are saved —
            rows are anonymous session scores.
          </p>
        </div>
        <button type="button" className="btn ghost" onClick={onClear} disabled={!rows.length}>
          Clear session
        </button>
      </div>
      <div className="table-wrap">
        <table className="data-table">
          <caption className="sr-only">Recent anonymous prediction scores</caption>
          <thead>
            <tr>
              <th scope="col">When</th>
              <th scope="col">Source</th>
              <th scope="col">Row</th>
              <th scope="col">P(churn)</th>
              <th scope="col">Label</th>
              <th scope="col">Model</th>
            </tr>
          </thead>
          <tbody>
            {rows.length === 0 ? (
              <tr>
                <td colSpan={6} className="muted">
                  No predictions yet in this browser session.
                </td>
              </tr>
            ) : (
              rows.map((row) => (
                <tr key={row.id}>
                  <td>{new Date(row.timestamp).toLocaleString()}</td>
                  <td>{row.source}</td>
                  <td>{row.row_index}</td>
                  <td>{(row.churn_probability * 100).toFixed(1)}%</td>
                  <td>{row.churn_prediction === 1 ? 'Churn' : 'Retain'}</td>
                  <td>{row.model_name}</td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </section>
  )
}
