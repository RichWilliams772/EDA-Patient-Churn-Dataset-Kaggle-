import type { ModelMetricsResponse } from '../types'

interface ModelMetricsProps {
  metrics: ModelMetricsResponse | null
  error: string | null
}

function pct(value: number | undefined): string {
  if (value === undefined || Number.isNaN(value)) return '—'
  return value.toFixed(3)
}

const METRIC_KEYS = ['roc_auc', 'precision', 'recall', 'f1'] as const
type MetricKey = (typeof METRIC_KEYS)[number]

const METRIC_LABELS: Record<MetricKey, string> = {
  roc_auc: 'ROC-AUC',
  precision: 'Precision',
  recall: 'Recall',
  f1: 'F1',
}

const COLORS = ['#0f6a5a', '#3d7ea6', '#9a6700', '#b42318']

export function ModelMetrics({ metrics, error }: ModelMetricsProps) {
  const models = metrics
    ? Object.entries(metrics.all_models ?? { [metrics.best_model]: metrics.test_metrics })
    : []
  const cm = metrics?.test_metrics.confusion_matrix

  return (
    <section className="section" aria-labelledby="metrics-heading">
      <div className="section-head">
        <h2 id="metrics-heading">Model comparison metrics</h2>
        <p>
          Holdout metrics from training metadata (`/model/metrics`). Values are
          not invented — they come from the saved model sidecar.
        </p>
      </div>
      {error ? (
        <p className="error" role="alert">
          {error}
        </p>
      ) : null}
      {!metrics ? (
        <p className="muted">Loading metrics…</p>
      ) : (
        <>
          <div className="charts-row">
            <div className="panel chart-panel">
              <h3>Holdout metric comparison</h3>
              <ComparisonBars models={models} selected={metrics.best_model} />
            </div>
            <div className="panel chart-panel">
              <h3>Selected model confusion matrix</h3>
              {cm ? (
                <ConfusionMatrix
                  tn={cm.tn}
                  fp={cm.fp}
                  fn={cm.fn}
                  tp={cm.tp}
                  modelName={metrics.best_model}
                />
              ) : (
                <p className="muted">Confusion matrix not present in metadata.</p>
              )}
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <caption className="sr-only">
                Comparison of trained churn models on the holdout set
              </caption>
              <thead>
                <tr>
                  <th scope="col">Model</th>
                  <th scope="col">ROC-AUC</th>
                  <th scope="col">Precision</th>
                  <th scope="col">Recall</th>
                  <th scope="col">F1</th>
                  <th scope="col">Selected</th>
                </tr>
              </thead>
              <tbody>
                {models.map(([name, values]) => (
                  <tr
                    key={name}
                    className={name === metrics.best_model ? 'is-selected' : undefined}
                  >
                    <th scope="row">{name}</th>
                    <td>{pct(values.roc_auc)}</td>
                    <td>{pct(values.precision)}</td>
                    <td>{pct(values.recall)}</td>
                    <td>{pct(values.f1)}</td>
                    <td>{name === metrics.best_model ? 'Yes' : ''}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  )
}

function ComparisonBars({
  models,
  selected,
}: {
  models: [string, { roc_auc?: number; precision?: number; recall?: number; f1?: number }][]
  selected: string
}) {
  const width = 640
  const groupGap = 18
  const barH = 10
  const labelW = 140
  const chartW = width - labelW - 20
  const height = models.length * (METRIC_KEYS.length * barH + groupGap) + 40

  return (
    <div className="shap-scroll" tabIndex={0} role="region" aria-label="Model comparison bar chart">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        width="100%"
        height={Math.min(height, 420)}
        role="img"
        aria-label="Bar chart of ROC-AUC, precision, recall, and F1 by model"
      >
        {models.map(([name, values], mi) => {
          const groupY = mi * (METRIC_KEYS.length * barH + groupGap) + 8
          return (
            <g key={name}>
              <text x={0} y={groupY + 18} fontSize="12" fill="currentColor">
                {name === selected ? `★ ${name}` : name}
              </text>
              {METRIC_KEYS.map((key, ki) => {
                const value = values[key] ?? 0
                const y = groupY + ki * barH
                const w = Math.max(1, value * chartW)
                return (
                  <g key={key}>
                    <rect
                      x={labelW}
                      y={y}
                      width={w}
                      height={barH - 2}
                      fill={COLORS[ki]}
                      rx={2}
                    >
                      <title>{`${name} ${METRIC_LABELS[key]}: ${value.toFixed(3)}`}</title>
                    </rect>
                  </g>
                )
              })}
            </g>
          )
        })}
        <g transform={`translate(${labelW}, ${height - 24})`}>
          {METRIC_KEYS.map((key, i) => (
            <g key={key} transform={`translate(${i * 120}, 0)`}>
              <rect width="10" height="10" fill={COLORS[i]} rx={2} />
              <text x="14" y="10" fontSize="11" fill="currentColor">
                {METRIC_LABELS[key]}
              </text>
            </g>
          ))}
        </g>
      </svg>
    </div>
  )
}

function ConfusionMatrix({
  tn,
  fp,
  fn,
  tp,
  modelName,
}: {
  tn: number
  fp: number
  fn: number
  tp: number
  modelName: string
}) {
  const total = tn + fp + fn + tp
  const cells = [
    { label: 'TN', value: tn, className: 'cm-tn' },
    { label: 'FP', value: fp, className: 'cm-fp' },
    { label: 'FN', value: fn, className: 'cm-fn' },
    { label: 'TP', value: tp, className: 'cm-tp' },
  ]

  return (
    <div>
      <p className="muted">Selected model: {modelName} · n={total}</p>
      <div className="cm-grid" role="table" aria-label="Confusion matrix">
        <div className="cm-corner" />
        <div className="cm-head" role="columnheader">
          Pred 0
        </div>
        <div className="cm-head" role="columnheader">
          Pred 1
        </div>
        <div className="cm-head" role="rowheader">
          Actual 0
        </div>
        <div className={`cm-cell ${cells[0].className}`} role="cell">
          <span>TN</span>
          <strong>{tn}</strong>
        </div>
        <div className={`cm-cell ${cells[1].className}`} role="cell">
          <span>FP</span>
          <strong>{fp}</strong>
        </div>
        <div className="cm-head" role="rowheader">
          Actual 1
        </div>
        <div className={`cm-cell ${cells[2].className}`} role="cell">
          <span>FN</span>
          <strong>{fn}</strong>
        </div>
        <div className={`cm-cell ${cells[3].className}`} role="cell">
          <span>TP</span>
          <strong>{tp}</strong>
        </div>
      </div>
    </div>
  )
}
