import type { ShapContribution } from '../types'
import { formatFeatureName } from '../formatFeatureName'

interface ShapChartProps {
  contributions: ShapContribution[]
  disclaimer?: string
}

export function ShapChart({ contributions, disclaimer }: ShapChartProps) {
  if (!contributions.length) {
    return (
      <section className="panel" aria-labelledby="shap-heading">
        <h3 id="shap-heading">SHAP explanation</h3>
        <p className="muted">
          Request an explanation after a single-patient prediction. Values are
          model attributions on transformed features — not clinical findings.
        </p>
      </section>
    )
  }

  const maxAbs = Math.max(
    ...contributions.map((c) => Math.abs(c.shap_value)),
    1e-9,
  )
  const width = 640
  const rowHeight = 28
  const height = contributions.length * rowHeight + 24
  const mid = width / 2

  return (
    <section className="panel" aria-labelledby="shap-heading">
      <h3 id="shap-heading">SHAP explanation</h3>
      <p className="muted">
        Top factors influencing this prediction. Positive values increase
        predicted churn risk, while negative values decrease it.
      </p>
      <div
        className="shap-scroll"
        tabIndex={0}
        role="region"
        aria-label="SHAP contribution chart"
      >
        <svg
          viewBox={`0 0 ${width} ${height}`}
          width="100%"
          height={Math.min(height, 420)}
          role="img"
          aria-label="Horizontal bar chart of SHAP feature contributions"
        >
          <line
            x1={mid}
            y1={0}
            x2={mid}
            y2={height}
            stroke="currentColor"
            strokeOpacity={0.25}
          />
          {contributions.map((item, index) => {
            const y = index * rowHeight + 4
            const barWidth = (Math.abs(item.shap_value) / maxAbs) * (mid - 16)
            const x = item.shap_value >= 0 ? mid : mid - barWidth
            const fill = item.shap_value >= 0 ? 'var(--danger)' : 'var(--accent)'
            const label = formatFeatureName(item.feature)
            return (
              <g key={`${item.feature}-${index}`}>
                <text x={8} y={y + 16} className="shap-label" fontSize="11">
                  {label.length > 28 ? `${label.slice(0, 28)}…` : label}
                </text>
                <rect
                  x={x}
                  y={y + 6}
                  width={Math.max(barWidth, 1)}
                  height={14}
                  fill={fill}
                  rx={2}
                >
                  <title>
                    {`${label}: SHAP ${item.shap_value.toFixed(4)} (value ${item.feature_value.toFixed(3)})`}
                  </title>
                </rect>
              </g>
            )
          })}
        </svg>
      </div>
      <table className="data-table compact">
        <caption className="sr-only">SHAP contribution values</caption>
        <thead>
          <tr>
            <th scope="col">Feature</th>
            <th scope="col">Value</th>
            <th scope="col">SHAP</th>
          </tr>
        </thead>
        <tbody>
          {contributions.map((item) => (
            <tr key={item.feature}>
              <td>{formatFeatureName(item.feature)}</td>
              <td>{item.feature_value.toFixed(3)}</td>
              <td>{item.shap_value.toFixed(4)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {disclaimer ? <p className="disclaimer">{disclaimer}</p> : null}
    </section>
  )
}
