import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  explainOne,
  getHealth,
  getModelMetrics,
  predictBatch,
  predictOne,
  requestOperationalSummary,
} from './api'
import { BatchResults } from './components/BatchResults'
import { BatchUpload } from './components/BatchUpload'
import { ModelMetrics } from './components/ModelMetrics'
import { OperationalSummaryPanel } from './components/OperationalSummary'
import { PredictForm } from './components/PredictForm'
import { RecentPredictions } from './components/RecentPredictions'
import { RiskDisplay } from './components/RiskDisplay'
import { ShapChart } from './components/ShapChart'
import { SummaryCards } from './components/SummaryCards'
import { printExecutiveReport } from './exportUtils'
import {
  appendRecentPredictions,
  loadRecentPredictions,
  saveRecentPredictions,
} from './recentStore'
import type {
  BatchPredictResponse,
  ExplainResponse,
  HealthResponse,
  ModelMetricsResponse,
  PatientFeatures,
  RecentPrediction,
  ShapContribution,
  SummaryResponse,
} from './types'

function newId(): string {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`
}

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [metrics, setMetrics] = useState<ModelMetricsResponse | null>(null)
  const [metricsError, setMetricsError] = useState<string | null>(null)
  const [threshold, setThreshold] = useState(0.5)
  const [busy, setBusy] = useState(false)
  const [probability, setProbability] = useState<number | null>(null)
  const [prediction, setPrediction] = useState<0 | 1 | null>(null)
  const [modelName, setModelName] = useState<string | undefined>()
  const [disclaimer, setDisclaimer] = useState<string | undefined>()
  const [contributions, setContributions] = useState<ShapContribution[]>([])
  const [explainDisclaimer, setExplainDisclaimer] = useState<string | undefined>()
  const [predictedAt, setPredictedAt] = useState<string | null>(null)
  const [recent, setRecent] = useState<RecentPrediction[]>(() => loadRecentPredictions())
  const [batchSummary, setBatchSummary] = useState<string | null>(null)
  const [batchResult, setBatchResult] = useState<BatchPredictResponse | null>(null)
  const [bannerError, setBannerError] = useState<string | null>(null)
  const [wantAiSummary, setWantAiSummary] = useState(false)
  const [opsSummary, setOpsSummary] = useState<SummaryResponse | null>(null)

  const refreshStatus = useCallback(async () => {
    try {
      const nextHealth = await getHealth()
      setHealth(nextHealth)
      setBannerError(null)
    } catch (err) {
      setHealth(null)
      setBannerError(
        err instanceof Error
          ? `API unreachable: ${err.message}. Start uvicorn on port 8000.`
          : 'API unreachable',
      )
    }

    try {
      const nextMetrics = await getModelMetrics()
      setMetrics(nextMetrics)
      setMetricsError(null)
    } catch (err) {
      setMetrics(null)
      setMetricsError(err instanceof Error ? err.message : 'Failed to load metrics')
    }
  }, [])

  useEffect(() => {
    void refreshStatus()
  }, [refreshStatus])

  const lastProbability = useMemo(
    () => (recent.length ? recent[0].churn_probability : null),
    [recent],
  )

  async function maybeFetchSummary(args: {
    churn_probability: number
    churn_prediction: 0 | 1
    threshold: number
    model_name: string
    top_feature_names?: string[]
  }) {
    if (!wantAiSummary) {
      setOpsSummary(null)
      return
    }
    try {
      const summary = await requestOperationalSummary(args)
      setOpsSummary(summary)
    } catch (err) {
      setOpsSummary({
        label: 'AI-assisted operational summary',
        summary:
          err instanceof Error
            ? `Fallback: could not reach summary service (${err.message}). Use the ML probability above as the source of truth.`
            : 'Fallback: summary unavailable. Use the ML probability as the source of truth.',
        source: 'fallback',
        ml_probability: args.churn_probability,
        ml_prediction: args.churn_prediction,
        approved_interventions: [],
        gemini_available: false,
        disclaimer:
          'AI-assisted text unavailable. The deterministic ML churn probability remains authoritative.',
      })
    }
  }

  async function handlePredict(features: PatientFeatures, withExplain: boolean) {
    setBusy(true)
    setBatchSummary(null)
    try {
      const result = await predictOne(features, threshold)
      let nextProbability = result.result.churn_probability
      let nextPrediction = result.result.churn_prediction
      let topNames: string[] = []
      let nextContributions: ShapContribution[] = []

      setProbability(nextProbability)
      setPrediction(nextPrediction)
      setModelName(result.model_name)
      setDisclaimer(result.disclaimer)
      setPredictedAt(new Date().toISOString())

      const entry: RecentPrediction = {
        id: newId(),
        timestamp: new Date().toISOString(),
        source: 'single',
        row_index: result.result.row_index,
        churn_probability: result.result.churn_probability,
        churn_prediction: result.result.churn_prediction,
        threshold: result.result.threshold,
        model_name: result.model_name,
      }
      setRecent((prev) => appendRecentPredictions(prev, [entry]))

      if (withExplain) {
        let explanation: ExplainResponse
        try {
          explanation = await explainOne(features, 12, threshold)
        } catch (err) {
          setContributions([])
          setExplainDisclaimer(
            err instanceof Error ? err.message : 'Explanation unavailable',
          )
          await maybeFetchSummary({
            churn_probability: nextProbability,
            churn_prediction: nextPrediction,
            threshold,
            model_name: result.model_name,
          })
          return
        }
        nextContributions = explanation.contributions
        setContributions(nextContributions)
        setExplainDisclaimer(explanation.disclaimer)
        nextProbability = explanation.churn_probability
        nextPrediction = explanation.churn_prediction
        setProbability(nextProbability)
        setPrediction(nextPrediction)
        topNames = explanation.contributions.map((c) => c.feature)
      } else {
        setContributions([])
        setExplainDisclaimer(undefined)
      }

      await maybeFetchSummary({
        churn_probability: nextProbability,
        churn_prediction: nextPrediction,
        threshold,
        model_name: result.model_name,
        top_feature_names: topNames,
      })
    } finally {
      setBusy(false)
      void refreshStatus()
    }
  }

  async function handleBatch(file: File) {
    setBusy(true)
    try {
      const result = await predictBatch(file, threshold)
      setBatchResult(result)
      const additions: RecentPrediction[] = result.results.map((row) => ({
        id: newId(),
        timestamp: new Date().toISOString(),
        source: 'batch' as const,
        row_index: row.row_index,
        churn_probability: row.churn_probability,
        churn_prediction: row.churn_prediction,
        threshold: row.threshold,
        model_name: result.model_name,
      }))
      setRecent((prev) => appendRecentPredictions(prev, additions))

      const churnRate =
        result.results.filter((r) => r.churn_prediction === 1).length /
        Math.max(result.n_rows, 1)
      const discarded = result.discarded_identifier_columns.length
        ? ` Discarded columns: ${result.discarded_identifier_columns.join(', ')}.`
        : ''
      setBatchSummary(
        `Scored ${result.n_rows} rows with ${result.model_name}. Predicted churn rate ${(churnRate * 100).toFixed(1)}%.${discarded}`,
      )

      if (result.results[0]) {
        setProbability(result.results[0].churn_probability)
        setPrediction(result.results[0].churn_prediction)
        setModelName(result.model_name)
        setDisclaimer(result.disclaimer)
        setPredictedAt(new Date().toISOString())
        await maybeFetchSummary({
          churn_probability: result.results[0].churn_probability,
          churn_prediction: result.results[0].churn_prediction,
          threshold,
          model_name: result.model_name,
        })
      } else {
        setOpsSummary(null)
      }
      setContributions([])
    } finally {
      setBusy(false)
      void refreshStatus()
    }
  }

  function clearRecent() {
    saveRecentPredictions([])
    setRecent([])
  }

  function handleExportReport() {
    printExecutiveReport({
      modelName: metrics?.best_model ?? modelName ?? '—',
      metrics: {
        roc_auc: metrics?.test_metrics.roc_auc,
        precision: metrics?.test_metrics.precision,
        recall: metrics?.test_metrics.recall,
        f1: metrics?.test_metrics.f1,
        n_test: metrics?.n_test,
      },
      recentCount: recent.length,
      lastProbability: probability ?? lastProbability,
      lastPrediction: prediction,
      opsSummary,
    })
  }

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main">
        Skip to main content
      </a>
      <header className="app-header">
        <div>
          <p className="eyebrow">Patient churn analysis</p>
          <h1>AI Patient Retention Analytics Platform</h1>
          <p className="lede">
            Predict patient churn with machine learning, explain model behavior
            with SHAP, and generate privacy-conscious operational summaries.
          </p>
        </div>
        <div className="btn-row">
          <button type="button" className="btn ghost" onClick={() => void refreshStatus()}>
            Refresh status
          </button>
          <button type="button" className="btn secondary" onClick={handleExportReport}>
            Download Report
          </button>
        </div>
      </header>

      {bannerError ? (
        <p className="banner error" role="alert">
          {bannerError}
        </p>
      ) : (
        <p className="banner info" role="status">
          API {health?.status ?? 'unknown'} · model{' '}
          {health?.model_loaded ? 'loaded' : 'missing'} · explain{' '}
          {health?.explain_ready ? 'ready' : 'unavailable'} · Gemini{' '}
          {health?.summary_ready ? 'configured' : 'fallback only'}
        </p>
      )}

      <main id="main" className="app-main">
        <SummaryCards
          health={health}
          metrics={metrics}
          recentCount={recent.length}
        />

        <ModelMetrics metrics={metrics} error={metricsError} />

        <section className="workspace" aria-label="Prediction workspace">
          <div className="workspace-primary">
            <PredictForm
              threshold={threshold}
              onThresholdChange={setThreshold}
              busy={busy}
              onSubmit={handlePredict}
            />
            <BatchUpload
              threshold={threshold}
              busy={busy}
              onUpload={handleBatch}
              lastBatchSummary={batchSummary}
            />
          </div>
          <div className="workspace-secondary">
            <RiskDisplay
              probability={probability}
              prediction={prediction}
              threshold={threshold}
              modelName={modelName}
              disclaimer={disclaimer}
              topContributors={contributions}
              predictedAt={predictedAt}
            />
            <OperationalSummaryPanel
              summary={opsSummary}
              enabled={wantAiSummary}
              onEnabledChange={setWantAiSummary}
              busy={busy}
            />
            <ShapChart
              contributions={contributions}
              disclaimer={explainDisclaimer}
            />
          </div>
        </section>

        <BatchResults batch={batchResult} />
        <RecentPredictions rows={recent} onClear={clearRecent} />
      </main>

      <footer className="app-footer">
        <p>
          Model outputs are statistical scores for operational review — not
          diagnoses or care directives. Patient identifiers are not collected in
          this UI. AI-assisted text is explanatory only; the deterministic ML
          probability remains authoritative.
        </p>
        <p className="footer-built">
          Built with FastAPI, React, XGBoost, SHAP, and Python.
        </p>
      </footer>
    </div>
  )
}
