import type {
  BatchPredictResponse,
  ExplainResponse,
  HealthResponse,
  ModelMetricsResponse,
  PatientFeatures,
  PredictResponse,
  SummaryResponse,
} from './types'

/** Production: set VITE_API_BASE_URL. Local default: direct backend URL. */
const API_BASE = (
  import.meta.env.VITE_API_BASE_URL ||
  import.meta.env.VITE_API_BASE ||
  'http://127.0.0.1:8000'
).replace(/\/$/, '')

async function parseError(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown }
    if (typeof body.detail === 'string') return body.detail
    if (Array.isArray(body.detail)) {
      return body.detail
        .map((item) => {
          if (typeof item === 'object' && item && 'msg' in item) {
            return String((item as { msg: string }).msg)
          }
          return JSON.stringify(item)
        })
        .join('; ')
    }
    return response.statusText || 'Request failed'
  } catch {
    return response.statusText || 'Request failed'
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, init)
  if (!response.ok) {
    throw new Error(await parseError(response))
  }
  return (await response.json()) as T
}

export function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>('/health')
}

export function getModelMetrics(): Promise<ModelMetricsResponse> {
  return request<ModelMetricsResponse>('/model/metrics')
}

export function predictOne(
  features: PatientFeatures,
  threshold = 0.5,
): Promise<PredictResponse> {
  return request<PredictResponse>('/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ features, threshold }),
  })
}

export function predictBatch(
  file: File,
  threshold = 0.5,
): Promise<BatchPredictResponse> {
  const form = new FormData()
  form.append('file', file)
  const query = new URLSearchParams({ threshold: String(threshold) })
  return request<BatchPredictResponse>(`/predict/batch?${query}`, {
    method: 'POST',
    body: form,
  })
}

export function explainOne(
  features: PatientFeatures,
  topN = 12,
  threshold = 0.5,
): Promise<ExplainResponse> {
  return request<ExplainResponse>('/explain', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ features, top_n: topN, threshold }),
  })
}

export function requestOperationalSummary(input: {
  churn_probability: number
  churn_prediction: 0 | 1
  threshold: number
  model_name: string
  top_feature_names?: string[]
}): Promise<SummaryResponse> {
  return request<SummaryResponse>('/summary', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      churn_probability: input.churn_probability,
      churn_prediction: input.churn_prediction,
      threshold: input.threshold,
      model_name: input.model_name,
      top_feature_names: input.top_feature_names ?? [],
    }),
  })
}
