/** API types aligned with FastAPI Pydantic schemas (no PatientID). */

export interface PatientFeatures {
  Age: number
  Gender: string
  State: string
  Tenure_Months: number
  Specialty: string
  Insurance_Type: string
  Visits_Last_Year: number
  Missed_Appointments: number
  Days_Since_Last_Visit: number
  Last_Interaction_Date: string
  Overall_Satisfaction: number
  Wait_Time_Satisfaction: number
  Staff_Satisfaction: number
  Provider_Rating: number
  Avg_Out_Of_Pocket_Cost: number
  Billing_Issues: number
  Portal_Usage: number
  Referrals_Made: number
  Distance_To_Facility_Miles: number
}

export interface PredictionResult {
  row_index: number
  churn_probability: number
  churn_prediction: 0 | 1
  threshold: number
}

export interface PredictResponse {
  model_name: string
  result: PredictionResult
  disclaimer: string
}

export interface BatchPredictResponse {
  model_name: string
  n_rows: number
  threshold: number
  results: PredictionResult[]
  discarded_identifier_columns: string[]
  disclaimer: string
}

export interface ShapContribution {
  feature: string
  feature_value: number
  shap_value: number
}

export interface ExplainResponse {
  model_name: string
  explainer_type: string
  churn_probability: number
  churn_prediction: 0 | 1
  threshold: number
  base_value: number
  contributions: ShapContribution[]
  disclaimer: string
}

export interface ModelMetricsResponse {
  best_model: string
  selection_metric: string
  test_metrics: {
    roc_auc?: number
    precision?: number
    recall?: number
    f1?: number
    confusion_matrix?: {
      tn: number
      fp: number
      fn: number
      tp: number
    }
    threshold?: number
    n_samples?: number
  }
  n_train?: number | null
  n_test?: number | null
  all_models?: Record<
    string,
    {
      roc_auc?: number
      precision?: number
      recall?: number
      f1?: number
    }
  > | null
  source: string
}

export interface HealthResponse {
  status: 'ok' | 'degraded'
  model_loaded: boolean
  model_name: string | null
  metrics_loaded: boolean
  explain_ready: boolean
  summary_ready: boolean
  version: string
}

export interface SummaryResponse {
  label: string
  summary: string
  source: 'gemini' | 'fallback'
  ml_probability: number
  ml_prediction: 0 | 1
  approved_interventions: string[]
  gemini_available: boolean
  disclaimer: string
}

export interface RecentPrediction {
  id: string
  timestamp: string
  source: 'single' | 'batch'
  row_index: number
  churn_probability: number
  churn_prediction: 0 | 1
  threshold: number
  model_name: string
}

export const DEFAULT_FEATURES: PatientFeatures = {
  Age: 41,
  Gender: 'Female',
  State: 'PA',
  Tenure_Months: 62,
  Specialty: 'Pediatrics',
  Insurance_Type: 'Medicaid',
  Visits_Last_Year: 1,
  Missed_Appointments: 0,
  Days_Since_Last_Visit: 564,
  Last_Interaction_Date: '2023-01-15',
  Overall_Satisfaction: 3.5,
  Wait_Time_Satisfaction: 4.9,
  Staff_Satisfaction: 3.8,
  Provider_Rating: 4.2,
  Avg_Out_Of_Pocket_Cost: 306,
  Billing_Issues: 0,
  Portal_Usage: 0,
  Referrals_Made: 3,
  Distance_To_Facility_Miles: 21.4,
}
