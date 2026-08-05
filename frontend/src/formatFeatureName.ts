/**
 * Format sklearn ColumnTransformer feature names for display.
 * Strips prefixes like `num__` / `cat__` and turns snake_case into Title Case.
 * Prefer this helper over hard-coding labels in components.
 */

const FEATURE_LABEL_OVERRIDES: Record<string, string> = {
  Avg_Satisfaction_Score: 'Average Satisfaction Score',
  Distance_To_Facility_Miles: 'Distance to Facility',
  Days_Since_Last_Visit: 'Days Since Last Visit',
  Days_Since_Last_Interaction: 'Days Since Last Interaction',
  Tenure_Months: 'Tenure',
  Staff_Satisfaction: 'Staff Satisfaction',
  Missed_Rate: 'Missed Appointment Rate',
  Missed_Appointments: 'Missed Appointments',
  Provider_Rating: 'Provider Rating',
  Referrals_Made: 'Referrals Made',
  Visits_Last_Year: 'Visits Last Year',
  Avg_Out_Of_Pocket_Cost: 'Average Out-of-Pocket Cost',
  Overall_Satisfaction: 'Overall Satisfaction',
  Wait_Time_Satisfaction: 'Wait-Time Satisfaction',
  Portal_Usage: 'Portal Usage',
  Portal_Usage_Per_Visit: 'Portal Usage Per Visit',
  Billing_Issues: 'Billing Issues',
  Age: 'Age',
  Gender: 'Gender',
  State: 'State',
  Specialty: 'Specialty',
  Insurance_Type: 'Insurance Type',
}

function stripTransformerPrefix(raw: string): string {
  return raw.replace(/^(num|cat|passthrough)__/i, '')
}

function titleCaseSnake(name: string): string {
  return name
    .split('_')
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1).toLowerCase())
    .join(' ')
}

/** Convert an internal transformed feature name into a human-readable label. */
export function formatFeatureName(raw: string): string {
  const stripped = stripTransformerPrefix(raw.trim())
  // One-hot style: Specialty_Cardiology → Specialty: Cardiology
  const knownRoot = Object.keys(FEATURE_LABEL_OVERRIDES).find(
    (key) => stripped === key || stripped.startsWith(`${key}_`),
  )
  if (knownRoot && stripped.startsWith(`${knownRoot}_`) && stripped !== knownRoot) {
    const level = stripped.slice(knownRoot.length + 1).replaceAll('_', ' ')
    return `${FEATURE_LABEL_OVERRIDES[knownRoot]}: ${level}`
  }
  if (FEATURE_LABEL_OVERRIDES[stripped]) {
    return FEATURE_LABEL_OVERRIDES[stripped]
  }
  return titleCaseSnake(stripped)
}
