/** Shared risk-band helpers for ML probabilities (not clinical severity). */

export type RiskBand = 'low' | 'moderate' | 'high'

/** Low &lt; 0.35 · Moderate 0.35–0.64 · High ≥ 0.65 */
export function classifyRisk(probability: number): RiskBand {
  if (probability >= 0.65) return 'high'
  if (probability >= 0.35) return 'moderate'
  return 'low'
}

export function riskBandLabel(band: RiskBand): string {
  if (band === 'high') return 'High'
  if (band === 'moderate') return 'Moderate'
  return 'Low'
}

export function riskBandClass(band: RiskBand): string {
  if (band === 'high') return 'risk-high'
  if (band === 'moderate') return 'risk-mid'
  return 'risk-low'
}
