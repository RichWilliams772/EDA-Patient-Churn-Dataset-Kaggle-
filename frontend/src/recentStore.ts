import type { RecentPrediction } from './types'

const STORAGE_KEY = 'patient-churn-recent-predictions'
const MAX_ROWS = 25

export function loadRecentPredictions(): RecentPrediction[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw) as RecentPrediction[]
    return Array.isArray(parsed) ? parsed : []
  } catch {
    return []
  }
}

export function saveRecentPredictions(rows: RecentPrediction[]): void {
  const trimmed = rows.slice(0, MAX_ROWS)
  localStorage.setItem(STORAGE_KEY, JSON.stringify(trimmed))
}

export function appendRecentPredictions(
  existing: RecentPrediction[],
  additions: RecentPrediction[],
): RecentPrediction[] {
  const next = [...additions, ...existing].slice(0, MAX_ROWS)
  saveRecentPredictions(next)
  return next
}
