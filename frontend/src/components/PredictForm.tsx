import { useId, useState, type FormEvent } from 'react'
import type { PatientFeatures } from '../types'
import { DEFAULT_FEATURES } from '../types'

interface PredictFormProps {
  threshold: number
  onThresholdChange: (value: number) => void
  busy: boolean
  onSubmit: (features: PatientFeatures, withExplain: boolean) => Promise<void>
}

const SPECIALTIES = [
  'Pediatrics',
  'Internal Medicine',
  'General Practice',
  'Cardiology',
  'Dermatology',
]

const INSURANCE = ['Medicaid', 'Medicare', 'Private', 'Self-Pay']

export function PredictForm({
  threshold,
  onThresholdChange,
  busy,
  onSubmit,
}: PredictFormProps) {
  const formId = useId()
  const [features, setFeatures] = useState<PatientFeatures>(DEFAULT_FEATURES)
  const [error, setError] = useState<string | null>(null)

  function update<K extends keyof PatientFeatures>(key: K, value: PatientFeatures[K]) {
    setFeatures((prev) => ({ ...prev, [key]: value }))
  }

  async function handleSubmit(event: FormEvent, withExplain: boolean) {
    event.preventDefault()
    setError(null)
    try {
      await onSubmit(features, withExplain)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Prediction failed')
    }
  }

  return (
    <section className="panel" aria-labelledby={`${formId}-title`}>
      <h3 id={`${formId}-title`}>Single-patient prediction</h3>
      <p className="muted">
        No patient identifiers are collected. Fields match the API feature schema.
      </p>
      <form
        className="predict-form"
        onSubmit={(event) => void handleSubmit(event, false)}
      >
        <fieldset disabled={busy}>
          <legend className="sr-only">Patient feature inputs</legend>
          <div className="form-grid">
            <label>
              Age
              <input
                type="number"
                min={0}
                max={120}
                value={features.Age}
                onChange={(e) => update('Age', Number(e.target.value))}
                required
              />
            </label>
            <label>
              Gender
              <select
                value={features.Gender}
                onChange={(e) => update('Gender', e.target.value)}
              >
                <option>Female</option>
                <option>Male</option>
              </select>
            </label>
            <label>
              State
              <input
                type="text"
                value={features.State}
                onChange={(e) => update('State', e.target.value)}
                required
              />
            </label>
            <label>
              Tenure (months)
              <input
                type="number"
                min={0}
                value={features.Tenure_Months}
                onChange={(e) => update('Tenure_Months', Number(e.target.value))}
                required
              />
            </label>
            <label>
              Specialty
              <select
                value={features.Specialty}
                onChange={(e) => update('Specialty', e.target.value)}
              >
                {SPECIALTIES.map((item) => (
                  <option key={item}>{item}</option>
                ))}
              </select>
            </label>
            <label>
              Insurance
              <select
                value={features.Insurance_Type}
                onChange={(e) => update('Insurance_Type', e.target.value)}
              >
                {INSURANCE.map((item) => (
                  <option key={item}>{item}</option>
                ))}
              </select>
            </label>
            <label>
              Visits last year
              <input
                type="number"
                min={0}
                value={features.Visits_Last_Year}
                onChange={(e) => update('Visits_Last_Year', Number(e.target.value))}
                required
              />
            </label>
            <label>
              Missed appointments
              <input
                type="number"
                min={0}
                value={features.Missed_Appointments}
                onChange={(e) =>
                  update('Missed_Appointments', Number(e.target.value))
                }
                required
              />
            </label>
            <label>
              Days since last visit
              <input
                type="number"
                min={0}
                value={features.Days_Since_Last_Visit}
                onChange={(e) =>
                  update('Days_Since_Last_Visit', Number(e.target.value))
                }
                required
              />
            </label>
            <label>
              Last interaction date
              <input
                type="date"
                value={features.Last_Interaction_Date}
                onChange={(e) => update('Last_Interaction_Date', e.target.value)}
                required
              />
            </label>
            <label>
              Overall satisfaction
              <input
                type="number"
                min={0}
                max={5}
                step={0.1}
                value={features.Overall_Satisfaction}
                onChange={(e) =>
                  update('Overall_Satisfaction', Number(e.target.value))
                }
                required
              />
            </label>
            <label>
              Wait-time satisfaction
              <input
                type="number"
                min={0}
                max={5}
                step={0.1}
                value={features.Wait_Time_Satisfaction}
                onChange={(e) =>
                  update('Wait_Time_Satisfaction', Number(e.target.value))
                }
                required
              />
            </label>
            <label>
              Staff satisfaction
              <input
                type="number"
                min={0}
                max={5}
                step={0.1}
                value={features.Staff_Satisfaction}
                onChange={(e) =>
                  update('Staff_Satisfaction', Number(e.target.value))
                }
                required
              />
            </label>
            <label>
              Provider rating
              <input
                type="number"
                min={0}
                max={5}
                step={0.1}
                value={features.Provider_Rating}
                onChange={(e) => update('Provider_Rating', Number(e.target.value))}
                required
              />
            </label>
            <label>
              Avg out-of-pocket cost
              <input
                type="number"
                min={0}
                value={features.Avg_Out_Of_Pocket_Cost}
                onChange={(e) =>
                  update('Avg_Out_Of_Pocket_Cost', Number(e.target.value))
                }
                required
              />
            </label>
            <label>
              Billing issues (0/1)
              <input
                type="number"
                min={0}
                max={1}
                value={features.Billing_Issues}
                onChange={(e) => update('Billing_Issues', Number(e.target.value))}
                required
              />
            </label>
            <label>
              Portal usage
              <input
                type="number"
                min={0}
                value={features.Portal_Usage}
                onChange={(e) => update('Portal_Usage', Number(e.target.value))}
                required
              />
            </label>
            <label>
              Referrals made
              <input
                type="number"
                min={0}
                value={features.Referrals_Made}
                onChange={(e) => update('Referrals_Made', Number(e.target.value))}
                required
              />
            </label>
            <label>
              Distance to facility (mi)
              <input
                type="number"
                min={0}
                step={0.1}
                value={features.Distance_To_Facility_Miles}
                onChange={(e) =>
                  update('Distance_To_Facility_Miles', Number(e.target.value))
                }
                required
              />
            </label>
            <label>
              Decision threshold
              <input
                type="number"
                min={0}
                max={1}
                step={0.01}
                value={threshold}
                onChange={(e) => onThresholdChange(Number(e.target.value))}
              />
            </label>
          </div>
        </fieldset>
        {error ? (
          <p className="error" role="alert">
            {error}
          </p>
        ) : null}
        <div className="btn-row">
          <button type="submit" className="btn primary btn-predict" disabled={busy}>
            {busy ? 'Scoring…' : 'Predict'}
          </button>
          <button
            type="button"
            className="btn secondary"
            disabled={busy}
            onClick={(event) => void handleSubmit(event, true)}
          >
            Predict + explain
          </button>
        </div>
      </form>
    </section>
  )
}
