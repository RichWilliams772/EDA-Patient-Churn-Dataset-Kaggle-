import { useId, useState, type FormEvent } from 'react'

interface BatchUploadProps {
  threshold: number
  busy: boolean
  onUpload: (file: File) => Promise<void>
  lastBatchSummary: string | null
}

export function BatchUpload({
  threshold,
  busy,
  onUpload,
  lastBatchSummary,
}: BatchUploadProps) {
  const inputId = useId()
  const [file, setFile] = useState<File | null>(null)
  const [error, setError] = useState<string | null>(null)

  async function handleSubmit(event: FormEvent) {
    event.preventDefault()
    setError(null)
    if (!file) {
      setError('Choose a CSV file to upload.')
      return
    }
    try {
      await onUpload(file)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Batch upload failed')
    }
  }

  return (
    <section className="panel" aria-labelledby={`${inputId}-title`}>
      <h3 id={`${inputId}-title`}>Batch Patient Risk Scoring</h3>
      <p className="muted">
        Upload a feature CSV. Any <code>PatientID</code> / MRN columns are
        discarded by the API and never stored. Max 5,000 rows.
      </p>
      <form onSubmit={(event) => void handleSubmit(event)}>
        <label className="file-label" htmlFor={inputId}>
          CSV file
          <input
            id={inputId}
            type="file"
            accept=".csv,text/csv"
            disabled={busy}
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          />
        </label>
        <p className="muted">Threshold in use: {threshold.toFixed(2)}</p>
        {error ? (
          <p className="error" role="alert">
            {error}
          </p>
        ) : null}
        {lastBatchSummary ? <p className="success">{lastBatchSummary}</p> : null}
        <div className="btn-row">
          <button type="submit" className="btn primary" disabled={busy || !file}>
            {busy ? 'Uploading…' : 'Score batch'}
          </button>
        </div>
      </form>
    </section>
  )
}
