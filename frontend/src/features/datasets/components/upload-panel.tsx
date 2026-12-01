import { CircleCheck, FileUp, LoaderCircle, UploadCloud, X } from 'lucide-react'
import { useEffect, useRef, useState, type DragEvent } from 'react'
import { Link } from 'react-router'

import { Button } from '@/components/ui/button'
import { Progress } from '@/components/ui/progress'
import { ApiError } from '@/lib/api/client'
import { cn } from '@/lib/utils'

import { UploadAbortedError, uploadDataset, type DatasetDetail, type DatasetLimits } from '../api'
import { formatBytes, formatInteger } from '@/lib/format'
import { Callout } from '@/components/common/feedback'

type UploadState =
  | { phase: 'idle' }
  | { phase: 'uploading'; file: File; loaded: number; total: number }
  | { phase: 'validating'; file: File }
  | { phase: 'done'; dataset: DatasetDetail }
  | { phase: 'error'; fileName: string | null; message: string; code: string | null }

/** Client-side checks mirror the server's (which remain authoritative). */
function precheck(file: File, limits: DatasetLimits): { message: string; contentType?: string } {
  const name = file.name.toLowerCase()
  if (!limits.allowed_extensions.some((extension) => name.endsWith(extension))) {
    return { message: `Only ${limits.allowed_extensions.join(', ')} files are supported.` }
  }
  if (file.size === 0) return { message: 'The file is empty.' }
  if (file.size > limits.max_upload_bytes) {
    return {
      message: `The file is ${formatBytes(file.size)}; the maximum upload size is ${formatBytes(limits.max_upload_bytes)}.`,
    }
  }
  const declared = file.type.toLowerCase()
  if (declared && declared !== 'application/octet-stream' && !limits.accepted_content_types.includes(declared)) {
    return { message: `The file is reported as "${file.type}", not CSV.` }
  }
  // Browsers report an empty or generic type for some .csv files; the server sniffs content.
  return { message: '', contentType: limits.accepted_content_types.includes(declared) ? declared : 'text/csv' }
}

export function UploadPanel({
  limits,
  onUploaded,
}: {
  limits: DatasetLimits | null
  onUploaded: (dataset: DatasetDetail) => void
}) {
  const [state, setState] = useState<UploadState>({ phase: 'idle' })
  const [dragging, setDragging] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)
  const abortRef = useRef<(() => void) | null>(null)
  const onUploadedRef = useRef(onUploaded)
  useEffect(() => {
    onUploadedRef.current = onUploaded
  })
  useEffect(() => () => abortRef.current?.(), [])

  const busy = state.phase === 'uploading' || state.phase === 'validating'

  const start = (file: File) => {
    if (!limits || busy) return
    const check = precheck(file, limits)
    if (!check.contentType) {
      setState({ phase: 'error', fileName: file.name, message: check.message, code: null })
      return
    }
    setState({ phase: 'uploading', file, loaded: 0, total: file.size })
    const handle = uploadDataset(file, check.contentType, {
      onProgress: ({ loaded, total }) =>
        setState((current) => (current.phase === 'uploading' ? { ...current, loaded, total } : current)),
      onUploaded: () => setState({ phase: 'validating', file }),
    })
    abortRef.current = handle.abort
    handle.promise
      .then((dataset) => {
        setState({ phase: 'done', dataset })
        onUploadedRef.current(dataset)
      })
      .catch((cause: unknown) => {
        if (cause instanceof UploadAbortedError) {
          setState({ phase: 'idle' })
          return
        }
        const error = cause instanceof ApiError ? cause : null
        setState({
          phase: 'error',
          fileName: file.name,
          message: error?.message ?? 'The upload failed unexpectedly.',
          code: error?.code ?? null,
        })
      })
      .finally(() => {
        abortRef.current = null
        if (inputRef.current) inputRef.current.value = ''
      })
  }

  const handleFiles = (files: FileList | null) => {
    if (!files || files.length === 0) return
    start(files[0])
  }

  const onDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    setDragging(false)
    if (busy) return
    if (event.dataTransfer.files.length > 1) {
      setState({ phase: 'error', fileName: null, message: 'Drop one CSV file at a time.', code: null })
      return
    }
    handleFiles(event.dataTransfer.files)
  }

  const percent = state.phase === 'uploading' && state.total ? Math.round((state.loaded / state.total) * 100) : 0

  return (
    <section aria-labelledby="upload-title" className="rounded-xl border bg-card p-5 text-card-foreground">
      <div className="mb-4 space-y-0.5">
        <h2 id="upload-title" className="font-semibold">
          Upload a dataset
        </h2>
        <p className="text-sm text-muted-foreground">
          UTF-8 encoded CSV with a header row
          {limits && (
            <>
              {' '}
              · up to {formatBytes(limits.max_upload_bytes)} · at most {formatInteger(limits.max_columns)} columns
            </>
          )}
          . The original file is stored unchanged.
        </p>
      </div>

      <div
        role="button"
        tabIndex={busy ? -1 : 0}
        aria-disabled={busy || !limits}
        aria-label="Upload a CSV file: drag and drop it here, or press to browse"
        onClick={() => !busy && inputRef.current?.click()}
        onKeyDown={(event) => {
          if (!busy && (event.key === 'Enter' || event.key === ' ')) {
            event.preventDefault()
            inputRef.current?.click()
          }
        }}
        onDragOver={(event) => {
          event.preventDefault()
          if (!busy) setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={cn(
          'flex cursor-pointer flex-col items-center justify-center gap-2 rounded-lg border-2 border-dashed px-6 py-10 text-center transition-colors outline-none focus-visible:ring-3 focus-visible:ring-ring/50',
          dragging ? 'border-primary bg-muted/60' : 'border-border hover:bg-muted/30',
          (busy || !limits) && 'cursor-not-allowed opacity-60',
        )}
      >
        <div className="flex size-10 items-center justify-center rounded-full bg-muted">
          <UploadCloud className="size-5 text-muted-foreground" aria-hidden />
        </div>
        <p className="text-sm font-medium">
          {dragging ? 'Drop the file to upload' : 'Drag and drop a CSV file here, or click to browse'}
        </p>
        <p className="text-xs text-muted-foreground">One file at a time · .csv</p>
        <input
          ref={inputRef}
          type="file"
          accept=".csv,text/csv"
          className="sr-only"
          tabIndex={-1}
          aria-label="Choose a CSV file"
          onChange={(event) => handleFiles(event.target.files)}
        />
      </div>

      <div aria-live="polite" className="mt-4 empty:hidden">
        {state.phase === 'uploading' && (
          <div className="space-y-2 rounded-lg border p-3">
            <div className="flex items-center justify-between gap-3 text-sm">
              <span className="flex min-w-0 items-center gap-2">
                <FileUp className="size-4 shrink-0 text-muted-foreground" aria-hidden />
                <span className="truncate font-medium">{state.file.name}</span>
              </span>
              <span className="flex shrink-0 items-center gap-2 tabular-nums text-muted-foreground">
                {formatBytes(state.loaded)} / {formatBytes(state.total)} · {percent}%
                <Button size="icon-xs" variant="ghost" aria-label="Cancel upload" onClick={() => abortRef.current?.()}>
                  <X aria-hidden />
                </Button>
              </span>
            </div>
            <Progress value={percent} aria-label="Upload progress" />
          </div>
        )}
        {state.phase === 'validating' && (
          <div className="flex items-center gap-2 rounded-lg border p-3 text-sm">
            <LoaderCircle className="size-4 animate-spin text-muted-foreground" aria-hidden />
            <span>
              Uploaded <span className="font-medium">{state.file.name}</span>. Validating encoding and CSV structure…
            </span>
          </div>
        )}
        {state.phase === 'done' && (
          <Callout
            tone="success"
            icon={CircleCheck}
            title={`${state.dataset.original_filename} uploaded`}
            action={
              <Button size="sm" variant="outline" asChild>
                <Link to={`/datasets/${state.dataset.id}`}>View dataset</Link>
              </Button>
            }
          >
            {formatInteger(state.dataset.row_count)} rows × {formatInteger(state.dataset.column_count)} columns
            validated. Profiling runs in the background.
            {state.dataset.warnings.map((warning) => (
              <span key={warning} className="mt-1 block">
                Note: {warning}
              </span>
            ))}
          </Callout>
        )}
        {state.phase === 'error' && (
          <Callout
            tone="error"
            title={state.fileName ? `${state.fileName} was not uploaded` : 'Upload not started'}
            action={
              <Button size="sm" variant="ghost" onClick={() => setState({ phase: 'idle' })}>
                Dismiss
              </Button>
            }
          >
            {state.message}
          </Callout>
        )}
      </div>
    </section>
  )
}
