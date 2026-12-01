import { LoaderCircle, Play, Save, ShieldCheck } from 'lucide-react'
import { useEffect, useState, type ReactNode } from 'react'
import { Link } from 'react-router'

import { Callout, SectionCard } from '@/components/common/feedback'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { Input } from '@/components/ui/input'
import { datasetsApi, getLimits, type DatasetLimits, type DatasetSummary } from '@/features/datasets/api'
import { UploadPanel } from '@/features/datasets/components/upload-panel'
import type { RegisteredModel } from '@/features/models/api'
import { ApiError } from '@/lib/api/client'
import { formatInteger } from '@/lib/format'
import { cn } from '@/lib/utils'

import { monitoringApi, type DriftConfig, type MonitoringRunDetail, type ValidationResult } from '../api'
import { SchemaReportView } from './schema-report'

const selectClass = 'h-9 w-full rounded-lg border bg-background px-2.5 text-sm disabled:opacity-60'

function Field({ label, htmlFor, hint, children }: { label: string; htmlFor?: string; hint?: string; children: ReactNode }) {
  return (
    <div className="space-y-1.5">
      <label htmlFor={htmlFor} className="text-sm font-medium">
        {label}
      </label>
      {children}
      {hint && <p className="text-xs text-muted-foreground">{hint}</p>}
    </div>
  )
}

function NumberField({ id, label, value, hint, step = 'any', onChange }: { id: string; label: string; value: number; hint?: string; step?: string; onChange: (value: number) => void }) {
  return (
    <Field label={label} htmlFor={id} hint={hint}>
      <Input id={id} type="number" step={step} className="h-9" value={Number.isFinite(value) ? value : ''} onChange={(e) => onChange(e.target.valueAsNumber)} />
    </Field>
  )
}

export function MonitoringForm({
  models,
  datasets,
  defaults,
  onDatasetsChanged,
  onStarted,
}: {
  models: RegisteredModel[]
  datasets: DatasetSummary[]
  defaults: DriftConfig
  onDatasetsChanged: () => void
  onStarted: (run: MonitoringRunDetail) => void
}) {
  const [modelId, setModelId] = useState(models[0]?.id ?? '')
  const model = models.find((candidate) => candidate.id === modelId)
  const [version, setVersion] = useState<number>(model?.latest_version ?? 0)
  const selectedVersion = model?.versions.find((v) => v.version === version)
  const trainingDatasetId = selectedVersion?.run.dataset_id ?? null
  const [referenceId, setReferenceId] = useState<string>('')
  const [productionId, setProductionId] = useState('')
  const [productionMode, setProductionMode] = useState<'existing' | 'upload'>('existing')
  const [config, setConfig] = useState<DriftConfig>(defaults)
  const [allowPartial, setAllowPartial] = useState(false)
  const [productionColumns, setProductionColumns] = useState<string[]>([])
  const [validation, setValidation] = useState<ValidationResult | null>(null)
  const [busy, setBusy] = useState<'validate' | 'start' | 'save' | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [saved, setSaved] = useState(false)
  const [limits, setLimits] = useState<DatasetLimits | null>(null)
  const [pendingUpload, setPendingUpload] = useState<string | null>(null)

  useEffect(() => {
    void getLimits().then(setLimits).catch(() => setLimits(null))
  }, [])

  const ready = datasets.filter((d) => d.status === 'ready')
  const effectiveReference = referenceId || trainingDatasetId || ''
  const pendingReady = pendingUpload ? datasets.find((d) => d.id === pendingUpload) : undefined
  useEffect(() => {
    // Select an uploaded production file once profiling has finished.
    if (pendingReady?.status === 'ready') {
      // oxlint-disable-next-line react/set-state-in-effect
      setProductionId(pendingReady.id)
      setPendingUpload(null)
      setProductionMode('existing')
    }
  }, [pendingReady])

  useEffect(() => {
    if (!productionId) return
    const controller = new AbortController()
    datasetsApi
      .schema(productionId, controller.signal)
      .then((schema) => setProductionColumns(schema.columns.map((c) => c.name)))
      .catch(() => setProductionColumns([]))
    return () => controller.abort()
  }, [productionId])

  const invalidate = () => {
    setValidation(null)
    setError(null)
    setSaved(false)
  }
  const update = (patch: Partial<DriftConfig>) => {
    setConfig((current) => ({ ...current, ...patch }))
    invalidate()
  }
  const target = {
    registered_model_id: modelId,
    version,
    reference_dataset_id: effectiveReference || null,
    production_dataset_id: productionId,
  }
  const canValidate = Boolean(modelId && version && effectiveReference && productionId)
  const canStart = validation && (validation.schema.status !== 'incompatible' || allowPartial)

  const run = async (kind: 'validate' | 'start') => {
    setBusy(kind)
    setError(null)
    try {
      if (kind === 'validate') {
        setValidation(await monitoringApi.validate(target, config))
      } else {
        onStarted(await monitoringApi.start({ ...target, config, allow_partial_schema: allowPartial }))
        setValidation(null)
      }
    } catch (cause) {
      setError(cause instanceof ApiError ? cause.message : 'The request failed.')
    } finally {
      setBusy(null)
    }
  }

  const saveDefaults = async () => {
    setBusy('save')
    setError(null)
    try {
      await monitoringApi.saveConfig(config)
      setSaved(true)
    } catch (cause) {
      setError(cause instanceof ApiError ? cause.message : 'Could not save the thresholds.')
    } finally {
      setBusy(null)
    }
  }

  if (models.length === 0) {
    return (
      <SectionCard title="Start monitoring">
        <Callout title="No registered models">
          <Link to="/models" className="underline underline-offset-2">
            Train and register a model
          </Link>{' '}
          first; monitoring compares production data against a registered model version.
        </Callout>
      </SectionCard>
    )
  }

  const seq = config.sequential
  const setSeq = (patch: Partial<DriftConfig['sequential']>) => update({ sequential: { ...seq, ...patch } })
  const psi = config.psi_thresholds

  return (
    <SectionCard
      title="Start monitoring"
      description="Compare production data with the model's reference data. The schema is checked before anything is computed."
    >
      <div className="space-y-6">
        <fieldset className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
          <legend className="mb-2 text-xs font-semibold tracking-wide text-muted-foreground uppercase">1 · Model and data</legend>
          <Field label="Registered model" htmlFor="mon-model">
            <select
              id="mon-model"
              className={selectClass}
              value={modelId}
              onChange={(e) => {
                setModelId(e.target.value)
                setVersion(models.find((m) => m.id === e.target.value)?.latest_version ?? 0)
                setReferenceId('')
                invalidate()
              }}
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.task_type})
                </option>
              ))}
            </select>
          </Field>
          <Field label="Version" htmlFor="mon-version" hint={selectedVersion ? `Run: ${selectedVersion.run.name}` : undefined}>
            <select
              id="mon-version"
              className={selectClass}
              value={version}
              onChange={(e) => {
                setVersion(Number(e.target.value))
                setReferenceId('')
                invalidate()
              }}
            >
              {model?.versions.map((v) => (
                <option key={v.id} value={v.version}>
                  v{v.version} · {v.run.algorithm}
                </option>
              ))}
            </select>
          </Field>
          <Field
            label="Reference dataset"
            htmlFor="mon-reference"
            hint={!referenceId && trainingDatasetId ? 'Defaults to the model’s training dataset.' : trainingDatasetId ? undefined : 'The training dataset was deleted; choose one.'}
          >
            <select
              id="mon-reference"
              className={selectClass}
              value={effectiveReference}
              onChange={(e) => {
                setReferenceId(e.target.value)
                invalidate()
              }}
            >
              <option value="">Choose…</option>
              {ready.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name}
                  {d.id === trainingDatasetId ? ' (training dataset)' : ''}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Production data">
            <div role="radiogroup" aria-label="Production data source" className="flex rounded-lg border p-0.5">
              {(['existing', 'upload'] as const).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  role="radio"
                  aria-checked={productionMode === mode}
                  onClick={() => setProductionMode(mode)}
                  className={cn('flex-1 rounded-md px-2 py-1.5 text-sm', productionMode === mode ? 'bg-muted font-medium' : 'text-muted-foreground')}
                >
                  {mode === 'existing' ? 'Existing upload' : 'Upload new CSV'}
                </button>
              ))}
            </div>
            {productionMode === 'existing' && (
              <select
                id="mon-production"
                aria-label="Production dataset"
                className={selectClass}
                value={productionId}
                onChange={(e) => {
                  setProductionId(e.target.value)
                  invalidate()
                }}
              >
                <option value="">Choose…</option>
                {ready.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} ({formatInteger(d.row_count)} rows)
                  </option>
                ))}
              </select>
            )}
          </Field>
        </fieldset>

        {productionMode === 'upload' && (
          <div className="space-y-2">
            <UploadPanel
              limits={limits}
              onUploaded={(dataset) => {
                setPendingUpload(dataset.id)
                invalidate()
                onDatasetsChanged()
              }}
            />
            {pendingUpload && (
              <p className="flex items-center gap-2 text-sm text-muted-foreground">
                <LoaderCircle className="size-4 animate-spin" aria-hidden /> Waiting for profiling to finish; the upload will be selected automatically.
              </p>
            )}
          </div>
        )}

        <fieldset className="space-y-4">
          <legend className="mb-2 text-xs font-semibold tracking-wide text-muted-foreground uppercase">2 · Methods and thresholds</legend>
          <div className="flex flex-wrap gap-x-6 gap-y-2 text-sm">
            <span className="flex items-center gap-2 text-muted-foreground">
              <Checkbox checked disabled aria-label="PSI (always on)" /> PSI (always on: defines severity)
            </span>
            {(
              [
                ['ks', 'Kolmogorov-Smirnov (numerical)'],
                ['chi_square', 'Chi-square (categorical)'],
                ['jensen_shannon', 'Jensen-Shannon divergence'],
              ] as const
            ).map(([key, text]) => (
              <label key={key} className="flex items-center gap-2">
                <Checkbox checked={config.methods[key]} onCheckedChange={(checked) => update({ methods: { ...config.methods, [key]: checked === true } })} />
                {text}
              </label>
            ))}
            <label className="flex items-center gap-2">
              <Checkbox
                checked={config.multiple_testing === 'benjamini_hochberg'}
                onCheckedChange={(checked) => update({ multiple_testing: checked === true ? 'benjamini_hochberg' : 'none' })}
              />
              Benjamini-Hochberg correction
            </label>
          </div>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <NumberField id="mon-alpha" label="Significance level (α)" value={config.significance_level} hint="Applied to BH-adjusted p-values." onChange={(v) => update({ significance_level: v })} />
            <NumberField id="mon-bins" label="PSI / JS bins" value={config.psi_bins} step="1" hint="Reference quantile bins." onChange={(v) => update({ psi_bins: v })} />
            <NumberField id="mon-js" label="JS divergence flag" value={config.js_threshold} hint="Secondary indicator." onChange={(v) => update({ js_threshold: v })} />
            <NumberField id="mon-min" label="Minimum sample size" value={config.min_sample_size} step="1" hint="Per side, non-missing values." onChange={(v) => update({ min_sample_size: v })} />
            {(['low', 'moderate', 'high', 'critical'] as const).map((band) => (
              <NumberField
                key={band}
                id={`mon-psi-${band}`}
                label={`PSI · ${band}`}
                value={psi[band]}
                hint={band === 'low' ? 'Lower bound of each severity band.' : undefined}
                onChange={(v) => update({ psi_thresholds: { ...psi, [band]: v } })}
              />
            ))}
            <NumberField id="mon-share" label="Overall drift share" value={config.overall_drift_share} hint="Share of features that declares data drift." onChange={(v) => update({ overall_drift_share: v })} />
            <NumberField id="mon-missing" label="Missing-rate change flag" value={config.missing_rate_threshold} hint="Absolute change (0.05 = 5 pp)." onChange={(v) => update({ missing_rate_threshold: v })} />
          </div>
          <div className="flex flex-wrap gap-x-6 gap-y-2 text-sm">
            <label className="flex items-center gap-2">
              <Checkbox checked={config.include_target} onCheckedChange={(checked) => update({ include_target: checked === true })} />
              Include the target column in feature drift
            </label>
            <label className="flex items-center gap-2">
              <Checkbox checked={config.include_identifiers} onCheckedChange={(checked) => update({ include_identifiers: checked === true })} />
              Include identifier-like columns
            </label>
          </div>
        </fieldset>

        <fieldset className="space-y-3">
          <legend className="mb-2 text-xs font-semibold tracking-wide text-muted-foreground uppercase">3 · Sequential detection (optional)</legend>
          <label className="flex items-center gap-2 text-sm">
            <Checkbox checked={seq.enabled} onCheckedChange={(checked) => setSeq({ enabled: checked === true })} />
            Run Page-Hinkley over time-ordered batches of the production data
          </label>
          {seq.enabled && (
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
              <Field label="Order rows by" htmlFor="mon-order" hint="A time or sequence column.">
                <select id="mon-order" className={selectClass} value={seq.order_column ?? ''} onChange={(e) => setSeq({ order_column: e.target.value || null })}>
                  <option value="">File row order</option>
                  {productionColumns.map((name) => (
                    <option key={name} value={name}>
                      {name}
                    </option>
                  ))}
                </select>
                {!seq.order_column && (
                  <label className="flex items-center gap-2 pt-1 text-xs">
                    <Checkbox checked={seq.confirm_file_order} onCheckedChange={(checked) => setSeq({ confirm_file_order: checked === true })} />
                    Rows are already in time order
                  </label>
                )}
              </Field>
              <NumberField id="mon-batch" label="Batch size" value={seq.batch_size} step="1" hint={`Batch-mean noise ≈ ${(1 / Math.sqrt(seq.batch_size || 1)).toFixed(3)} SD`} onChange={(v) => setSeq({ batch_size: v })} />
              <NumberField id="mon-delta" label="δ (tolerance, SD)" value={seq.delta} hint="Smaller = more sensitive." onChange={(v) => setSeq({ delta: v })} />
              <NumberField id="mon-lambda" label="λ (threshold, SD)" value={seq.threshold} hint="Larger = fewer false alarms." onChange={(v) => setSeq({ threshold: v })} />
              <NumberField id="mon-minb" label="Minimum batches" value={seq.min_batches} step="1" onChange={(v) => setSeq({ min_batches: v })} />
            </div>
          )}
        </fieldset>

        {validation && <SchemaReportView report={validation.schema} />}
        {validation?.schema.status === 'incompatible' && (
          <label className="flex items-start gap-2 text-sm">
            <Checkbox checked={allowPartial} onCheckedChange={(checked) => setAllowPartial(checked === true)} />
            <span>
              Analyse only the compatible features. Excluded features are listed in the report;
              {validation.schema.predictions_possible ? '' : ' prediction drift and performance cannot be computed without every model input.'}
            </span>
          </label>
        )}
        {error && <Callout tone="error" title="Request failed">{error}</Callout>}
        {saved && <Callout tone="success" title="Saved as the default thresholds for new runs" />}

        <div className="flex flex-wrap items-center justify-between gap-3 border-t pt-4">
          <Button variant="ghost" size="sm" disabled={busy !== null} onClick={() => void saveDefaults()}>
            {busy === 'save' ? <LoaderCircle className="animate-spin" aria-hidden /> : <Save aria-hidden />}
            Save thresholds as default
          </Button>
          <div className="flex gap-2">
            <Button variant="outline" disabled={!canValidate || busy !== null} onClick={() => void run('validate')}>
              {busy === 'validate' ? <LoaderCircle className="animate-spin" aria-hidden /> : <ShieldCheck aria-hidden />}
              Check schema
            </Button>
            <Button disabled={!canStart || busy !== null} onClick={() => void run('start')}>
              {busy === 'start' ? <LoaderCircle className="animate-spin" aria-hidden /> : <Play aria-hidden />}
              Start monitoring run
            </Button>
          </div>
        </div>
        {!validation && canValidate && <p className="text-right text-xs text-muted-foreground">Check the schema before starting a run.</p>}
      </div>
    </SectionCard>
  )
}
