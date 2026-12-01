import { FlaskConical, LoaderCircle, Search } from 'lucide-react'
import { useMemo, useState, type ReactNode } from 'react'
import { Link } from 'react-router'

import { Callout, SectionCard } from '@/components/common/feedback'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { Input } from '@/components/ui/input'
import { datasetsApi, type ColumnSchema, type DatasetSummary } from '@/features/datasets/api'
import { ColumnKindBadge } from '@/features/datasets/components/status-badge'
import { ApiError } from '@/lib/api/client'
import { formatInteger } from '@/lib/format'
import { cn } from '@/lib/utils'

import {
  modelsApi,
  type AlgorithmSpec,
  type ClassWeighting,
  type HyperparameterSpec,
  type RunDetail,
  type SplitStrategy,
  type TaskType,
  type TrainingOptions,
} from '../api'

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

type ParamValues = Record<string, string | boolean | null>

function defaultParams(algorithm: AlgorithmSpec | undefined): ParamValues {
  const values: ParamValues = {}
  for (const spec of algorithm?.hyperparameters ?? []) {
    values[spec.name] = spec.type === 'bool' ? Boolean(spec.default) : spec.default === null ? null : String(spec.default)
  }
  return values
}

function paramError(spec: HyperparameterSpec, value: string | boolean | null): string | null {
  if (spec.type === 'bool' || spec.type === 'choice') return null
  if (value === null) return spec.nullable ? null : 'Required'
  const number = Number(value)
  if (value === '' || !Number.isFinite(number)) return 'Enter a number'
  if (spec.type === 'int' && !Number.isInteger(number)) return 'Whole number'
  if (spec.minimum !== null && number < spec.minimum) return `≥ ${spec.minimum}`
  if (spec.maximum !== null && number > spec.maximum) return `≤ ${spec.maximum}`
  return null
}

/** Describes the currently selected target, so the hint never goes stale. */
function taskHint(column: ColumnSchema | undefined, task: TaskType): string | undefined {
  if (!column) return undefined
  const fits =
    task === 'classification'
      ? column.unique_count >= 2 && column.unique_count <= 50
      : column.data_type === 'integer' || column.data_type === 'float'
  const description =
    column.kind === 'categorical'
      ? `'${column.name}' is categorical (${column.unique_count} distinct values).`
      : `'${column.name}' is numeric (${column.data_type}, ${formatInteger(column.unique_count)} distinct values).`
  return fits ? description : `${description} It does not fit ${task}; the server will reject this combination.`
}

interface Loaded {
  options: TrainingOptions
  columns: ColumnSchema[]
  identifiers: string[]
}

export function TrainingForm({
  algorithms,
  datasets,
  onCreated,
}: {
  algorithms: AlgorithmSpec[]
  datasets: DatasetSummary[]
  onCreated: (run: RunDetail) => void
}) {
  const ready = datasets.filter((dataset) => dataset.status === 'ready')
  const [datasetId, setDatasetId] = useState('')
  const [loaded, setLoaded] = useState<Loaded | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)

  const [task, setTask] = useState<TaskType>('classification')
  const [algorithmId, setAlgorithmId] = useState('')
  const [params, setParams] = useState<ParamValues>({})
  const [target, setTarget] = useState('')
  const [features, setFeatures] = useState<Set<string>>(new Set())
  const [featureQuery, setFeatureQuery] = useState('')
  const [strategy, setStrategy] = useState<SplitStrategy>('random')
  const [fractions, setFractions] = useState({ train: '70', validation: '15', test: '15' })
  const [stratify, setStratify] = useState(true)
  const [timeColumn, setTimeColumn] = useState('')
  const [weighting, setWeighting] = useState<ClassWeighting>('none')
  const [positiveClass, setPositiveClass] = useState('')
  const [seed, setSeed] = useState('42')
  const [name, setName] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [submitError, setSubmitError] = useState<string | null>(null)

  const taskAlgorithms = algorithms.filter((algorithm) => algorithm.task_type === task)
  const algorithm = algorithms.find((candidate) => candidate.id === algorithmId)
  const columns = useMemo(() => loaded?.columns.filter((c) => c.kind !== 'empty') ?? [], [loaded])

  const selectAlgorithm = (id: string) => {
    setAlgorithmId(id)
    setParams(defaultParams(algorithms.find((candidate) => candidate.id === id)))
    if (!algorithms.find((candidate) => candidate.id === id)?.supports_class_weighting) setWeighting('none')
  }
  const selectTask = (next: TaskType) => {
    setTask(next)
    const first = algorithms.find((candidate) => candidate.task_type === next)
    if (first) selectAlgorithm(first.id)
    if (next === 'regression') {
      setWeighting('none')
      setPositiveClass('')
    }
  }

  const chooseDataset = async (id: string) => {
    setDatasetId(id)
    setLoaded(null)
    setLoadError(null)
    setSubmitError(null)
    if (!id) return
    setLoading(true)
    try {
      const [options, schema] = await Promise.all([modelsApi.options(id), datasetsApi.schema(id)])
      setLoaded({ options, columns: schema.columns, identifiers: schema.identifier_columns })
      setTarget(options.target_column ?? '')
      setFeatures(new Set(options.feature_columns))
      selectTask(options.suggested_task_type ?? 'classification')
      setStrategy('random')
      setTimeColumn(options.time_column_candidates[0]?.name ?? '')
    } catch (cause) {
      setLoadError(cause instanceof ApiError ? cause.message : 'Could not load the dataset schema.')
    } finally {
      setLoading(false)
    }
  }

  const fractionValues = { train: Number(fractions.train), validation: Number(fractions.validation), test: Number(fractions.test) }
  const fractionSum = fractionValues.train + fractionValues.validation + fractionValues.test
  const selectedFeatures = [...features].filter((feature) => feature !== target)
  const paramErrors = Object.fromEntries(
    (algorithm?.hyperparameters ?? []).map((spec) => [spec.name, paramError(spec, params[spec.name] ?? null)]),
  )

  const problems: string[] = []
  if (!loaded) problems.push('Choose a dataset.')
  if (loaded && !target) problems.push('Choose a target column.')
  if (loaded && selectedFeatures.length === 0) problems.push('Select at least one feature.')
  if (Math.abs(fractionSum - 100) > 1e-6) problems.push(`Split percentages must add up to 100 (now ${fractionSum}).`)
  if (fractionValues.train < 10 || fractionValues.validation < 5 || fractionValues.test < 5)
    problems.push('Use at least 10% for training and 5% each for validation and test.')
  if (strategy === 'chronological' && !timeColumn) problems.push('Choose a time column for the chronological split.')
  if (strategy === 'chronological' && timeColumn === target) problems.push('The time column cannot be the target.')
  if (Object.values(paramErrors).some(Boolean)) problems.push('Fix the highlighted hyperparameters.')
  if (!/^\d+$/.test(seed) || Number(seed) > 2 ** 32 - 1) problems.push('The random seed must be a whole number.')

  const submit = async () => {
    if (!algorithm || problems.length) return
    setSubmitting(true)
    setSubmitError(null)
    const hyperparameters: Record<string, number | string | boolean | null> = {}
    for (const spec of algorithm.hyperparameters) {
      const value = params[spec.name]
      hyperparameters[spec.name] =
        value === null ? null : spec.type === 'int' || spec.type === 'float' ? Number(value) : value
    }
    try {
      const run = await modelsApi.train({
        dataset_id: datasetId,
        name: name.trim() || undefined,
        task_type: task,
        algorithm: algorithm.id,
        target_column: target,
        feature_columns: selectedFeatures,
        hyperparameters,
        split: {
          strategy,
          train_fraction: fractionValues.train / 100,
          validation_fraction: fractionValues.validation / 100,
          test_fraction: fractionValues.test / 100,
          stratify: task === 'classification' && stratify,
          time_column: strategy === 'chronological' ? timeColumn : null,
        },
        class_weighting: task === 'classification' ? weighting : 'none',
        positive_class: task === 'classification' && positiveClass.trim() ? positiveClass.trim() : null,
        random_seed: Number(seed),
      })
      onCreated(run)
    } catch (cause) {
      setSubmitError(cause instanceof ApiError ? cause.message : 'The training run could not be started.')
    } finally {
      setSubmitting(false)
    }
  }

  const visibleFeatures = columns.filter(
    (column) => column.name !== target && column.name.toLowerCase().includes(featureQuery.trim().toLowerCase()),
  )
  const identifierSelected = selectedFeatures.filter((feature) => loaded?.identifiers.includes(feature))

  return (
    <SectionCard
      title="Train a model"
      description="Preprocessing (imputation, scaling, one-hot encoding) is fitted on the training split only. Validation compares models; the test split is held out for the final estimate."
    >
      {ready.length === 0 ? (
        <Callout title="No ready datasets">
          <Link to="/datasets" className="underline underline-offset-2">
            Upload a dataset
          </Link>{' '}
          first; it can be used for training once profiling finishes.
        </Callout>
      ) : (
        <form
          className="space-y-6"
          onSubmit={(event) => {
            event.preventDefault()
            void submit()
          }}
        >
          {/* 1. Data */}
          <fieldset className="grid gap-4 md:grid-cols-3">
            <legend className="mb-2 text-xs font-semibold tracking-wide text-muted-foreground uppercase">1 · Data</legend>
            <Field label="Dataset" htmlFor="train-dataset">
              <select id="train-dataset" className={selectClass} value={datasetId} onChange={(e) => void chooseDataset(e.target.value)}>
                <option value="">Choose a dataset…</option>
                {ready.map((dataset) => (
                  <option key={dataset.id} value={dataset.id}>
                    {dataset.name} ({formatInteger(dataset.row_count)} × {dataset.column_count})
                  </option>
                ))}
              </select>
            </Field>
            <Field
              label="Target column"
              htmlFor="train-target"
              hint={
                !loaded || !target || target !== loaded.options.target_column
                  ? undefined
                  : loaded.options.selection_saved
                    ? 'Pre-filled from the dataset’s saved selection.'
                    : 'Pre-filled from the target suggestion; confirm or change it.'
              }
            >
              <select id="train-target" className={selectClass} value={target} disabled={!loaded} onChange={(e) => setTarget(e.target.value)}>
                <option value="">Choose…</option>
                {columns.map((column) => (
                  <option key={column.name} value={column.name}>
                    {column.name} · {column.kind}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Task" hint={taskHint(columns.find((column) => column.name === target), task)}>
              <div role="radiogroup" aria-label="Task type" className="flex rounded-lg border p-0.5">
                {(['classification', 'regression'] as const).map((option) => (
                  <button
                    key={option}
                    type="button"
                    role="radio"
                    aria-checked={task === option}
                    onClick={() => selectTask(option)}
                    className={cn('flex-1 rounded-md px-3 py-1.5 text-sm capitalize', task === option ? 'bg-muted font-medium' : 'text-muted-foreground hover:text-foreground')}
                  >
                    {option}
                  </button>
                ))}
              </div>
            </Field>
          </fieldset>
          {loading && (
            <p className="flex items-center gap-2 text-sm text-muted-foreground">
              <LoaderCircle className="size-4 animate-spin" aria-hidden /> Loading schema…
            </p>
          )}
          {loadError && <Callout tone="error" title="Dataset unavailable">{loadError}</Callout>}

          {loaded && (
            <>
              {/* 2. Features */}
              <fieldset className="space-y-2">
                <legend className="mb-2 text-xs font-semibold tracking-wide text-muted-foreground uppercase">
                  2 · Features ({selectedFeatures.length} selected)
                </legend>
                <div className="flex flex-wrap items-center gap-2">
                  <div className="relative min-w-48 flex-1">
                    <Search className="pointer-events-none absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-muted-foreground" aria-hidden />
                    <Input aria-label="Filter features" placeholder="Filter columns…" className="h-9 pl-8" value={featureQuery} onChange={(e) => setFeatureQuery(e.target.value)} />
                  </div>
                  <Button type="button" size="sm" variant="ghost" onClick={() => setFeatures(new Set(loaded.options.feature_columns))}>
                    Recommended
                  </Button>
                  <Button type="button" size="sm" variant="ghost" onClick={() => setFeatures(new Set(columns.map((c) => c.name)))}>
                    All
                  </Button>
                  <Button type="button" size="sm" variant="ghost" onClick={() => setFeatures(new Set())}>
                    None
                  </Button>
                </div>
                <div className="grid max-h-56 gap-1 overflow-y-auto rounded-lg border p-2 sm:grid-cols-2 lg:grid-cols-4">
                  {visibleFeatures.map((column) => (
                    <label key={column.name} className="flex cursor-pointer items-center gap-2 rounded-md px-2 py-1 text-sm hover:bg-muted/50">
                      <Checkbox
                        checked={features.has(column.name)}
                        onCheckedChange={(checked) =>
                          setFeatures((current) => {
                            const next = new Set(current)
                            if (checked === true) next.add(column.name)
                            else next.delete(column.name)
                            return next
                          })
                        }
                      />
                      <span className="min-w-0 flex-1 truncate font-mono text-xs" title={column.name}>
                        {column.name}
                      </span>
                      <ColumnKindBadge kind={column.kind} />
                    </label>
                  ))}
                </div>
                <p className="text-xs text-muted-foreground">
                  The target is never offered as a feature. Numerical columns are median-imputed
                  {algorithm?.id.startsWith('lin') || algorithm?.id.startsWith('logistic') ? ' and standardised' : ''}; categorical columns are
                  imputed and one-hot encoded.
                </p>
                {identifierSelected.length > 0 && (
                  <Callout tone="warning" title="Identifier-like features selected">
                    {identifierSelected.join(', ')} may let the model memorise rows instead of learning patterns.
                  </Callout>
                )}
              </fieldset>

              {/* 3. Algorithm */}
              <fieldset className="space-y-4">
                <legend className="mb-2 text-xs font-semibold tracking-wide text-muted-foreground uppercase">3 · Algorithm</legend>
                <div className="grid gap-4 md:grid-cols-3">
                  <Field label="Algorithm" htmlFor="train-algorithm" hint={algorithm?.description}>
                    <select id="train-algorithm" className={selectClass} value={algorithmId} onChange={(e) => selectAlgorithm(e.target.value)}>
                      {taskAlgorithms.map((candidate) => (
                        <option key={candidate.id} value={candidate.id}>
                          {candidate.name}
                        </option>
                      ))}
                    </select>
                  </Field>
                  {task === 'classification' && (
                    <>
                      <Field
                        label="Class imbalance"
                        htmlFor="train-weighting"
                        hint="Balanced weights each class inversely to its training frequency."
                      >
                        <select
                          id="train-weighting"
                          className={selectClass}
                          value={weighting}
                          disabled={!algorithm?.supports_class_weighting}
                          onChange={(e) => setWeighting(e.target.value as ClassWeighting)}
                        >
                          <option value="none">No reweighting</option>
                          <option value="balanced">Balanced class weights</option>
                        </select>
                      </Field>
                      <Field label="Positive class (binary)" htmlFor="train-positive" hint="Used for precision, recall and F1. Empty = minority class.">
                        <Input id="train-positive" className="h-9" placeholder="Auto (minority class)" value={positiveClass} onChange={(e) => setPositiveClass(e.target.value)} />
                      </Field>
                    </>
                  )}
                </div>
                {algorithm && algorithm.hyperparameters.length > 0 && (
                  <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                    {algorithm.hyperparameters.map((spec) => {
                      const value = params[spec.name] ?? null
                      const error = paramErrors[spec.name]
                      const id = `param-${spec.name}`
                      return (
                        <Field key={spec.name} label={spec.label} htmlFor={id} hint={error ? undefined : spec.description}>
                          {spec.type === 'bool' ? (
                            <label className="flex h-9 items-center gap-2 text-sm">
                              <Checkbox id={id} checked={value === true} onCheckedChange={(checked) => setParams({ ...params, [spec.name]: checked === true })} />
                              Enabled
                            </label>
                          ) : spec.type === 'choice' ? (
                            <select id={id} className={selectClass} value={String(value)} onChange={(e) => setParams({ ...params, [spec.name]: e.target.value })}>
                              {spec.choices?.map((choice) => (
                                <option key={choice} value={choice}>
                                  {choice}
                                </option>
                              ))}
                            </select>
                          ) : (
                            <div className="flex items-center gap-2">
                              <Input
                                id={id}
                                inputMode="decimal"
                                aria-invalid={Boolean(error)}
                                className="h-9"
                                disabled={value === null}
                                placeholder={value === null ? 'No limit' : undefined}
                                value={value === null ? '' : String(value)}
                                onChange={(e) => setParams({ ...params, [spec.name]: e.target.value })}
                              />
                              {spec.nullable && (
                                <label className="flex shrink-0 items-center gap-1 text-xs text-muted-foreground">
                                  <Checkbox
                                    checked={value === null}
                                    onCheckedChange={(checked) =>
                                      setParams({ ...params, [spec.name]: checked === true ? null : String(spec.minimum ?? 1) })
                                    }
                                  />
                                  None
                                </label>
                              )}
                            </div>
                          )}
                          {error && <p className="text-xs text-destructive">{error}</p>}
                        </Field>
                      )
                    })}
                  </div>
                )}
              </fieldset>

              {/* 4. Split & reproducibility */}
              <fieldset className="space-y-4">
                <legend className="mb-2 text-xs font-semibold tracking-wide text-muted-foreground uppercase">4 · Split & reproducibility</legend>
                <div className="grid gap-4 md:grid-cols-3">
                  <Field label="Split strategy" hint={strategy === 'chronological' ? 'Earliest rows train, later rows validate, the latest rows test.' : 'Rows are shuffled with the seed.'}>
                    <div role="radiogroup" aria-label="Split strategy" className="flex rounded-lg border p-0.5">
                      {(['random', 'chronological'] as const).map((option) => (
                        <button
                          key={option}
                          type="button"
                          role="radio"
                          aria-checked={strategy === option}
                          onClick={() => setStrategy(option)}
                          className={cn('flex-1 rounded-md px-3 py-1.5 text-sm capitalize', strategy === option ? 'bg-muted font-medium' : 'text-muted-foreground hover:text-foreground')}
                        >
                          {option}
                        </button>
                      ))}
                    </div>
                  </Field>
                  {strategy === 'chronological' ? (
                    <Field label="Time column" htmlFor="train-time" hint="Numeric times or dates.">
                      <select id="train-time" className={selectClass} value={timeColumn} onChange={(e) => setTimeColumn(e.target.value)}>
                        <option value="">Choose…</option>
                        {loaded.options.time_column_candidates.length > 0 && (
                          <optgroup label="Suggested">
                            {loaded.options.time_column_candidates.map((candidate) => (
                              <option key={candidate.name} value={candidate.name}>
                                {candidate.name}
                              </option>
                            ))}
                          </optgroup>
                        )}
                        <optgroup label="All columns">
                          {columns
                            .filter((c) => c.name !== target)
                            .map((column) => (
                              <option key={column.name} value={column.name}>
                                {column.name}
                              </option>
                            ))}
                        </optgroup>
                      </select>
                    </Field>
                  ) : (
                    task === 'classification' && (
                      <Field label="Stratify" hint="Keep class proportions equal across splits.">
                        <label className="flex h-9 items-center gap-2 text-sm">
                          <Checkbox checked={stratify} onCheckedChange={(checked) => setStratify(checked === true)} />
                          Stratified by target
                        </label>
                      </Field>
                    )
                  )}
                  <Field label="Random seed" htmlFor="train-seed" hint="Same seed + same data = same split and model.">
                    <Input id="train-seed" inputMode="numeric" className="h-9" value={seed} onChange={(e) => setSeed(e.target.value)} />
                  </Field>
                </div>
                <div className="grid gap-4 sm:grid-cols-3">
                  {(['train', 'validation', 'test'] as const).map((part) => (
                    <Field key={part} label={`${part[0].toUpperCase()}${part.slice(1)} %`} htmlFor={`split-${part}`}>
                      <Input
                        id={`split-${part}`}
                        inputMode="numeric"
                        className="h-9"
                        value={fractions[part]}
                        onChange={(e) => setFractions({ ...fractions, [part]: e.target.value })}
                      />
                    </Field>
                  ))}
                </div>
              </fieldset>

              <Field label="Run name (optional)" htmlFor="train-name">
                <Input id="train-name" className="h-9" maxLength={255} placeholder={algorithm ? `${algorithm.name} · ${ready.find((d) => d.id === datasetId)?.name ?? ''}` : ''} value={name} onChange={(e) => setName(e.target.value)} />
              </Field>
            </>
          )}

          {submitError && <Callout tone="error" title="Training not started">{submitError}</Callout>}
          <div className="flex flex-wrap items-center justify-between gap-3 border-t pt-4">
            <p className="text-sm text-muted-foreground">{problems[0] ?? 'Ready to train. The run is queued and trains in the background.'}</p>
            <Button type="submit" disabled={submitting || problems.length > 0}>
              {submitting ? <LoaderCircle className="animate-spin" aria-hidden /> : <FlaskConical aria-hidden />}
              Start training
            </Button>
          </div>
        </form>
      )}
    </SectionCard>
  )
}
