import { ArrowLeft, BookmarkPlus, FlaskConical, Trash2 } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { Link, useNavigate, useParams } from 'react-router'

import { BarList } from '@/components/common/bar-list'
import { EmptyState } from '@/components/common/empty-state'
import { Callout, ErrorState, LoadingRows, SectionCard } from '@/components/common/feedback'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { METRICS, STAGE_LABEL, formatMetric, modelsApi, type RunDetail } from '@/features/models/api'
import { ConfirmDialog } from '@/features/models/components/confirm-dialog'
import { ConfusionMatrix } from '@/features/models/components/confusion-matrix'
import { RegisterDialog } from '@/features/models/components/register-dialog'
import { RunStatusBadge } from '@/features/models/components/run-status-badge'
import { formatBytes, formatDateTime, formatInteger } from '@/lib/format'
import { useInterval, useResource } from '@/lib/use-resource'
import { cn } from '@/lib/utils'

const POLL_MS = 1500
const CLASSIFICATION_CARDS = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'log_loss', 'average_precision', 'balanced_accuracy']
const REGRESSION_CARDS = ['mae', 'rmse', 'r2']
const SPLIT_LABEL: Record<string, string> = {
  train: 'Training (fit data — not a generalisation estimate)',
  validation: 'Validation (model selection)',
  test: 'Test (held out)',
  baseline_test: 'Baseline on test (no model)',
}

function MetricCard({ name, run }: { name: string; run: RunDetail }) {
  const meta = METRICS[name]
  const test = run.metrics?.test?.[name]
  const validation = run.metrics?.validation?.[name]
  const baseline = run.metrics?.baseline_test?.[name]
  return (
    <div className="rounded-xl border bg-card p-4">
      <p className="text-sm text-muted-foreground" title={meta.description}>
        {meta.label}
      </p>
      <p className="mt-1.5 text-2xl font-semibold tracking-tight">{formatMetric(name, test)}</p>
      <p className="mt-0.5 text-xs text-muted-foreground">
        Validation {formatMetric(name, validation)} · baseline {formatMetric(name, baseline)}
      </p>
    </div>
  )
}

function Definition({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="min-w-0">
      <dt className="text-xs text-muted-foreground">{label}</dt>
      <dd className="mt-0.5 text-sm font-medium break-words">{children}</dd>
    </div>
  )
}

export function ModelRunPage() {
  const { runId = '' } = useParams()
  const navigate = useNavigate()
  const run = useResource(`run:${runId}`, (signal) => modelsApi.run(runId, signal))
  const algorithms = useResource('algorithms', (signal) => modelsApi.algorithms(signal))
  const registry = useResource('registry', (signal) => modelsApi.registry(signal))
  const [matrixSplit, setMatrixSplit] = useState<'test' | 'validation' | 'train'>('test')
  const data = run.data
  useInterval(data?.status === 'queued' || data?.status === 'running', POLL_MS, () => run.reload({ silent: true }))

  if (run.error && !data) {
    if (run.error.status === 404 || run.error.status === 422) {
      return (
        <EmptyState
          icon={FlaskConical}
          title="Training run not found"
          description="It may have been deleted."
          action={
            <Button variant="outline" asChild>
              <Link to="/models">Back to models</Link>
            </Button>
          }
        />
      )
    }
    return <ErrorState error={run.error} onRetry={() => run.reload()} what="the training run" />
  }
  if (!data) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-8 w-72" />
        <LoadingRows rows={8} />
      </div>
    )
  }

  const algorithm = algorithms.data?.find((a) => a.id === data.algorithm)
  const classification = data.task_type === 'classification'
  const cards = classification ? CLASSIFICATION_CARDS : REGRESSION_CARDS
  const labels = data.details?.label_classes ?? []
  const matrix = data.details?.confusion_matrices?.[matrixSplit]
  const metricNames = cards
  const split = data.split_config

  return (
    <>
      <div className="space-y-4">
        <Button variant="ghost" size="sm" className="-ml-2" asChild>
          <Link to="/models">
            <ArrowLeft aria-hidden />
            All models
          </Link>
        </Button>
        <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
          <div className="min-w-0 space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <h1 className="truncate text-2xl font-semibold tracking-tight">{data.name}</h1>
              <RunStatusBadge status={data.status} stage={data.progress_stage} />
              {data.registered_as && <Badge variant="outline">{data.registered_as}</Badge>}
            </div>
            <p className="text-sm text-muted-foreground">
              {algorithm?.name ?? data.algorithm} · {data.task_type} · target <span className="font-mono">{data.target_column}</span> ·{' '}
              {data.dataset_id ? (
                <Link to={`/datasets/${data.dataset_id}`} className="underline-offset-2 hover:underline">
                  {data.dataset_name}
                </Link>
              ) : (
                `${data.dataset_name} (dataset deleted)`
              )}
            </p>
          </div>
          <div className="flex gap-2">
            {data.status === 'completed' && !data.registered_as && (
              <RegisterDialog
                run={data}
                models={registry.data?.items ?? []}
                onRegistered={() => {
                  run.reload({ silent: true })
                  registry.reload({ silent: true })
                }}
                trigger={
                  <Button>
                    <BookmarkPlus aria-hidden />
                    Register
                  </Button>
                }
              />
            )}
            {data.status !== 'running' && !data.registered_as && (
              <ConfirmDialog
                title={`Delete “${data.name}”?`}
                description="The run’s metrics and its model artifact are removed permanently."
                confirmLabel="Delete run"
                onConfirm={async () => {
                  await modelsApi.deleteRun(data.id)
                  navigate('/models', { replace: true })
                }}
                trigger={
                  <Button variant="outline">
                    <Trash2 aria-hidden />
                    Delete
                  </Button>
                }
              />
            )}
          </div>
        </div>
      </div>

      {(data.status === 'queued' || data.status === 'running') && (
        <Callout title={data.status === 'queued' ? 'Waiting for a training slot' : `Training: ${STAGE_LABEL[data.progress_stage ?? ''] ?? 'starting'}…`}>
          This page updates automatically. Large datasets and scikit-learn gradient boosting can take a few minutes.
        </Callout>
      )}
      {data.status === 'failed' && (
        <Callout tone="error" title="Training failed">
          {data.error_message}
        </Callout>
      )}
      {data.warnings.length > 0 && (
        <Callout tone="warning" title="Things to keep in mind">
          <ul className="list-disc space-y-0.5 pl-4">
            {data.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </Callout>
      )}

      {data.status === 'completed' && data.metrics && (
        <>
          <section aria-labelledby="test-metrics" className="space-y-3">
            <div>
              <h2 id="test-metrics" className="font-semibold">
                Held-out test performance
              </h2>
              <p className="text-sm text-muted-foreground">
                {formatInteger(data.split_sizes?.test ?? 0)} test rows never seen during training or preprocessing.
                {classification && data.positive_class && (
                  <>
                    {' '}
                    Precision, recall and F1 are for the positive class <span className="font-mono">{data.positive_class}</span>.
                  </>
                )}{' '}
                The baseline is a model-free predictor ({classification ? 'always the most frequent training class' : 'always the training mean'}).
              </p>
            </div>
            <div className={cn('grid gap-4 sm:grid-cols-2', classification ? 'xl:grid-cols-4' : 'xl:grid-cols-3')}>
              {cards.map((name) => (
                <MetricCard key={name} name={name} run={data} />
              ))}
            </div>
          </section>

          <SectionCard title="Metrics by split" description="Each split is evaluated separately with a model fitted on the training split only.">
            <div className="-mx-5 overflow-x-auto">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead className="pl-5">Split</TableHead>
                    <TableHead className="text-right">Rows</TableHead>
                    {metricNames.map((name) => (
                      <TableHead key={name} className="text-right whitespace-nowrap">
                        {METRICS[name].label}
                      </TableHead>
                    ))}
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {(['test', 'validation', 'train', 'baseline_test'] as const).map((splitName) => {
                    const values = data.metrics?.[splitName]
                    if (!values) return null
                    return (
                      <TableRow key={splitName} className={splitName === 'test' ? 'font-medium' : splitName === 'train' ? 'text-muted-foreground' : undefined}>
                        <TableCell className="pl-5 whitespace-nowrap">{SPLIT_LABEL[splitName]}</TableCell>
                        <TableCell className="text-right tabular-nums">{formatInteger(Number(values.rows ?? 0))}</TableCell>
                        {metricNames.map((name) => (
                          <TableCell key={name} className="text-right tabular-nums">
                            {formatMetric(name, values[name])}
                          </TableCell>
                        ))}
                      </TableRow>
                    )
                  })}
                </TableBody>
              </Table>
            </div>
          </SectionCard>

          <div className="grid gap-6 xl:grid-cols-2">
            {classification && matrix && (
              <SectionCard
                title="Confusion matrix"
                description="Rows are actual classes, columns predicted. Shading is the share of each actual class."
                actions={
                  <div role="radiogroup" aria-label="Split" className="flex rounded-lg border p-0.5">
                    {(['test', 'validation', 'train'] as const).map((option) => (
                      <button
                        key={option}
                        type="button"
                        role="radio"
                        aria-checked={matrixSplit === option}
                        onClick={() => setMatrixSplit(option)}
                        className={cn('rounded-md px-2.5 py-1 text-xs capitalize', matrixSplit === option ? 'bg-muted font-medium' : 'text-muted-foreground')}
                      >
                        {option}
                      </button>
                    ))}
                  </div>
                }
              >
                <ConfusionMatrix matrix={matrix} labels={labels} split={matrixSplit} />
              </SectionCard>
            )}
            <SectionCard
              title="Feature importance"
              description={`Method: ${data.details?.importance_method ?? '—'}; one-hot levels are summed per column. Importance is not causality.`}
            >
              <BarList
                label="Feature importance"
                emptyText="This model does not expose feature importances."
                items={(data.details?.feature_importances ?? []).slice(0, 20).map((item) => ({
                  key: item.feature,
                  label: item.feature,
                  value: item.importance,
                  display: `${(item.importance * 100).toFixed(1)}%`,
                }))}
              />
            </SectionCard>
          </div>
        </>
      )}

      <div className="grid gap-6 xl:grid-cols-2">
        <SectionCard title="Configuration" description="Everything needed to reproduce this run.">
          <dl className="grid gap-4 sm:grid-cols-2">
            <Definition label="Algorithm">{algorithm?.name ?? data.algorithm}</Definition>
            <Definition label="Random seed">{data.random_seed}</Definition>
            <Definition label="Split">
              {split.strategy === 'chronological' ? `Chronological by ${split.time_column}` : `Random${split.stratify && classification ? ', stratified' : ''}`} ·{' '}
              {Math.round(split.train_fraction * 100)}/{Math.round(split.validation_fraction * 100)}/{Math.round(split.test_fraction * 100)}
            </Definition>
            <Definition label="Rows (train / validation / test)">
              {data.split_sizes
                ? `${formatInteger(data.split_sizes.train)} / ${formatInteger(data.split_sizes.validation)} / ${formatInteger(data.split_sizes.test)}`
                : '—'}
            </Definition>
            {classification && <Definition label="Class imbalance handling">{data.class_weighting === 'balanced' ? 'Balanced class weights (from training labels)' : 'None'}</Definition>}
            {classification && <Definition label="Positive class">{data.positive_class ?? 'Auto (minority class)'}</Definition>}
            <Definition label="Hyperparameters">
              <span className="font-mono text-xs font-normal">
                {Object.entries(data.hyperparameters)
                  .map(([key, value]) => `${key}=${value === null ? 'None' : String(value)}`)
                  .join(', ') || '—'}
              </span>
            </Definition>
            <Definition label={`Features (${data.feature_columns.length})`}>
              <span className="font-mono text-xs font-normal">{data.feature_columns.join(', ')}</span>
            </Definition>
          </dl>
        </SectionCard>
        <SectionCard title="Artifact & environment" description="The serialised pipeline is stored on disk, outside the database.">
          <dl className="grid gap-4 sm:grid-cols-2">
            <Definition label="Artifact">{data.artifact_key ? <span className="font-mono text-xs">{data.artifact_key}</span> : '—'}</Definition>
            <Definition label="Size">{data.artifact_size_bytes ? formatBytes(data.artifact_size_bytes) : '—'}</Definition>
            <Definition label="SHA-256">
              <span className="font-mono text-xs font-normal">{data.artifact_sha256 ?? '—'}</span>
            </Definition>
            <Definition label="Dataset SHA-256">
              <span className="font-mono text-xs font-normal">{data.dataset_sha256}</span>
            </Definition>
            <Definition label="Created">{formatDateTime(data.created_at)}</Definition>
            <Definition label="Training time">{data.training_ms !== null ? `${(data.training_ms / 1000).toFixed(1)} s` : '—'}</Definition>
            {data.environment && (
              <Definition label="Libraries">
                <span className="font-mono text-xs font-normal">
                  {Object.entries(data.environment)
                    .map(([key, value]) => `${key} ${value}`)
                    .join(' · ')}
                </span>
              </Definition>
            )}
          </dl>
        </SectionCard>
      </div>
    </>
  )
}
