import { LoaderCircle, Tags } from 'lucide-react'
import { useState } from 'react'

import { BarList } from '@/components/common/bar-list'
import { Callout, ErrorState, LoadingRows, SectionCard } from '@/components/common/feedback'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import type { DatasetSummary } from '@/features/datasets/api'
import { METRICS, formatMetric } from '@/features/models/api'
import { ApiError } from '@/lib/api/client'
import { formatDateTime, formatInteger, formatPct, formatStat } from '@/lib/format'
import { useResource } from '@/lib/use-resource'
import { cn } from '@/lib/utils'

import {
  formatP,
  formatScore,
  monitoringApi,
  type FeatureReport,
  type FeatureRow,
  type FullSummary,
  type LabelEvaluation,
  type PerformanceResult,
  type PredictionDrift,
  type SequentialResult,
} from '../api'
import { FeatureStatusText, HealthBadge, SeverityBadge } from './badges'
import { PairedBars, PairedColumns, Timeline } from './charts'

// ---------------------------------------------------------------------------
// Health
// ---------------------------------------------------------------------------

const HEALTH_CARDS = [
  { key: 'data_drift', title: 'Data drift', help: 'Input feature distributions, reference vs production.' },
  { key: 'prediction_drift', title: 'Prediction drift', help: 'Distribution of model outputs. Not a performance measure.' },
  { key: 'concept_drift', title: 'Concept drift evidence', help: 'Feature–target relationship. Needs labelled data.' },
  { key: 'performance', title: 'Performance', help: 'Measured on labelled production data only.' },
] as const

export function HealthCards({ summary }: { summary: FullSummary }) {
  return (
    <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
      {HEALTH_CARDS.map((card) => {
        const entry = summary[card.key]
        return (
          <section key={card.key} aria-labelledby={`health-${card.key}`} className="rounded-xl border bg-card p-4">
            <div className="flex items-start justify-between gap-2">
              <h3 id={`health-${card.key}`} className="text-sm font-medium">
                {card.title}
              </h3>
              <HealthBadge status={entry?.status} />
            </div>
            <p className="mt-1 text-xs text-muted-foreground">{card.help}</p>
            <p className="mt-3 text-sm">{entry?.evidence ?? entry?.reason ?? '—'}</p>
            {entry?.severity && <p className="mt-1 text-xs text-muted-foreground">Highest severity: {entry.severity}</p>}
          </section>
        )
      })}
    </div>
  )
}

// ---------------------------------------------------------------------------
// Feature table + charts
// ---------------------------------------------------------------------------

export function FeatureTable({ rows, selected, onSelect }: { rows: FeatureRow[]; selected: string | null; onSelect: (name: string) => void }) {
  return (
    <div className="-mx-5 max-h-[30rem] overflow-auto [&_[data-slot=table-container]]:overflow-visible">
      <Table>
        <TableHeader className="sticky top-0 z-10 bg-card">
          <TableRow>
            <TableHead className="pl-5">Feature</TableHead>
            <TableHead>Type</TableHead>
            <TableHead>Test</TableHead>
            <TableHead className="text-right">Statistic</TableHead>
            <TableHead className="text-right">p (BH-adj.)</TableHead>
            <TableHead className="text-right">PSI</TableHead>
            <TableHead className="text-right">JS</TableHead>
            <TableHead>Severity</TableHead>
            <TableHead className="pr-5">Status</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {rows.map((row) => (
            <TableRow
              key={row.name}
              tabIndex={0}
              aria-selected={row.name === selected}
              onClick={() => onSelect(row.name)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault()
                  onSelect(row.name)
                }
              }}
              className={cn('cursor-pointer outline-none focus-visible:bg-muted/60', row.name === selected && 'bg-muted')}
            >
              <TableCell className="pl-5 font-mono text-xs">
                {row.name}
                {row.new_category_flag && <span className="ml-1.5 rounded bg-muted px-1 font-sans text-[10px]">new categories</span>}
                {row.missing_rate_flag && <span className="ml-1.5 rounded bg-muted px-1 font-sans text-[10px]">missing Δ</span>}
              </TableCell>
              <TableCell className="text-xs capitalize text-muted-foreground">{row.kind}</TableCell>
              <TableCell className="text-xs">{row.primary_test === 'ks' ? 'KS' : row.primary_test === 'chi_square' ? 'χ²' : '—'}</TableCell>
              <TableCell className="text-right text-xs tabular-nums">{formatScore(row.statistic)}</TableCell>
              <TableCell className={cn('text-right text-xs tabular-nums', row.test_valid === false && 'text-muted-foreground line-through')}>
                {formatP(row.adjusted_p_value)}
              </TableCell>
              <TableCell className="text-right text-xs font-medium tabular-nums">{formatScore(row.psi)}</TableCell>
              <TableCell className="text-right text-xs tabular-nums">{formatScore(row.js_divergence)}</TableCell>
              <TableCell>
                <SeverityBadge severity={row.severity} />
              </TableCell>
              <TableCell className="pr-5">
                <FeatureStatusText status={row.status} />
              </TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </div>
  )
}

type ScoreMetric = 'psi' | 'ks_statistic' | 'js_divergence'
const SCORE_LABEL: Record<ScoreMetric, string> = { psi: 'PSI', ks_statistic: 'KS statistic (D)', js_divergence: 'Jensen-Shannon divergence' }

export function DriftScoreChart({ rows, thresholds }: { rows: FeatureRow[]; thresholds: { psi_low: number; js: number } }) {
  const [metric, setMetric] = useState<ScoreMetric>('psi')
  const items = rows
    .filter((row) => row[metric] !== null)
    .sort((a, b) => (b[metric] ?? 0) - (a[metric] ?? 0))
    .slice(0, 25)
    .map((row) => ({
      key: row.name,
      label: row.name,
      value: row[metric],
      display: formatScore(row[metric]),
      highlight: row.practical_drift,
      detail: `Severity: ${row.severity ?? 'n/a'}`,
    }))
  return (
    <div className="space-y-3">
      <div role="radiogroup" aria-label="Drift score" className="flex w-fit rounded-lg border p-0.5">
        {(Object.keys(SCORE_LABEL) as ScoreMetric[]).map((key) => (
          <button
            key={key}
            type="button"
            role="radio"
            aria-checked={metric === key}
            onClick={() => setMetric(key)}
            className={cn('rounded-md px-2.5 py-1 text-xs', metric === key ? 'bg-muted font-medium' : 'text-muted-foreground')}
          >
            {SCORE_LABEL[key]}
          </button>
        ))}
      </div>
      <p className="text-xs text-muted-foreground">
        {metric === 'psi'
          ? `Severity is assigned from PSI (low band starts at ${thresholds.psi_low}); bold rows have practical drift.`
          : metric === 'js_divergence'
            ? `Secondary indicator; flagged at ${thresholds.js}.`
            : 'KS D is the largest gap between the two CDFs (numerical features only).'}
      </p>
      <BarList label={`${SCORE_LABEL[metric]} by feature`} items={items} emptyText="No feature has this score." />
    </div>
  )
}

function StatPair({ label, reference, production }: { label: string; reference: number | null | undefined; production: number | null | undefined }) {
  return (
    <TableRow>
      <TableCell className="pl-0 text-muted-foreground">{label}</TableCell>
      <TableCell className="text-right tabular-nums">{formatStat(reference)}</TableCell>
      <TableCell className="pr-0 text-right tabular-nums">{formatStat(production)}</TableCell>
    </TableRow>
  )
}

export function FeatureDetail({ report }: { report: FeatureReport }) {
  const [view, setView] = useState<'histogram' | 'psi'>('histogram')
  const numeric = report.kind === 'numerical'
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="font-mono font-semibold">{report.name}</h3>
        <SeverityBadge severity={report.severity} />
        <FeatureStatusText status={report.status} />
      </div>
      <Callout>{report.explanation}</Callout>
      <div className="grid gap-6 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
        <div className="space-y-3">
          {numeric && report.histogram && report.psi_bins ? (
            <>
              <div role="radiogroup" aria-label="Distribution view" className="flex w-fit rounded-lg border p-0.5">
                {(['histogram', 'psi'] as const).map((option) => (
                  <button
                    key={option}
                    type="button"
                    role="radio"
                    aria-checked={view === option}
                    onClick={() => setView(option)}
                    className={cn('rounded-md px-2.5 py-1 text-xs', view === option ? 'bg-muted font-medium' : 'text-muted-foreground')}
                  >
                    {option === 'histogram' ? 'Distribution' : 'PSI bins (reference deciles)'}
                  </button>
                ))}
              </div>
              {view === 'histogram' ? (
                <PairedColumns
                  label={`Distribution of ${report.name}`}
                  labels={report.histogram.bin_edges.slice(0, -1).map((edge, i) => `${formatStat(edge)} – ${formatStat(report.histogram!.bin_edges[i + 1])}`)}
                  reference={report.histogram.reference}
                  production={report.histogram.production}
                />
              ) : (
                <PairedColumns label={`PSI bins of ${report.name}`} labels={report.psi_bins.labels} reference={report.psi_bins.reference} production={report.psi_bins.production} />
              )}
              <p className="text-xs text-muted-foreground">
                {view === 'histogram'
                  ? 'Equal-width bins over the 0.5–99.5% range of both samples; values outside are counted in the end bins. Bars are shares of each sample.'
                  : 'PSI is computed on these bins: reference deciles, so each reference bar is ~10%.'}
              </p>
            </>
          ) : report.categories ? (
            <>
              <PairedBars
                label={`Category frequencies of ${report.name}`}
                categories={report.categories.values}
                reference={report.categories.reference}
                production={report.categories.production}
                flags={report.categories.is_new}
              />
              {report.categories.total_categories > report.categories.values.length && (
                <p className="text-xs text-muted-foreground">
                  Showing {report.categories.values.length} of {report.categories.total_categories} categories.
                </p>
              )}
            </>
          ) : (
            <p className="text-sm text-muted-foreground">No distribution: too few values to compare.</p>
          )}
        </div>
        <div className="space-y-4 text-sm">
          <dl className="grid grid-cols-2 gap-3">
            <div>
              <dt className="text-xs text-muted-foreground">Sample sizes</dt>
              <dd className="tabular-nums">
                {formatInteger(report.reference_size)} / {formatInteger(report.production_size)}
              </dd>
            </div>
            <div>
              <dt className="text-xs text-muted-foreground">Test</dt>
              <dd>
                {report.primary_test === 'ks' ? 'Kolmogorov-Smirnov' : report.primary_test === 'chi_square' ? `Chi-square (df ${report.degrees_of_freedom ?? '—'})` : 'None'}
              </dd>
            </div>
            <div>
              <dt className="text-xs text-muted-foreground">p-value · BH-adjusted</dt>
              <dd className="tabular-nums">
                {formatP(report.p_value)} · {formatP(report.adjusted_p_value)} (α {report.significance_level})
              </dd>
            </div>
            <div>
              <dt className="text-xs text-muted-foreground">Statistically significant</dt>
              <dd>{report.significant === null ? 'No valid test' : report.significant ? 'Yes' : 'No'}</dd>
            </div>
            <div>
              <dt className="text-xs text-muted-foreground">PSI · JS divergence</dt>
              <dd className="tabular-nums">
                {formatScore(report.psi)} · {formatScore(report.js_divergence)}
              </dd>
            </div>
            <div>
              <dt className="text-xs text-muted-foreground">PSI bands (low/mod/high/crit)</dt>
              <dd className="tabular-nums">
                {report.thresholds.low}/{report.thresholds.moderate}/{report.thresholds.high}/{report.thresholds.critical}
              </dd>
            </div>
            <div>
              <dt className="text-xs text-muted-foreground">Missing values</dt>
              <dd className="tabular-nums">
                {formatPct(report.reference_missing_rate * 100, 1)} → {formatPct(report.production_missing_rate * 100, 1)}
              </dd>
            </div>
            {report.cramers_v !== null && (
              <div>
                <dt className="text-xs text-muted-foreground">Cramér’s V</dt>
                <dd className="tabular-nums">{formatScore(report.cramers_v)}</dd>
              </div>
            )}
          </dl>
          {report.test_note && <p className="text-xs text-muted-foreground">{report.test_note}</p>}
          {numeric && report.reference_stats && (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead className="pl-0">Statistic</TableHead>
                  <TableHead className="text-right">Reference</TableHead>
                  <TableHead className="pr-0 text-right">Production</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {(['mean', 'std', 'median', 'min', 'max'] as const).map((key) => (
                  <StatPair key={key} label={key} reference={report.reference_stats?.[key]} production={report.production_stats?.[key]} />
                ))}
              </TableBody>
            </Table>
          )}
          {report.new_categories && report.new_categories.length > 0 && (
            <div>
              <p className="text-xs font-medium">New categories in production</p>
              <ul className="mt-1 space-y-0.5 text-xs">
                {report.new_categories.map((c) => (
                  <li key={c.value} className="flex justify-between font-mono">
                    <span>{c.value}</span>
                    <span className="tabular-nums">
                      {formatInteger(c.production_count)} ({formatPct(c.production_share * 100, 1)})
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          )}
          {report.missing_categories && report.missing_categories.length > 0 && (
            <p className="text-xs text-muted-foreground">Absent from production: {report.missing_categories.join(', ')}</p>
          )}
        </div>
      </div>
    </div>
  )
}

export function FeatureReportLoader({ runId, name }: { runId: string; name: string }) {
  const report = useResource(`${runId}:${name}`, (signal) => monitoringApi.feature(runId, name, signal))
  if (report.error) return <ErrorState error={report.error} onRetry={() => report.reload()} what="the feature report" />
  if (!report.data) return <LoadingRows rows={5} />
  return <FeatureDetail report={report.data} />
}

// ---------------------------------------------------------------------------
// Predictions
// ---------------------------------------------------------------------------

export function PredictionSection({ prediction, unavailable }: { prediction: PredictionDrift | null; unavailable?: string | null }) {
  const [selected, setSelected] = useState(0)
  if (!prediction) {
    return (
      <SectionCard title="Prediction drift" description="Distribution of the model’s outputs on reference vs production data.">
        <Callout title="Unavailable">{unavailable ?? 'Predictions could not be generated.'}</Callout>
      </SectionCard>
    )
  }
  const output = prediction.outputs[selected]
  return (
    <SectionCard
      title="Prediction drift"
      description={`Outputs of the registered pipeline on ${formatInteger(prediction.reference_rows)} reference and ${formatInteger(prediction.production_rows)} production rows.`}
      actions={<HealthBadge status={prediction.status} />}
    >
      <div className="space-y-5">
        <Callout>{prediction.note}</Callout>
        {prediction.class_changes && (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Predicted class</TableHead>
                <TableHead className="text-right">Reference share</TableHead>
                <TableHead className="text-right">Production share</TableHead>
                <TableHead className="text-right">Change</TableHead>
                <TableHead className="text-right">Mean probability (ref → prod)</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {prediction.class_changes.map((c) => (
                <TableRow key={c.class}>
                  <TableCell className="font-mono text-xs">{c.class}</TableCell>
                  <TableCell className="text-right tabular-nums">{formatPct(c.reference_share * 100)}</TableCell>
                  <TableCell className="text-right tabular-nums">{formatPct(c.production_share * 100)}</TableCell>
                  <TableCell className="text-right tabular-nums">{(c.change * 100).toFixed(2)} pp</TableCell>
                  <TableCell className="text-right tabular-nums">
                    {c.reference_mean_probability.toFixed(4)} → {c.production_mean_probability.toFixed(4)}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
        {prediction.mean_change !== undefined && (
          <p className="text-sm">
            Mean prediction change <span className="font-medium tabular-nums">{formatStat(prediction.mean_change)}</span> · variance ratio{' '}
            <span className="font-medium tabular-nums">{formatStat(prediction.variance_ratio)}</span>
          </p>
        )}
        {prediction.outputs.length > 1 && (
          <div role="radiogroup" aria-label="Model output" className="flex w-fit rounded-lg border p-0.5">
            {prediction.outputs.map((o, index) => (
              <button
                key={o.name}
                type="button"
                role="radio"
                aria-checked={selected === index}
                onClick={() => setSelected(index)}
                className={cn('rounded-md px-2.5 py-1 font-mono text-xs', selected === index ? 'bg-muted font-medium' : 'text-muted-foreground')}
              >
                {o.name}
              </button>
            ))}
          </div>
        )}
        {output && <FeatureDetail report={output} />}
      </div>
    </SectionCard>
  )
}

// ---------------------------------------------------------------------------
// Performance
// ---------------------------------------------------------------------------

export function PerformanceView({ result, title }: { result: PerformanceResult; title?: string }) {
  if (result.status === 'insufficient_data') {
    return <Callout title={title ?? 'Insufficient labelled data'}>{result.message}</Callout>
  }
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2 text-sm">
        {title && <span className="font-medium">{title}</span>}
        <HealthBadge status={result.status} />
        <span className="text-muted-foreground">
          {formatInteger(result.labelled_rows)} labelled rows
          {result.evaluated_at && ` · evaluated ${formatDateTime(result.evaluated_at)}`}
        </span>
      </div>
      {result.reason && <p className="text-sm">{result.reason}</p>}
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead className="pl-0">Metric</TableHead>
            <TableHead className="text-right">At evaluation (test)</TableHead>
            <TableHead className="text-right">Production</TableHead>
            <TableHead className="pr-0 text-right">Change</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {(result.comparison ?? []).map((row) => (
            <TableRow key={row.metric} className={row.metric === result.primary_metric ? 'font-medium' : undefined}>
              <TableCell className="pl-0">
                {METRICS[row.metric]?.label ?? row.metric}
                {row.metric === result.primary_metric && <span className="ml-1 text-xs text-muted-foreground">(primary)</span>}
              </TableCell>
              <TableCell className="text-right tabular-nums">{formatMetric(row.metric, row.reference)}</TableCell>
              <TableCell className="text-right tabular-nums">{formatMetric(row.metric, row.production)}</TableCell>
              <TableCell className="pr-0 text-right tabular-nums">
                {row.change > 0 ? '+' : ''}
                {METRICS[row.metric]?.ratio ? `${(row.change * 100).toFixed(2)} pp` : formatStat(row.change)}
              </TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
      {result.confidence_interval && (
        <p className="text-xs text-muted-foreground">
          95% bootstrap interval for {METRICS[result.primary_metric ?? '']?.label ?? result.primary_metric}:{' '}
          {formatMetric(result.primary_metric ?? '', result.confidence_interval[0])} – {formatMetric(result.primary_metric ?? '', result.confidence_interval[1])}
        </p>
      )}
      {result.notes.map((note) => (
        <p key={note} className="text-xs text-muted-foreground">
          {note}
        </p>
      ))}
    </div>
  )
}

export function PerformanceSection({
  runId,
  performance,
  evaluations,
  datasets,
  targetColumn,
  onSubmitted,
}: {
  runId: string
  performance: PerformanceResult | null
  evaluations: LabelEvaluation[]
  datasets: DatasetSummary[]
  targetColumn: string | null
  onSubmitted: () => void
}) {
  const [labelsId, setLabelsId] = useState('')
  const [labelColumn, setLabelColumn] = useState('')
  const [joinColumn, setJoinColumn] = useState('')
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const submit = async () => {
    setPending(true)
    setError(null)
    try {
      await monitoringApi.submitLabels(runId, {
        labels_dataset_id: labelsId,
        label_column: labelColumn.trim() || undefined,
        join_column: joinColumn.trim() || undefined,
      })
      onSubmitted()
    } catch (cause) {
      setError(cause instanceof ApiError ? cause.message : 'Labels could not be evaluated.')
    } finally {
      setPending(false)
    }
  }
  return (
    <SectionCard title="Performance monitoring" description="Computed only from real ground-truth labels and compared with the version’s held-out test metrics.">
      <div className="space-y-6">
        {performance ? (
          <PerformanceView result={performance} title="Labels in the production data" />
        ) : (
          <Callout title="Performance unavailable">
            The production data has no ground-truth labels, so performance is not measured. It is never estimated from drift scores.
          </Callout>
        )}
        {evaluations.map((evaluation) => (
          <div key={evaluation.id} className="rounded-lg border p-4">
            <PerformanceView result={evaluation.result} title={`Labels from ${evaluation.labels_dataset_name}${evaluation.join_column ? ` (joined on ${evaluation.join_column})` : ' (matched by row)'}`} />
          </div>
        ))}
        <form
          className="space-y-3 rounded-lg border border-dashed p-4"
          onSubmit={(event) => {
            event.preventDefault()
            if (labelsId && !pending) void submit()
          }}
        >
          <p className="flex items-center gap-2 text-sm font-medium">
            <Tags className="size-4 text-muted-foreground" aria-hidden /> Submit ground-truth labels
          </p>
          <p className="text-xs text-muted-foreground">
            Upload a CSV with the actual outcomes on the Datasets page, then evaluate it here. Each submission is stored separately; this run is not modified.
          </p>
          <div className="grid gap-3 sm:grid-cols-3">
            <select aria-label="Labels dataset" className="h-9 rounded-lg border bg-background px-2.5 text-sm" value={labelsId} onChange={(e) => setLabelsId(e.target.value)}>
              <option value="">Labels dataset…</option>
              {datasets
                .filter((d) => d.status === 'ready')
                .map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} ({formatInteger(d.row_count)} rows)
                  </option>
                ))}
            </select>
            <Input aria-label="Label column" className="h-9" placeholder={`Label column (default ${targetColumn ?? 'target'})`} value={labelColumn} onChange={(e) => setLabelColumn(e.target.value)} />
            <Input aria-label="Join column" className="h-9" placeholder="Join column (empty = match by row)" value={joinColumn} onChange={(e) => setJoinColumn(e.target.value)} />
          </div>
          {error && (
            <p role="alert" className="text-sm text-destructive">
              {error}
            </p>
          )}
          <Button type="submit" size="sm" disabled={!labelsId || pending}>
            {pending && <LoaderCircle className="animate-spin" aria-hidden />}
            Evaluate labels
          </Button>
        </form>
      </div>
    </SectionCard>
  )
}

// ---------------------------------------------------------------------------
// Sequential
// ---------------------------------------------------------------------------

export function SequentialSection({ sequential }: { sequential: SequentialResult | null }) {
  const streams = sequential?.streams ?? []
  const [selected, setSelected] = useState(() => streams.find((s) => s.detections.length)?.name ?? streams[0]?.name ?? '')
  if (!sequential) {
    return (
      <SectionCard title="Sequential drift" description="Page-Hinkley over time-ordered production batches.">
        <Callout title="Not run">
          Sequential detection was not enabled for this run. It needs production rows in time order; a static comparison is never reported as sequential drift.
        </Callout>
      </SectionCard>
    )
  }
  const stream = streams.find((s) => s.name === selected) ?? streams[0]
  return (
    <SectionCard
      title="Sequential drift (Page-Hinkley)"
      description={`${sequential.batches} batches of ${formatInteger(sequential.batch_size)} rows ordered by ${sequential.order}; δ = ${sequential.config.delta}, λ = ${sequential.config.threshold} (reference SD units, batch noise ≈ ${sequential.noise_sd}).`}
    >
      <div className="space-y-4">
        <Callout tone={sequential.sufficient ? 'info' : 'warning'}>{sequential.note}</Callout>
        <div className="flex flex-wrap items-center gap-3">
          <label htmlFor="seq-stream" className="text-sm font-medium">
            Stream
          </label>
          <select id="seq-stream" className="h-8 rounded-lg border bg-background px-2 text-sm" value={stream?.name ?? ''} onChange={(e) => setSelected(e.target.value)}>
            {streams.map((s) => (
              <option key={s.name} value={s.name}>
                {s.name}
                {s.detections.length ? ` · ${s.detections.length} detection(s)` : ''}
              </option>
            ))}
          </select>
          <span className="text-xs text-muted-foreground">
            Affected: {sequential.affected.length ? sequential.affected.join(', ') : 'none'}
          </span>
        </div>
        {stream && (
          <div className="grid gap-6 lg:grid-cols-2">
            <Timeline
              label="Batch mean (reference SD units)"
              valueLabel="z"
              values={stream.batch_values}
              detections={stream.detections.map((d) => d.batch)}
            />
            <Timeline
              label="Page-Hinkley statistic"
              valueLabel="PH"
              values={stream.statistic}
              detections={stream.detections.map((d) => d.batch)}
              threshold={sequential.config.threshold}
            />
          </div>
        )}
        {stream && stream.detections.length > 0 && (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead className="pl-0">Batch</TableHead>
                <TableHead>Rows</TableHead>
                <TableHead>Order value at detection</TableHead>
                <TableHead className="pr-0">Direction</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {stream.detections.map((d) => (
                <TableRow key={d.batch}>
                  <TableCell className="pl-0 tabular-nums">{d.batch}</TableCell>
                  <TableCell className="tabular-nums">
                    {formatInteger(d.start_row)}–{formatInteger(d.end_row)}
                  </TableCell>
                  <TableCell className="font-mono text-xs">{d.order_value ?? '—'}</TableCell>
                  <TableCell className="pr-0 capitalize">{d.direction}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </div>
    </SectionCard>
  )
}
