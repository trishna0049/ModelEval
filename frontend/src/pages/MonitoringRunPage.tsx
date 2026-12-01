import { Activity, ArrowLeft, Lightbulb } from 'lucide-react'
import { useState } from 'react'
import { Link, useParams } from 'react-router'

import { EmptyState } from '@/components/common/empty-state'
import { Callout, ErrorState, LoadingRows, SectionCard, StatTile } from '@/components/common/feedback'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { datasetsApi } from '@/features/datasets/api'
import { STAGE_LABEL, monitoringApi } from '@/features/monitoring/api'
import { MonitoringStatusBadge, SeverityBadge } from '@/features/monitoring/components/badges'
import { SchemaReportView } from '@/features/monitoring/components/schema-report'
import {
  DriftScoreChart,
  FeatureReportLoader,
  FeatureTable,
  HealthCards,
  PerformanceSection,
  PredictionSection,
  SequentialSection,
} from '@/features/monitoring/components/report-sections'
import { formatDateTime, formatInteger } from '@/lib/format'
import { useInterval, useResource } from '@/lib/use-resource'

export function MonitoringRunPage() {
  const { runId = '' } = useParams()
  const run = useResource(`monitoring-run:${runId}`, (signal) => monitoringApi.run(runId, signal))
  const data = run.data
  const completed = data?.status === 'completed'
  useInterval(data?.status === 'queued' || data?.status === 'running', 1500, () => run.reload({ silent: true }))
  const features = useResource(completed ? `monitoring-features:${runId}` : null, (signal) => monitoringApi.features(runId, signal))
  const datasets = useResource('datasets-all', (signal) => datasetsApi.list(1, 100, signal))
  const [selected, setSelected] = useState<string | null>(null)

  if (run.error && !data) {
    if (run.error.status === 404 || run.error.status === 422) {
      return (
        <EmptyState
          icon={Activity}
          title="Monitoring run not found"
          description="The link may be wrong."
          action={
            <Button variant="outline" asChild>
              <Link to="/monitoring">Back to monitoring</Link>
            </Button>
          }
        />
      )
    }
    return <ErrorState error={run.error} onRetry={() => run.reload()} what="the monitoring run" />
  }
  if (!data) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-8 w-72" />
        <LoadingRows rows={8} />
      </div>
    )
  }

  const summary = data.summary
  const rows = features.data?.features ?? []
  const current = selected ?? rows[0]?.name ?? null

  return (
    <>
      <div className="space-y-4">
        <Button variant="ghost" size="sm" className="-ml-2" asChild>
          <Link to="/monitoring">
            <ArrowLeft aria-hidden />
            Monitoring
          </Link>
        </Button>
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-2xl font-semibold tracking-tight">{data.name}</h1>
            <MonitoringStatusBadge status={data.status} stage={data.progress_stage} />
            {summary && <SeverityBadge severity={summary.overall_severity} />}
          </div>
          <p className="text-sm text-muted-foreground">
            {data.model_name} v{data.model_version} · reference <span className="font-medium">{data.reference_dataset_name}</span> → production{' '}
            <span className="font-medium">{data.production_dataset_name}</span> · {formatDateTime(data.created_at)}
          </p>
        </div>
      </div>

      {(data.status === 'queued' || data.status === 'running') && (
        <Callout title={data.status === 'queued' ? 'Waiting for a worker' : `Running: ${STAGE_LABEL[data.progress_stage ?? ''] ?? 'starting'}…`}>
          This page updates automatically.
        </Callout>
      )}
      {data.status === 'failed' && (
        <Callout tone="error" title="Monitoring failed">
          {data.error_message}
        </Callout>
      )}

      {completed && summary && (
        <>
          <section aria-labelledby="assessment" className="space-y-3">
            <h2 id="assessment" className="font-semibold">
              Model health
            </h2>
            <p className="text-sm">{summary.overall_assessment}</p>
            <HealthCards summary={summary} />
          </section>

          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-5">
            <StatTile label="Features analysed" value={formatInteger(summary.features_analysed)} detail={`${summary.insufficient_features.length} with insufficient data`} />
            <StatTile label="Drifted (practical)" value={formatInteger(summary.features_with_drift)} detail="Severity low or above" />
            <StatTile label="Statistically significant" value={formatInteger(summary.features_significant)} detail={`After ${summary.methods.multiple_testing === 'none' ? 'no correction' : 'Benjamini-Hochberg'}`} />
            <StatTile label="High severity" value={formatInteger(summary.high_severity_features.length)} detail={summary.high_severity_features.join(', ') || 'None'} />
            <StatTile
              label="Rows compared"
              value={`${formatInteger(summary.sampling.reference_rows_used)} / ${formatInteger(summary.sampling.production_rows_used)}`}
              detail={summary.sampling.reference_sampled || summary.sampling.production_sampled ? `Sampled to ${formatInteger(summary.sampling.max_rows)} rows` : 'Reference / production, full data'}
            />
          </div>

          <SectionCard title="Recommendations" description="Derived from the evidence above. Retraining is only suggested when degradation has been measured.">
            <ul className="space-y-2">
              {summary.recommendations.map((recommendation) => (
                <li key={recommendation.text} className="flex gap-2 text-sm">
                  <Lightbulb className="mt-0.5 size-4 shrink-0 text-muted-foreground" aria-hidden />
                  {recommendation.text}
                </li>
              ))}
            </ul>
          </SectionCard>

          <SectionCard
            title="Feature-level drift"
            description={`Numerical: ${summary.methods.numerical.join(', ')}. Categorical: ${summary.methods.categorical.join(', ')}. Severity uses PSI, gated by BH-adjusted significance.`}
          >
            {features.error ? (
              <ErrorState error={features.error} onRetry={() => features.reload()} what="features" />
            ) : !features.data ? (
              <LoadingRows rows={5} />
            ) : (
              <div className="space-y-6">
                <FeatureTable rows={rows} selected={current} onSelect={setSelected} />
                <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.6fr)]">
                  <div>
                    <h3 className="mb-2 text-sm font-medium">Drift scores across features</h3>
                    <DriftScoreChart rows={rows} thresholds={{ psi_low: data.config.psi_thresholds.low, js: data.config.js_threshold }} />
                  </div>
                  <div className="rounded-lg border p-4">{current ? <FeatureReportLoader runId={data.id} name={current} /> : <p className="text-sm text-muted-foreground">No features.</p>}</div>
                </div>
              </div>
            )}
          </SectionCard>

          <PredictionSection prediction={data.prediction_drift} unavailable={summary.prediction_drift.evidence} />
          <PerformanceSection
            runId={data.id}
            performance={data.performance}
            evaluations={data.label_evaluations}
            datasets={datasets.data?.items ?? []}
            targetColumn={data.schema_report?.columns.find((c) => c.role === 'target')?.name ?? null}
            onSubmitted={() => run.reload({ silent: true })}
          />
          <SequentialSection sequential={data.sequential} />
        </>
      )}

      {data.schema_report && (
        <SectionCard title="Schema validation" description="Checked when the run was created and again when it ran.">
          <SchemaReportView report={data.schema_report} />
        </SectionCard>
      )}

      <SectionCard title="Run configuration" description="Snapshot used by this run; later changes to the defaults do not affect it.">
        <dl className="grid gap-4 text-sm sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <dt className="text-xs text-muted-foreground">Significance</dt>
            <dd>
              α = {data.config.significance_level}, {data.config.multiple_testing === 'none' ? 'no correction' : 'Benjamini-Hochberg'}
            </dd>
          </div>
          <div>
            <dt className="text-xs text-muted-foreground">PSI bands</dt>
            <dd className="tabular-nums">
              {data.config.psi_thresholds.low} / {data.config.psi_thresholds.moderate} / {data.config.psi_thresholds.high} / {data.config.psi_thresholds.critical} ({data.config.psi_bins} bins)
            </dd>
          </div>
          <div>
            <dt className="text-xs text-muted-foreground">Minimum sample · overall share</dt>
            <dd>
              {data.config.min_sample_size} · {data.config.overall_drift_share}
            </dd>
          </div>
          <div>
            <dt className="text-xs text-muted-foreground">Datasets (SHA-256)</dt>
            <dd className="truncate font-mono text-xs" title={`${data.reference_dataset_sha256}\n${data.production_dataset_sha256}`}>
              {data.reference_dataset_sha256.slice(0, 12)}… → {data.production_dataset_sha256.slice(0, 12)}…
            </dd>
          </div>
          <div>
            <dt className="text-xs text-muted-foreground">Duration</dt>
            <dd>{data.duration_ms !== null ? `${(data.duration_ms / 1000).toFixed(1)} s` : '—'}</dd>
          </div>
        </dl>
      </SectionCard>
    </>
  )
}
