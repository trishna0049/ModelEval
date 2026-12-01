import { Activity, Boxes, CircleCheck, ListChecks, TriangleAlert } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router'

import { getNavItem } from '@/app/navigation'
import { Callout, StatTile } from '@/components/common/feedback'
import { PageHeader } from '@/components/common/page-header'
import { Skeleton } from '@/components/ui/skeleton'
import { datasetsApi } from '@/features/datasets/api'
import { modelsApi } from '@/features/models/api'
import { monitoringApi, type MonitoringRunDetail } from '@/features/monitoring/api'
import { HealthBadge, MonitoringStatusBadge } from '@/features/monitoring/components/badges'
import { HistoryTable, RunComparisonPanel } from '@/features/monitoring/components/history'
import { MonitoringForm } from '@/features/monitoring/components/monitoring-form'
import { formatInteger, formatRelative } from '@/lib/format'
import { useInterval, useResource } from '@/lib/use-resource'

const PAGE_SIZE = 10

export function MonitoringPage() {
  const item = getNavItem('/monitoring')
  const [page, setPage] = useState(1)
  const [modelFilter, setModelFilter] = useState('')
  const [versionFilter, setVersionFilter] = useState<number | null>(null)
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [started, setStarted] = useState<MonitoringRunDetail | null>(null)

  const overview = useResource('monitoring-overview', (signal) => monitoringApi.overview(signal))
  const registry = useResource('registry', (signal) => modelsApi.registry(signal))
  const datasets = useResource('datasets-all', (signal) => datasetsApi.list(1, 100, signal))
  const defaults = useResource('monitoring-config', (signal) => monitoringApi.config(signal))
  const history = useResource(`history:${page}:${modelFilter}:${versionFilter ?? ''}`, (signal) =>
    monitoringApi.runs({ page, pageSize: PAGE_SIZE, modelId: modelFilter || undefined, version: versionFilter ?? undefined }, signal),
  )

  const refresh = () => {
    overview.reload({ silent: true })
    history.reload({ silent: true })
  }
  const pendingUploads = (datasets.data?.items ?? []).some((d) => d.status === 'processing')
  useInterval((overview.data?.active_runs ?? 0) > 0, 2000, refresh)
  useInterval(pendingUploads, 2000, () => datasets.reload({ silent: true }))

  const stats = overview.data
  const latest = stats?.latest
  return (
    <>
      <PageHeader title={item.title} description="Statistical drift detection and model health for registered models." />

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-6">
        {stats ? (
          <>
            <StatTile label="Monitoring runs" icon={Activity} value={formatInteger(stats.total_runs)} detail={`${stats.active_runs} active · ${stats.failed_runs} failed`} />
            <StatTile label="Models monitored" icon={Boxes} value={formatInteger(stats.models_monitored)} detail="Distinct registered models" />
            <StatTile label="Features analysed" icon={ListChecks} value={formatInteger(stats.features_analysed)} detail="Latest run per model version" />
            <StatTile label="Features showing drift" icon={TriangleAlert} value={formatInteger(stats.features_with_drift)} detail="Severity low or above" />
            <StatTile label="High-severity alerts" icon={TriangleAlert} value={formatInteger(stats.high_severity_alerts)} detail="High or critical features" />
            <div className="rounded-xl border bg-card p-4">
              <div className="flex items-center justify-between text-sm text-muted-foreground">
                <span>Latest run</span>
                <CircleCheck className="size-4" aria-hidden />
              </div>
              {latest ? (
                <div className="mt-2 space-y-1">
                  {latest.status === 'completed' ? <HealthBadge status={latest.summary?.data_drift.status} /> : <MonitoringStatusBadge status={latest.status} stage={latest.progress_stage} />}
                  <p className="truncate text-xs text-muted-foreground">
                    <Link to={`/monitoring/runs/${latest.id}`} className="hover:underline">
                      {latest.model_name} v{latest.model_version}
                    </Link>{' '}
                    · {formatRelative(latest.created_at)}
                  </p>
                </div>
              ) : (
                <p className="mt-2 text-sm text-muted-foreground">No runs yet</p>
              )}
            </div>
          </>
        ) : (
          Array.from({ length: 6 }, (_, i) => <Skeleton key={i} className="h-[104px] rounded-xl" />)
        )}
      </div>

      {(registry.error || datasets.error || defaults.error) && (
        <Callout tone="error" title="Monitoring setup unavailable">
          {(registry.error ?? datasets.error ?? defaults.error)?.message}
        </Callout>
      )}
      {registry.data && datasets.data && defaults.data && (
        <MonitoringForm
          models={registry.data.items}
          datasets={datasets.data.items}
          defaults={defaults.data.config}
          onDatasetsChanged={() => datasets.reload({ silent: true })}
          onStarted={(run) => {
            setStarted(run)
            setPage(1)
            refresh()
          }}
        />
      )}
      {started && (
        <Callout
          tone="success"
          icon={CircleCheck}
          title={`“${started.name}” queued`}
          action={
            <Link to={`/monitoring/runs/${started.id}`} className="text-sm font-medium underline-offset-4 hover:underline">
              Open report
            </Link>
          }
        >
          The comparison runs in the background; the report opens when it completes.
        </Callout>
      )}

      {selected.size > 0 && <RunComparisonPanel ids={[...selected]} onClear={() => setSelected(new Set())} />}

      <HistoryTable
        page={history.data}
        loading={history.loading}
        error={history.error}
        models={registry.data?.items ?? []}
        modelFilter={modelFilter}
        versionFilter={versionFilter}
        onFilter={(model, version) => {
          setModelFilter(model)
          setVersionFilter(version)
          setPage(1)
        }}
        onPageChange={setPage}
        selected={selected}
        onToggle={(id, checked) =>
          setSelected((current) => {
            const next = new Set(current)
            if (checked) next.add(id)
            else next.delete(id)
            return next
          })
        }
        onRetry={() => history.reload()}
      />
    </>
  )
}
