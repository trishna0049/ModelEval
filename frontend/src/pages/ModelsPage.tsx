import { Boxes, CircleCheck, FlaskConical, LoaderCircle } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router'

import { getNavItem } from '@/app/navigation'
import { Callout, StatTile } from '@/components/common/feedback'
import { PageHeader } from '@/components/common/page-header'
import { Skeleton } from '@/components/ui/skeleton'
import { datasetsApi } from '@/features/datasets/api'
import { modelsApi, type RunDetail } from '@/features/models/api'
import { ComparisonPanel } from '@/features/models/components/comparison-panel'
import { RegistryPanel } from '@/features/models/components/registry-panel'
import { RunsTable } from '@/features/models/components/runs-table'
import { TrainingForm } from '@/features/models/components/training-form'
import { formatInteger } from '@/lib/format'
import { useInterval, useResource } from '@/lib/use-resource'

const PAGE_SIZE = 10
const POLL_MS = 2000

export function ModelsPage() {
  const item = getNavItem('/models')
  const [page, setPage] = useState(1)
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [lastCreated, setLastCreated] = useState<RunDetail | null>(null)

  const algorithms = useResource('algorithms', (signal) => modelsApi.algorithms(signal))
  const datasets = useResource('datasets', (signal) => datasetsApi.list(1, 100, signal))
  const overview = useResource('models-overview', (signal) => modelsApi.overview(signal))
  const runs = useResource(`runs:${page}`, (signal) => modelsApi.runs(page, PAGE_SIZE, signal))
  const registry = useResource('registry', (signal) => modelsApi.registry(signal))

  const refresh = () => {
    overview.reload({ silent: true })
    runs.reload({ silent: true })
    registry.reload({ silent: true })
  }
  const active = (overview.data?.queued_runs ?? 0) + (overview.data?.running_runs ?? 0) > 0
  useInterval(active, POLL_MS, refresh)

  const toggle = (id: string, checked: boolean) =>
    setSelected((current) => {
      const next = new Set(current)
      if (checked) next.add(id)
      else next.delete(id)
      return next
    })

  const stats = overview.data
  return (
    <>
      <PageHeader title={item.title} description="Train, evaluate, compare and register classification and regression models." />

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {stats ? (
          <>
            <StatTile label="Training runs" icon={FlaskConical} value={formatInteger(stats.total_runs)} detail={`${stats.failed_runs} failed`} />
            <StatTile
              label="In progress"
              icon={LoaderCircle}
              value={formatInteger(stats.queued_runs + stats.running_runs)}
              detail={`${stats.running_runs} training · ${stats.queued_runs} queued`}
            />
            <StatTile label="Completed" icon={CircleCheck} value={formatInteger(stats.completed_runs)} detail="With stored artifacts" />
            <StatTile
              label="Registered models"
              icon={Boxes}
              value={formatInteger(stats.registered_models)}
              detail={`${stats.model_versions} version${stats.model_versions === 1 ? '' : 's'} in total`}
            />
          </>
        ) : (
          Array.from({ length: 4 }, (_, index) => <Skeleton key={index} className="h-[104px] rounded-xl" />)
        )}
      </div>

      {(algorithms.error || datasets.error) && (
        <Callout tone="error" title="Training setup unavailable">
          {(algorithms.error ?? datasets.error)?.message}
        </Callout>
      )}
      {algorithms.data && datasets.data && (
        <TrainingForm
          algorithms={algorithms.data}
          datasets={datasets.data.items}
          onCreated={(run) => {
            setLastCreated(run)
            if (page !== 1) setPage(1)
            refresh()
          }}
        />
      )}
      {lastCreated && (
        <Callout
          tone="success"
          icon={CircleCheck}
          title={`“${lastCreated.name}” queued`}
          action={
            <Link to={`/models/runs/${lastCreated.id}`} className="text-sm font-medium underline-offset-4 hover:underline">
              Follow progress
            </Link>
          }
        >
          It trains in the background; its status updates below.
        </Callout>
      )}

      {selected.size > 0 && (
        <ComparisonPanel runIds={[...selected]} algorithms={algorithms.data ?? []} onClear={() => setSelected(new Set())} />
      )}

      <RunsTable
        page={runs.data}
        loading={runs.loading}
        error={runs.error}
        algorithms={algorithms.data ?? []}
        models={registry.data?.items ?? []}
        selected={selected}
        onToggle={toggle}
        onPageChange={setPage}
        onChanged={refresh}
        onRegistered={refresh}
        onRetry={() => runs.reload()}
      />

      <RegistryPanel
        models={registry.data?.items ?? null}
        loading={registry.loading}
        error={registry.error}
        algorithms={algorithms.data ?? []}
        onChanged={refresh}
        onRetry={() => registry.reload()}
      />
    </>
  )
}
