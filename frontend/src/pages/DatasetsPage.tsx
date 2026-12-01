import { Clock, Database, HardDrive, Rows3 } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router'

import { getNavItem } from '@/app/navigation'
import { PageHeader } from '@/components/common/page-header'
import { Skeleton } from '@/components/ui/skeleton'
import { datasetsApi, getLimits } from '@/features/datasets/api'
import { DatasetTable } from '@/features/datasets/components/dataset-table'
import { Callout, StatTile } from '@/features/datasets/components/feedback'
import { DatasetStatusBadge } from '@/features/datasets/components/status-badge'
import { UploadPanel } from '@/features/datasets/components/upload-panel'
import { formatBytes, formatCompact, formatInteger, formatRelative } from '@/features/datasets/format'
import { useInterval, useResource } from '@/features/datasets/use-resource'

const PAGE_SIZE = 10
const POLL_MS = 2000

export function DatasetsPage() {
  const item = getNavItem('/datasets')
  const [page, setPage] = useState(1)

  const limits = useResource('limits', () => getLimits())
  const overview = useResource('overview', (signal) => datasetsApi.overview(signal))
  const list = useResource(`list:${page}`, (signal) => datasetsApi.list(page, PAGE_SIZE, signal))

  const refresh = () => {
    overview.reload({ silent: true })
    list.reload({ silent: true })
  }

  // Keep statuses fresh while anything is still being profiled.
  const processing = (overview.data?.processing_datasets ?? 0) > 0
  useInterval(processing, POLL_MS, refresh)

  const afterDelete = () => {
    // Step back if the last item on a page was removed.
    if (list.data && list.data.items.length === 1 && page > 1) setPage(page - 1)
    refresh()
  }

  const stats = overview.data
  return (
    <>
      <PageHeader title={item.title} description={item.description} />

      {limits.error && (
        <Callout tone="error" title="Upload limits unavailable">
          {limits.error.message} Uploads are disabled until the API is reachable.
        </Callout>
      )}

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {stats ? (
          <>
            <StatTile
              label="Datasets"
              icon={Database}
              value={formatInteger(stats.total_datasets)}
              detail={
                stats.total_datasets
                  ? `${stats.ready_datasets} ready · ${stats.processing_datasets} processing · ${stats.failed_datasets} failed`
                  : 'Nothing uploaded yet'
              }
            />
            <StatTile
              label="Total rows"
              icon={Rows3}
              value={formatCompact(stats.total_rows)}
              detail={`${formatInteger(stats.total_rows)} rows across all datasets`}
            />
            <StatTile label="Storage used" icon={HardDrive} value={formatBytes(stats.total_size_bytes)} detail="Original files, unchanged" />
            <StatTile
              label="Latest upload"
              icon={Clock}
              value={stats.recent[0] ? formatRelative(stats.recent[0].created_at) : '—'}
              detail={stats.recent[0]?.name ?? 'No uploads yet'}
            />
          </>
        ) : (
          Array.from({ length: 4 }, (_, index) => <Skeleton key={index} className="h-[104px] rounded-xl" />)
        )}
      </div>

      <div className="grid gap-6 xl:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
        <UploadPanel limits={limits.data} onUploaded={() => (page === 1 ? refresh() : setPage(1))} />

        <section aria-labelledby="recent-title" className="rounded-xl border bg-card p-5 text-card-foreground">
          <h2 id="recent-title" className="font-semibold">
            Recent uploads
          </h2>
          <p className="text-sm text-muted-foreground">The five most recent datasets.</p>
          {stats && stats.recent.length === 0 && (
            <p className="mt-6 text-sm text-muted-foreground">Uploaded datasets will appear here.</p>
          )}
          <ul className="mt-3 divide-y">
            {stats?.recent.map((dataset) => (
              <li key={dataset.id} className="flex items-center justify-between gap-3 py-2.5">
                <div className="min-w-0">
                  <Link to={`/datasets/${dataset.id}`} className="block truncate text-sm font-medium hover:underline">
                    {dataset.name}
                  </Link>
                  <p className="text-xs text-muted-foreground">
                    {formatInteger(dataset.row_count)} × {formatInteger(dataset.column_count)} ·{' '}
                    {formatRelative(dataset.created_at)}
                  </p>
                </div>
                <DatasetStatusBadge status={dataset.status} />
              </li>
            ))}
          </ul>
        </section>
      </div>

      <DatasetTable
        page={list.data}
        loading={list.loading}
        error={list.error}
        onPageChange={setPage}
        onChanged={afterDelete}
        onRetry={() => list.reload()}
      />
    </>
  )
}
