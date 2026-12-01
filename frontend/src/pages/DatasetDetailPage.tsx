import { ArrowLeft, Database, Trash2 } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { Link, useNavigate, useParams } from 'react-router'

import { EmptyState } from '@/components/common/empty-state'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { datasetsApi, getLimits, type ColumnProfile, type DatasetDetail } from '@/features/datasets/api'
import { ColumnStats } from '@/features/datasets/components/column-stats'
import { DeleteDatasetDialog } from '@/features/datasets/components/delete-dataset-dialog'
import { Callout, ErrorState, LoadingRows, ProcessingState } from '@/features/datasets/components/feedback'
import { PreviewTable } from '@/features/datasets/components/preview-table'
import { QualityReport } from '@/features/datasets/components/quality-report'
import { SchemaPanel } from '@/features/datasets/components/schema-panel'
import { DatasetStatusBadge } from '@/features/datasets/components/status-badge'
import { delimiterLabel, formatBytes, formatDateTime, formatInteger } from '@/features/datasets/format'
import { useInterval, useResource } from '@/features/datasets/use-resource'
import { ApiError } from '@/lib/api/client'

const POLL_MS = 1500

function MetaItem({ label, value, title }: { label: string; value: string; title?: string }) {
  return (
    <div className="min-w-0">
      <dt className="text-xs text-muted-foreground">{label}</dt>
      <dd className="truncate text-sm font-medium" title={title ?? value}>
        {value}
      </dd>
    </div>
  )
}

function Header({ dataset, onDeleted }: { dataset: DatasetDetail; onDeleted: () => void }) {
  return (
    <div className="space-y-4">
      <Button variant="ghost" size="sm" className="-ml-2" asChild>
        <Link to="/datasets">
          <ArrowLeft aria-hidden />
          All datasets
        </Link>
      </Button>
      <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
        <div className="min-w-0 space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="truncate text-2xl font-semibold tracking-tight">{dataset.name}</h1>
            <DatasetStatusBadge status={dataset.status} />
          </div>
          <p className="text-sm text-muted-foreground">{dataset.original_filename}</p>
        </div>
        <DeleteDatasetDialog
          dataset={dataset}
          onDeleted={onDeleted}
          trigger={
            <Button variant="outline">
              <Trash2 aria-hidden />
              Delete
            </Button>
          }
        />
      </div>
      <dl className="grid grid-cols-2 gap-4 rounded-xl border bg-card p-4 sm:grid-cols-4 xl:grid-cols-8">
        <MetaItem label="Rows" value={formatInteger(dataset.row_count)} />
        <MetaItem label="Columns" value={formatInteger(dataset.column_count)} />
        <MetaItem label="File size" value={formatBytes(dataset.file_size_bytes)} />
        <MetaItem label="Uploaded" value={formatDateTime(dataset.created_at)} />
        <MetaItem label="Encoding" value={dataset.encoding === 'utf-8-sig' ? 'UTF-8 (BOM)' : 'UTF-8'} />
        <MetaItem label="Delimiter" value={delimiterLabel(dataset.delimiter)} />
        <MetaItem
          label="Profiling time"
          value={dataset.processing_ms !== null ? `${(dataset.processing_ms / 1000).toFixed(1)} s` : '—'}
        />
        <MetaItem label="SHA-256" value={`${dataset.sha256.slice(0, 12)}…`} title={dataset.sha256} />
      </dl>
    </div>
  )
}

export function DatasetDetailPage() {
  const { datasetId = '' } = useParams()
  const navigate = useNavigate()
  const [tab, setTab] = useState('preview')

  const limits = useResource('limits', () => getLimits())
  const detail = useResource(`detail:${datasetId}`, (signal) => datasetsApi.get(datasetId, signal))
  const dataset = detail.data
  const ready = dataset?.status === 'ready'
  useInterval(dataset?.status === 'processing', POLL_MS, () => detail.reload({ silent: true }))

  const schema = useResource(ready ? `schema:${datasetId}` : null, (signal) => datasetsApi.schema(datasetId, signal))
  const pageMax = limits.data?.profile_column_page_max
  const profile = useResource(ready && pageMax ? `profile:${datasetId}` : null, (signal) =>
    datasetsApi.profile(datasetId, { columnOffset: 0, columnLimit: pageMax }, signal),
  )

  // Further column pages of the profile (only for very wide datasets).
  const [extraColumns, setExtraColumns] = useState<ColumnProfile[]>([])
  const [loadingMore, setLoadingMore] = useState(false)
  const allColumns = profile.data ? [...profile.data.columns, ...extraColumns] : []
  const loadMore = async () => {
    if (!profile.data) return
    setLoadingMore(true)
    try {
      const next = await datasetsApi.profile(datasetId, { columnOffset: allColumns.length, columnLimit: pageMax })
      setExtraColumns((current) => [...current, ...next.columns])
    } finally {
      setLoadingMore(false)
    }
  }

  if (detail.error && !dataset) {
    if (detail.error.status === 404 || detail.error.status === 422) {
      return (
        <EmptyState
          icon={Database}
          title="Dataset not found"
          description="It may have been deleted, or the link is incorrect."
          action={
            <Button variant="outline" asChild>
              <Link to="/datasets">Back to datasets</Link>
            </Button>
          }
        />
      )
    }
    return <ErrorState error={detail.error} onRetry={() => detail.reload()} what="the dataset" />
  }
  if (!dataset || !limits.data) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-8 w-64" />
        <Skeleton className="h-20 w-full rounded-xl" />
        <LoadingRows rows={8} />
      </div>
    )
  }

  const savedTarget = schema.data?.selection.target_column ?? null
  const focusTarget = savedTarget ?? schema.data?.target_suggestions[0]?.column ?? null

  const profileOnly = (content: ReactNode, what: string, error: ApiError | null, retry: () => void) => {
    if (dataset.status === 'processing') return <ProcessingState what={what} />
    if (dataset.status === 'failed') {
      return (
        <Callout tone="error" title="Profiling failed">
          {dataset.error_message ?? 'The dataset could not be profiled.'} The preview is still available.
        </Callout>
      )
    }
    if (error) return <ErrorState error={error} onRetry={retry} what={what.toLowerCase()} />
    return content ?? <LoadingRows rows={6} />
  }

  return (
    <>
      <Header dataset={dataset} onDeleted={() => navigate('/datasets', { replace: true })} />

      {dataset.warnings.map((warning) => (
        <Callout key={warning} tone="warning" title="Validation note">
          {warning}
        </Callout>
      ))}
      {dataset.status === 'failed' && (
        <Callout tone="error" title="Processing failed">
          {dataset.error_message}
        </Callout>
      )}

      <Tabs value={tab} onValueChange={setTab}>
        <TabsList className="w-full justify-start overflow-x-auto sm:w-fit">
          <TabsTrigger value="preview">Preview</TabsTrigger>
          <TabsTrigger value="schema">Schema & target</TabsTrigger>
          <TabsTrigger value="quality">Data quality</TabsTrigger>
          <TabsTrigger value="columns">Column statistics</TabsTrigger>
        </TabsList>

        <TabsContent value="preview" className="mt-4">
          <PreviewTable
            datasetId={dataset.id}
            rowCount={dataset.row_count}
            columnCount={dataset.column_count}
            limits={limits.data}
          />
        </TabsContent>

        <TabsContent value="schema" className="mt-4">
          {profileOnly(
            schema.data && (
              <SchemaPanel
                schema={schema.data}
                onSaved={() => {
                  schema.reload({ silent: true })
                  detail.reload({ silent: true })
                }}
              />
            ),
            'Schema and target suggestions',
            schema.error,
            () => schema.reload(),
          )}
        </TabsContent>

        <TabsContent value="quality" className="mt-4">
          {profileOnly(
            profile.data && schema.data && (
              <QualityReport
                profile={{ ...profile.data, columns: allColumns }}
                focusTarget={focusTarget}
                targetIsSaved={savedTarget !== null}
              />
            ),
            'The data quality report',
            profile.error ?? schema.error,
            () => {
              profile.reload()
              schema.reload()
            },
          )}
        </TabsContent>

        <TabsContent value="columns" className="mt-4">
          {profileOnly(
            profile.data && (
              <ColumnStats
                columns={allColumns}
                totalColumns={profile.data.total_columns}
                loadingMore={loadingMore}
                onLoadMore={() => void loadMore()}
              />
            ),
            'Feature-level statistics',
            profile.error,
            () => profile.reload(),
          )}
        </TabsContent>
      </Tabs>
    </>
  )
}
