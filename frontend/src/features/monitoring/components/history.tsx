import { Activity, ChevronLeft, ChevronRight, Eye, X } from 'lucide-react'
import { Link } from 'react-router'

import { EmptyState } from '@/components/common/empty-state'
import { ErrorState, LoadingRows, SectionCard } from '@/components/common/feedback'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import type { RegisteredModel } from '@/features/models/api'
import type { ApiError } from '@/lib/api/client'
import { formatDateTime } from '@/lib/format'
import { useResource } from '@/lib/use-resource'

import { formatScore, monitoringApi, type MonitoringRunPage } from '../api'
import { HealthBadge, MonitoringStatusBadge, SeverityBadge } from './badges'

export function HistoryTable({
  page,
  loading,
  error,
  models,
  modelFilter,
  versionFilter,
  onFilter,
  onPageChange,
  selected,
  onToggle,
  onRetry,
}: {
  page: MonitoringRunPage | null
  loading: boolean
  error: ApiError | null
  models: RegisteredModel[]
  modelFilter: string
  versionFilter: number | null
  onFilter: (model: string, version: number | null) => void
  onPageChange: (page: number) => void
  selected: Set<string>
  onToggle: (id: string, checked: boolean) => void
  onRetry: () => void
}) {
  const model = models.find((m) => m.id === modelFilter)
  return (
    <SectionCard
      title="Monitoring history"
      description="Every run is kept; none is overwritten. Tick completed runs to compare them over time."
      actions={
        <div className="flex flex-wrap gap-2">
          <select
            aria-label="Filter by model"
            className="h-8 rounded-lg border bg-background px-2 text-sm"
            value={modelFilter}
            onChange={(e) => onFilter(e.target.value, null)}
          >
            <option value="">All models</option>
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name}
              </option>
            ))}
          </select>
          <select
            aria-label="Filter by version"
            className="h-8 rounded-lg border bg-background px-2 text-sm disabled:opacity-50"
            disabled={!model}
            value={versionFilter ?? ''}
            onChange={(e) => onFilter(modelFilter, e.target.value ? Number(e.target.value) : null)}
          >
            <option value="">All versions</option>
            {model?.versions.map((v) => (
              <option key={v.id} value={v.version}>
                v{v.version}
              </option>
            ))}
          </select>
        </div>
      }
    >
      {error && !page ? (
        <ErrorState error={error} onRetry={onRetry} what="monitoring history" />
      ) : !page ? (
        <LoadingRows rows={4} />
      ) : page.total === 0 ? (
        <EmptyState icon={Activity} title="No monitoring runs" description="Start a monitoring run above; results will be listed here." />
      ) : (
        <>
          <div className="-mx-5 overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead className="w-10 pl-5">
                    <span className="sr-only">Compare</span>
                  </TableHead>
                  <TableHead>Run</TableHead>
                  <TableHead>Model</TableHead>
                  <TableHead>When</TableHead>
                  <TableHead className="text-right">Drifted features</TableHead>
                  <TableHead>Data drift</TableHead>
                  <TableHead>Performance</TableHead>
                  <TableHead>Severity</TableHead>
                  <TableHead className="pr-5 text-right">
                    <span className="sr-only">Open</span>
                  </TableHead>
                </TableRow>
              </TableHeader>
              <TableBody className={loading ? 'opacity-60 transition-opacity' : undefined}>
                {page.items.map((run) => (
                  <TableRow key={run.id} data-state={selected.has(run.id) ? 'selected' : undefined}>
                    <TableCell className="pl-5">
                      <Checkbox
                        aria-label={`Compare ${run.name}`}
                        disabled={run.status !== 'completed'}
                        checked={selected.has(run.id)}
                        onCheckedChange={(checked) => onToggle(run.id, checked === true)}
                      />
                    </TableCell>
                    <TableCell className="max-w-72">
                      <Link to={`/monitoring/runs/${run.id}`} className="block truncate font-medium hover:underline" title={run.name}>
                        {run.name}
                      </Link>
                      <span className="block truncate text-xs text-muted-foreground">
                        {run.reference_dataset_name} → {run.production_dataset_name}
                      </span>
                    </TableCell>
                    <TableCell className="whitespace-nowrap">
                      {run.model_name} <span className="text-muted-foreground">v{run.model_version}</span>
                    </TableCell>
                    <TableCell className="whitespace-nowrap text-muted-foreground">{formatDateTime(run.created_at)}</TableCell>
                    <TableCell className="text-right tabular-nums">
                      {run.summary ? `${run.summary.features_with_drift} / ${run.summary.features_analysed}` : '—'}
                    </TableCell>
                    <TableCell>
                      {run.status === 'completed' ? <HealthBadge status={run.summary?.data_drift.status} /> : <MonitoringStatusBadge status={run.status} stage={run.progress_stage} />}
                    </TableCell>
                    <TableCell>{run.status === 'completed' ? <HealthBadge status={run.summary?.performance.status} /> : '—'}</TableCell>
                    <TableCell>{run.status === 'completed' ? <SeverityBadge severity={run.summary?.overall_severity} /> : '—'}</TableCell>
                    <TableCell className="pr-5 text-right">
                      <Button size="sm" variant="ghost" asChild>
                        <Link to={`/monitoring/runs/${run.id}`}>
                          <Eye aria-hidden />
                          Open
                        </Link>
                      </Button>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
          {page.pages > 1 && (
            <nav aria-label="History pages" className="mt-4 flex items-center justify-between text-sm">
              <span className="text-muted-foreground">
                Page {page.page} of {page.pages}
              </span>
              <div className="flex gap-2">
                <Button size="sm" variant="outline" disabled={page.page <= 1} onClick={() => onPageChange(page.page - 1)}>
                  <ChevronLeft aria-hidden />
                  Previous
                </Button>
                <Button size="sm" variant="outline" disabled={page.page >= page.pages} onClick={() => onPageChange(page.page + 1)}>
                  Next
                  <ChevronRight aria-hidden />
                </Button>
              </div>
            </nav>
          )}
        </>
      )}
    </SectionCard>
  )
}

export function RunComparisonPanel({ ids, onClear }: { ids: string[]; onClear: () => void }) {
  const comparison = useResource(ids.length >= 2 ? ids.join(',') : null, (signal) => monitoringApi.compare(ids, signal))
  return (
    <SectionCard
      title="Compare monitoring runs"
      description="PSI and severity per feature across runs, oldest first."
      actions={
        <Button size="sm" variant="ghost" onClick={onClear}>
          <X aria-hidden />
          Clear
        </Button>
      }
    >
      {ids.length < 2 ? (
        <p className="text-sm text-muted-foreground">Select at least two completed runs in the history below.</p>
      ) : comparison.error ? (
        <ErrorState error={comparison.error} onRetry={() => comparison.reload()} what="the comparison" />
      ) : !comparison.data ? (
        <LoadingRows rows={3} />
      ) : (
        <div className="space-y-3">
          <div className="-mx-5 overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead className="pl-5">Feature</TableHead>
                  {comparison.data.runs.map((run) => (
                    <TableHead key={run.id} className="text-right">
                      <Link to={`/monitoring/runs/${run.id}`} className="hover:underline">
                        {formatDateTime(run.created_at)}
                      </Link>
                      <span className="block text-xs font-normal text-muted-foreground">
                        {run.model_name} v{run.model_version} · {run.production_dataset_name}
                      </span>
                    </TableHead>
                  ))}
                </TableRow>
              </TableHeader>
              <TableBody>
                {comparison.data.features.map((feature) => (
                  <TableRow key={feature.name}>
                    <TableCell className="pl-5 font-mono text-xs">{feature.name}</TableCell>
                    {feature.values.map((value, index) => (
                      <TableCell key={index} className="text-right">
                        {value ? (
                          <span className="inline-flex items-center gap-2">
                            <span className="text-xs tabular-nums">PSI {formatScore(value.psi)}</span>
                            <SeverityBadge severity={value.severity} />
                          </span>
                        ) : (
                          <span className="text-xs text-muted-foreground">not analysed</span>
                        )}
                      </TableCell>
                    ))}
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
          {comparison.data.notes.map((note) => (
            <p key={note} className="text-xs text-muted-foreground">
              {note}
            </p>
          ))}
        </div>
      )}
    </SectionCard>
  )
}
