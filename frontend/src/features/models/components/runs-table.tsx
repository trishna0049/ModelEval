import { BookmarkPlus, ChevronLeft, ChevronRight, Eye, FlaskConical, Trash2 } from 'lucide-react'
import { Link } from 'react-router'

import { EmptyState } from '@/components/common/empty-state'
import { ErrorState, LoadingRows, SectionCard } from '@/components/common/feedback'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import type { ApiError } from '@/lib/api/client'
import { formatRelative } from '@/lib/format'

import {
  HEADLINE_METRICS,
  METRICS,
  formatMetric,
  modelsApi,
  type AlgorithmSpec,
  type ModelVersion,
  type RegisteredModel,
  type RunPage,
} from '../api'
import { ConfirmDialog } from './confirm-dialog'
import { RegisterDialog } from './register-dialog'
import { RunStatusBadge } from './run-status-badge'

export function RunsTable({
  page,
  loading,
  error,
  algorithms,
  models,
  selected,
  onToggle,
  onPageChange,
  onChanged,
  onRegistered,
  onRetry,
}: {
  page: RunPage | null
  loading: boolean
  error: ApiError | null
  algorithms: AlgorithmSpec[]
  models: RegisteredModel[]
  selected: Set<string>
  onToggle: (id: string, checked: boolean) => void
  onPageChange: (page: number) => void
  onChanged: () => void
  onRegistered: (version: ModelVersion) => void
  onRetry: () => void
}) {
  const algorithmName = (id: string) => algorithms.find((a) => a.id === id)?.name ?? id
  return (
    <SectionCard
      title="Training runs"
      description="Headline scores are on the held-out test split. Tick completed runs of the same task to compare them."
    >
      {error && !page ? (
        <ErrorState error={error} onRetry={onRetry} what="training runs" />
      ) : !page ? (
        <LoadingRows rows={4} />
      ) : page.total === 0 ? (
        <EmptyState icon={FlaskConical} title="No training runs yet" description="Configure and start a training run above." />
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
                  <TableHead>Algorithm</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead className="text-right">Test scores</TableHead>
                  <TableHead>Started</TableHead>
                  <TableHead className="pr-5 text-right">
                    <span className="sr-only">Actions</span>
                  </TableHead>
                </TableRow>
              </TableHeader>
              <TableBody className={loading ? 'opacity-60 transition-opacity' : undefined}>
                {page.items.map((run) => {
                  const headline = HEADLINE_METRICS[run.task_type]
                  return (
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
                        <Link to={`/models/runs/${run.id}`} className="block truncate font-medium hover:underline" title={run.name}>
                          {run.name}
                        </Link>
                        <span className="block truncate text-xs text-muted-foreground">
                          {run.dataset_name} · target {run.target_column} · {run.task_type}
                        </span>
                        {run.registered_as && (
                          <Badge variant="outline" className="mt-1">
                            {run.registered_as}
                          </Badge>
                        )}
                      </TableCell>
                      <TableCell className="whitespace-nowrap">{algorithmName(run.algorithm)}</TableCell>
                      <TableCell>
                        {run.status === 'failed' && run.error_message ? (
                          <Tooltip>
                            <TooltipTrigger asChild>
                              <span>
                                <RunStatusBadge status={run.status} />
                              </span>
                            </TooltipTrigger>
                            <TooltipContent className="max-w-sm">{run.error_message}</TooltipContent>
                          </Tooltip>
                        ) : (
                          <RunStatusBadge status={run.status} stage={run.progress_stage} />
                        )}
                      </TableCell>
                      <TableCell className="text-right whitespace-nowrap tabular-nums">
                        {run.test_metrics
                          ? headline.map((metric) => (
                              <span key={metric} className="ml-3 first:ml-0">
                                <span className="text-xs text-muted-foreground">{METRICS[metric].label} </span>
                                {formatMetric(metric, run.test_metrics?.[metric])}
                              </span>
                            ))
                          : '—'}
                      </TableCell>
                      <TableCell className="whitespace-nowrap text-muted-foreground">{formatRelative(run.created_at)}</TableCell>
                      <TableCell className="pr-5">
                        <div className="flex justify-end gap-1">
                          <Button size="sm" variant="ghost" asChild>
                            <Link to={`/models/runs/${run.id}`}>
                              <Eye aria-hidden />
                              View
                            </Link>
                          </Button>
                          {run.status === 'completed' && !run.registered_as && (
                            <RegisterDialog
                              run={run}
                              models={models}
                              onRegistered={onRegistered}
                              trigger={
                                <Button size="sm" variant="ghost">
                                  <BookmarkPlus aria-hidden />
                                  Register
                                </Button>
                              }
                            />
                          )}
                          {run.status !== 'running' && !run.registered_as && (
                            <ConfirmDialog
                              title={`Delete “${run.name}”?`}
                              description="The run’s metrics and its model artifact are removed permanently."
                              confirmLabel="Delete run"
                              onConfirm={async () => {
                                await modelsApi.deleteRun(run.id)
                                onChanged()
                              }}
                              trigger={
                                <Button size="icon-sm" variant="ghost" aria-label={`Delete ${run.name}`}>
                                  <Trash2 aria-hidden />
                                </Button>
                              }
                            />
                          )}
                        </div>
                      </TableCell>
                    </TableRow>
                  )
                })}
              </TableBody>
            </Table>
          </div>
          {page.pages > 1 && (
            <nav aria-label="Run pages" className="mt-4 flex items-center justify-between text-sm">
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
