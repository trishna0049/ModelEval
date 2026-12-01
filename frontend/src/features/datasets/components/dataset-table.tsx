import { ChevronLeft, ChevronRight, Database, Eye, Trash2 } from 'lucide-react'
import { Link } from 'react-router'

import { EmptyState } from '@/components/common/empty-state'
import { Button } from '@/components/ui/button'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import type { ApiError } from '@/lib/api/client'

import type { DatasetPage } from '../api'
import { formatBytes, formatDateTime, formatInteger, formatRelative } from '@/lib/format'
import { DeleteDatasetDialog } from './delete-dataset-dialog'
import { ErrorState, LoadingRows, SectionCard } from '@/components/common/feedback'
import { DatasetStatusBadge } from './status-badge'

export function DatasetTable({
  page,
  loading,
  error,
  onPageChange,
  onChanged,
  onRetry,
}: {
  page: DatasetPage | null
  loading: boolean
  error: ApiError | null
  onPageChange: (page: number) => void
  onChanged: () => void
  onRetry: () => void
}) {
  return (
    <SectionCard
      title="Upload history"
      description={page ? `${formatInteger(page.total)} dataset${page.total === 1 ? '' : 's'}, newest first` : undefined}
    >
      {error && !page ? (
        <ErrorState error={error} onRetry={onRetry} what="datasets" />
      ) : !page && loading ? (
        <LoadingRows rows={5} />
      ) : page && page.total === 0 ? (
        <EmptyState
          icon={Database}
          title="No datasets yet"
          description="Upload a CSV file above. It will be validated, stored unchanged and profiled automatically."
        />
      ) : page ? (
        <>
          <div className="-mx-5 overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead className="pl-5">Dataset</TableHead>
                  <TableHead>Uploaded</TableHead>
                  <TableHead className="text-right">Rows</TableHead>
                  <TableHead className="text-right">Columns</TableHead>
                  <TableHead className="text-right">Size</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead className="pr-5 text-right">
                    <span className="sr-only">Actions</span>
                  </TableHead>
                </TableRow>
              </TableHeader>
              <TableBody className={loading ? 'opacity-60 transition-opacity' : undefined}>
                {page.items.map((dataset) => (
                  <TableRow key={dataset.id}>
                    <TableCell className="max-w-72 pl-5">
                      <Link
                        to={`/datasets/${dataset.id}`}
                        className="block truncate font-medium hover:underline"
                        title={dataset.original_filename}
                      >
                        {dataset.name}
                      </Link>
                      <span className="block truncate text-xs text-muted-foreground">
                        {dataset.original_filename}
                        {dataset.target_column && ` · target: ${dataset.target_column}`}
                      </span>
                    </TableCell>
                    <TableCell className="whitespace-nowrap">
                      <Tooltip>
                        <TooltipTrigger asChild>
                          <span>{formatRelative(dataset.created_at)}</span>
                        </TooltipTrigger>
                        <TooltipContent>{formatDateTime(dataset.created_at)}</TooltipContent>
                      </Tooltip>
                    </TableCell>
                    <TableCell className="text-right tabular-nums">{formatInteger(dataset.row_count)}</TableCell>
                    <TableCell className="text-right tabular-nums">{formatInteger(dataset.column_count)}</TableCell>
                    <TableCell className="text-right whitespace-nowrap tabular-nums">
                      {formatBytes(dataset.file_size_bytes)}
                    </TableCell>
                    <TableCell>
                      {dataset.status === 'failed' && dataset.error_message ? (
                        <Tooltip>
                          <TooltipTrigger asChild>
                            <span>
                              <DatasetStatusBadge status={dataset.status} />
                            </span>
                          </TooltipTrigger>
                          <TooltipContent className="max-w-xs">{dataset.error_message}</TooltipContent>
                        </Tooltip>
                      ) : (
                        <DatasetStatusBadge status={dataset.status} />
                      )}
                    </TableCell>
                    <TableCell className="pr-5">
                      <div className="flex justify-end gap-1">
                        <Button size="sm" variant="ghost" asChild>
                          <Link to={`/datasets/${dataset.id}`}>
                            <Eye aria-hidden />
                            View
                          </Link>
                        </Button>
                        <DeleteDatasetDialog
                          dataset={dataset}
                          onDeleted={onChanged}
                          trigger={
                            <Button size="icon-sm" variant="ghost" aria-label={`Delete ${dataset.name}`}>
                              <Trash2 aria-hidden />
                            </Button>
                          }
                        />
                      </div>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
          {page.pages > 1 && (
            <nav aria-label="Dataset pages" className="mt-4 flex items-center justify-between gap-2 text-sm">
              <span className="text-muted-foreground">
                Page {page.page} of {page.pages}
              </span>
              <div className="flex gap-2">
                <Button
                  size="sm"
                  variant="outline"
                  disabled={page.page <= 1 || loading}
                  onClick={() => onPageChange(page.page - 1)}
                >
                  <ChevronLeft aria-hidden />
                  Previous
                </Button>
                <Button
                  size="sm"
                  variant="outline"
                  disabled={page.page >= page.pages || loading}
                  onClick={() => onPageChange(page.page + 1)}
                >
                  Next
                  <ChevronRight aria-hidden />
                </Button>
              </div>
            </nav>
          )}
        </>
      ) : null}
    </SectionCard>
  )
}
