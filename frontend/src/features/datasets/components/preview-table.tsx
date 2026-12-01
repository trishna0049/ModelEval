import { ChevronLeft, ChevronRight, ChevronsLeft, ChevronsRight } from 'lucide-react'
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { cn } from '@/lib/utils'

import { datasetsApi, type DatasetLimits } from '../api'
import { formatInteger } from '@/lib/format'
import { useResource } from '@/lib/use-resource'
import { ErrorState, LoadingRows, SectionCard } from '@/components/common/feedback'

const TYPE_LABEL: Record<string, string> = {
  integer: 'int',
  float: 'float',
  boolean: 'bool',
  string: 'text',
  empty: 'empty',
}

/** Bounded preview: only one page of rows and one window of columns is ever requested. */
export function PreviewTable({
  datasetId,
  rowCount,
  columnCount,
  limits,
}: {
  datasetId: string
  rowCount: number
  columnCount: number
  limits: DatasetLimits
}) {
  const pageSizes = [10, 25, 50, 100].filter((size) => size <= limits.preview_max_rows)
  const [pageSize, setPageSize] = useState(Math.min(limits.preview_default_rows, limits.preview_max_rows))
  const [offset, setOffset] = useState(0)
  const [columnOffset, setColumnOffset] = useState(0)
  const [jump, setJump] = useState('')
  const columnWindow = limits.preview_max_columns

  const preview = useResource(`${datasetId}:${offset}:${pageSize}:${columnOffset}`, (signal) =>
    datasetsApi.preview(datasetId, { offset, limit: pageSize, columnOffset, columnLimit: columnWindow }, signal),
  )

  const lastOffset = Math.max(0, Math.floor((rowCount - 1) / pageSize) * pageSize)
  const data = preview.data
  // Describe the rows actually on screen (the previous page stays visible, dimmed, while
  // the next one loads), so the caption never disagrees with the table.
  const shownOffset = data?.offset ?? offset
  const firstRow = data && data.rows.length ? shownOffset + 1 : 0
  const lastRow = data ? shownOffset + data.rows.length : 0
  const shownColumnOffset = data?.column_offset ?? columnOffset

  const goToRow = () => {
    const row = Number.parseInt(jump.replace(/[^\d]/g, ''), 10)
    if (!Number.isFinite(row) || row < 1) return
    setOffset(Math.min(Math.floor((Math.min(row, rowCount) - 1) / pageSize) * pageSize, lastOffset))
  }

  return (
    <SectionCard
      title="Data preview"
      description={`Rows ${formatInteger(firstRow)}–${formatInteger(lastRow)} of ${formatInteger(rowCount)}${
        columnCount > columnWindow
          ? ` · columns ${formatInteger(shownColumnOffset + 1)}–${formatInteger(Math.min(shownColumnOffset + columnWindow, columnCount))} of ${formatInteger(columnCount)}`
          : ''
      }. Values are shown as stored; long cells are shortened.`}
      actions={
        columnCount > columnWindow && (
          <div className="flex gap-1">
            <Button
              size="sm"
              variant="outline"
              disabled={columnOffset === 0}
              onClick={() => setColumnOffset(Math.max(0, columnOffset - columnWindow))}
            >
              <ChevronLeft aria-hidden />
              Columns
            </Button>
            <Button
              size="sm"
              variant="outline"
              disabled={columnOffset + columnWindow >= columnCount}
              onClick={() => setColumnOffset(columnOffset + columnWindow)}
            >
              Columns
              <ChevronRight aria-hidden />
            </Button>
          </div>
        )
      }
    >
      {preview.error && !data ? (
        <ErrorState error={preview.error} onRetry={() => preview.reload()} what="the preview" />
      ) : !data ? (
        <LoadingRows rows={6} />
      ) : (
        <div
          className={cn(
            '-mx-5 max-h-[32rem] overflow-auto border-y transition-opacity',
            preview.loading && 'opacity-60',
          )}
        >
          <table className="w-full border-separate border-spacing-0 text-sm">
            <thead className="sticky top-0 z-10 bg-card">
              <tr>
                <th
                  scope="col"
                  className="sticky left-0 z-20 border-b bg-card px-3 py-2 text-right text-xs font-medium text-muted-foreground"
                >
                  #
                </th>
                {data.columns.map((column) => (
                  <th key={column.position} scope="col" className="border-b px-3 py-2 text-left align-bottom whitespace-nowrap">
                    <span className="block font-medium">{column.name}</span>
                    <span className="block text-xs font-normal text-muted-foreground">
                      {column.kind ? `${column.kind} · ${TYPE_LABEL[column.data_type ?? ''] ?? '—'}` : 'type pending'}
                    </span>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.rows.map((row, rowIndex) => (
                <tr key={data.offset + rowIndex} className="hover:bg-muted/40">
                  <th
                    scope="row"
                    className="sticky left-0 border-b bg-card px-3 py-1.5 text-right text-xs font-normal tabular-nums text-muted-foreground"
                  >
                    {formatInteger(data.offset + rowIndex + 1)}
                  </th>
                  {row.map((cell, cellIndex) => (
                    <td
                      key={cellIndex}
                      className={cn(
                        'max-w-64 truncate border-b px-3 py-1.5 whitespace-nowrap',
                        data.columns[cellIndex]?.kind === 'numerical' && 'text-right font-mono text-xs tabular-nums',
                      )}
                      title={cell ?? 'Missing value'}
                    >
                      {cell === null ? (
                        <span className="rounded bg-amber-500/10 px-1 text-xs text-amber-700 italic dark:text-amber-300">
                          missing
                        </span>
                      ) : (
                        cell
                      )}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <div className="mt-4 flex flex-wrap items-center justify-between gap-3 text-sm">
        <div className="flex items-center gap-2">
          <label htmlFor={`page-size-${datasetId}`} className="text-muted-foreground">
            Rows per page
          </label>
          <select
            id={`page-size-${datasetId}`}
            value={pageSize}
            onChange={(event) => {
              const size = Number(event.target.value)
              setPageSize(size)
              setOffset(Math.floor(offset / size) * size)
            }}
            className="h-8 rounded-lg border bg-background px-2 text-sm"
          >
            {pageSizes.map((size) => (
              <option key={size} value={size}>
                {size}
              </option>
            ))}
          </select>
        </div>
        <form
          className="flex items-center gap-2"
          onSubmit={(event) => {
            event.preventDefault()
            goToRow()
          }}
        >
          <label htmlFor={`jump-${datasetId}`} className="text-muted-foreground">
            Go to row
          </label>
          <Input
            id={`jump-${datasetId}`}
            inputMode="numeric"
            className="h-8 w-28"
            placeholder={`1–${formatInteger(rowCount)}`}
            value={jump}
            onChange={(event) => setJump(event.target.value)}
          />
          <Button size="sm" variant="outline" type="submit">
            Go
          </Button>
        </form>
        <nav aria-label="Preview pages" className="flex gap-1">
          <Button size="icon-sm" variant="outline" aria-label="First page" disabled={offset === 0} onClick={() => setOffset(0)}>
            <ChevronsLeft aria-hidden />
          </Button>
          <Button
            size="icon-sm"
            variant="outline"
            aria-label="Previous page"
            disabled={offset === 0}
            onClick={() => setOffset(Math.max(0, offset - pageSize))}
          >
            <ChevronLeft aria-hidden />
          </Button>
          <Button
            size="icon-sm"
            variant="outline"
            aria-label="Next page"
            disabled={offset >= lastOffset}
            onClick={() => setOffset(Math.min(lastOffset, offset + pageSize))}
          >
            <ChevronRight aria-hidden />
          </Button>
          <Button
            size="icon-sm"
            variant="outline"
            aria-label="Last page"
            disabled={offset >= lastOffset}
            onClick={() => setOffset(lastOffset)}
          >
            <ChevronsRight aria-hidden />
          </Button>
        </nav>
      </div>
    </SectionCard>
  )
}
