import { Search } from 'lucide-react'
import { useState, type KeyboardEvent } from 'react'

import { Input } from '@/components/ui/input'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { cn } from '@/lib/utils'

import type { ColumnProfile } from '../api'
import { formatInteger, formatPct, formatStat } from '@/lib/format'
import { HistogramChart, ValueBars } from './charts'
import { SectionCard } from '@/components/common/feedback'
import { ColumnKindBadge } from './status-badge'

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border px-3 py-2">
      <dt className="text-xs text-muted-foreground">{label}</dt>
      <dd className="mt-0.5 truncate text-sm font-medium tabular-nums" title={value}>
        {value}
      </dd>
    </div>
  )
}

function ColumnDetail({ column }: { column: ColumnProfile }) {
  const numeric = column.numeric
  const categorical = column.categorical
  return (
    <SectionCard
      title={
        <span className="flex flex-wrap items-center gap-2">
          <span className="font-mono">{column.name}</span>
          <ColumnKindBadge kind={column.kind} />
          <span className="text-sm font-normal text-muted-foreground">{column.data_type}</span>
        </span>
      }
      description={column.kind_reason}
    >
      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)]">
        <dl className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-2 xl:grid-cols-3">
          <Stat label="Values" value={formatInteger(column.count)} />
          <Stat label="Missing" value={`${formatInteger(column.missing_count)} (${formatPct(column.missing_pct)})`} />
          <Stat label="Unique" value={formatInteger(column.unique_count)} />
          {numeric && (
            <>
              <Stat label="Mean" value={formatStat(numeric.mean)} />
              <Stat label="Std. deviation" value={formatStat(numeric.std)} />
              <Stat label="Median" value={formatStat(numeric.median)} />
              <Stat label="Min" value={formatStat(numeric.min)} />
              <Stat label="Q1 (25%)" value={formatStat(numeric.q1)} />
              <Stat label="Q3 (75%)" value={formatStat(numeric.q3)} />
              <Stat label="Max" value={formatStat(numeric.max)} />
              <Stat label="Zeros" value={formatInteger(numeric.zero_count)} />
              <Stat label="Negative" value={formatInteger(numeric.negative_count)} />
            </>
          )}
          {column.outliers && (
            <Stat
              label="IQR outliers"
              value={
                column.outliers.applicable
                  ? `${formatInteger(column.outliers.count ?? 0)} (${formatPct(column.outliers.pct)})`
                  : 'Not applicable'
              }
            />
          )}
          {categorical && (
            <>
              <Stat label="Most frequent" value={categorical.mode ?? '—'} />
              <Stat
                label="Mode frequency"
                value={`${formatInteger(categorical.mode_count ?? 0)} (${formatPct(categorical.mode_pct)})`}
              />
            </>
          )}
        </dl>
        <div className="space-y-3">
          {column.histogram ? (
            <>
              <h3 className="text-sm font-medium">Distribution ({column.histogram.counts.length} equal-width bins)</h3>
              <HistogramChart histogram={column.histogram} label={column.name} />
            </>
          ) : categorical ? (
            <>
              <h3 className="text-sm font-medium">
                Frequency distribution
                {!categorical.top_values_exact && (
                  <span className="font-normal text-muted-foreground"> (approximate: very high cardinality)</span>
                )}
              </h3>
              <ValueBars
                values={categorical.top_values}
                otherCount={categorical.other_count}
                total={column.count}
                label={`Most frequent values of ${column.name}`}
              />
            </>
          ) : (
            <p className="text-sm text-muted-foreground">This column has no values to chart.</p>
          )}
          {column.outliers && !column.outliers.applicable && column.outliers.note && (
            <p className="text-xs text-muted-foreground">{column.outliers.note}</p>
          )}
        </div>
      </div>
    </SectionCard>
  )
}

export function ColumnStats({
  columns,
  totalColumns,
  loadingMore,
  onLoadMore,
}: {
  columns: ColumnProfile[]
  totalColumns: number
  loadingMore: boolean
  onLoadMore: () => void
}) {
  const [selected, setSelected] = useState(columns[0]?.name ?? null)
  const [query, setQuery] = useState('')
  const match = (column: ColumnProfile) => column.name.toLowerCase().includes(query.trim().toLowerCase())
  const numerical = columns.filter((column) => column.numeric && match(column))
  const categorical = columns.filter((column) => column.categorical && !column.numeric && match(column))
  const current = columns.find((column) => column.name === selected) ?? columns[0]

  const rowProps = (name: string) => ({
    onClick: () => setSelected(name),
    onKeyDown: (event: KeyboardEvent) => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault()
        setSelected(name)
      }
    },
    tabIndex: 0,
    'aria-selected': name === current?.name,
    className: cn('cursor-pointer outline-none focus-visible:bg-muted/60', name === current?.name && 'bg-muted'),
  })

  return (
    <div className="space-y-6">
      {current && <ColumnDetail column={current} />}

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="relative w-full max-w-xs">
          <Search className="pointer-events-none absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-muted-foreground" aria-hidden />
          <Input
            aria-label="Filter columns"
            placeholder="Filter columns…"
            className="h-9 pl-8"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
          />
        </div>
        <p className="text-sm text-muted-foreground">Select a row to see its distribution.</p>
      </div>

      <SectionCard title="Numerical statistics" description="Computed on non-missing, finite values. Std. deviation uses n − 1.">
        <div className="-mx-5 max-h-[28rem] overflow-auto [&_[data-slot=table-container]]:overflow-visible">
          <Table>
            <TableHeader className="sticky top-0 bg-card">
              <TableRow>
                <TableHead className="pl-5">Column</TableHead>
                <TableHead>Type</TableHead>
                <TableHead className="text-right">Mean</TableHead>
                <TableHead className="text-right">Std</TableHead>
                <TableHead className="text-right">Min</TableHead>
                <TableHead className="text-right">Q1</TableHead>
                <TableHead className="text-right">Median</TableHead>
                <TableHead className="text-right">Q3</TableHead>
                <TableHead className="text-right">Max</TableHead>
                <TableHead className="pr-5 text-right">Missing</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {numerical.map((column) => {
                const s = column.numeric!
                return (
                  <TableRow key={column.name} {...rowProps(column.name)}>
                    <TableCell className="pl-5 font-mono text-xs">{column.name}</TableCell>
                    <TableCell className="text-xs text-muted-foreground">
                      {column.data_type}
                      {column.kind === 'categorical' && ' (codes)'}
                    </TableCell>
                    {[s.mean, s.std, s.min, s.q1, s.median, s.q3, s.max].map((value, index) => (
                      <TableCell key={index} className="text-right font-mono text-xs tabular-nums">
                        {formatStat(value)}
                      </TableCell>
                    ))}
                    <TableCell className="pr-5 text-right tabular-nums">{formatPct(column.missing_pct)}</TableCell>
                  </TableRow>
                )
              })}
              {numerical.length === 0 && (
                <TableRow>
                  <TableCell colSpan={10} className="py-6 text-center text-muted-foreground">
                    No numerical columns{query && ' match the filter'}.
                  </TableCell>
                </TableRow>
              )}
            </TableBody>
          </Table>
        </div>
      </SectionCard>

      <SectionCard title="Categorical statistics" description="Text and boolean columns. Integer-coded categories appear above with their numeric summary.">
        <div className="-mx-5 max-h-[28rem] overflow-auto [&_[data-slot=table-container]]:overflow-visible">
          <Table>
            <TableHeader className="sticky top-0 bg-card">
              <TableRow>
                <TableHead className="pl-5">Column</TableHead>
                <TableHead>Type</TableHead>
                <TableHead className="text-right">Unique</TableHead>
                <TableHead>Most frequent</TableHead>
                <TableHead className="text-right">Frequency</TableHead>
                <TableHead className="pr-5 text-right">Missing</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {categorical.map((column) => {
                const s = column.categorical!
                return (
                  <TableRow key={column.name} {...rowProps(column.name)}>
                    <TableCell className="pl-5 font-mono text-xs">{column.name}</TableCell>
                    <TableCell className="text-xs text-muted-foreground">{column.data_type}</TableCell>
                    <TableCell className="text-right tabular-nums">{formatInteger(s.unique_count)}</TableCell>
                    <TableCell className="max-w-48 truncate font-mono text-xs" title={s.mode ?? ''}>
                      {s.mode ?? '—'}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">{formatPct(s.mode_pct)}</TableCell>
                    <TableCell className="pr-5 text-right tabular-nums">{formatPct(column.missing_pct)}</TableCell>
                  </TableRow>
                )
              })}
              {categorical.length === 0 && (
                <TableRow>
                  <TableCell colSpan={6} className="py-6 text-center text-muted-foreground">
                    No text or boolean columns{query && ' match the filter'}.
                  </TableCell>
                </TableRow>
              )}
            </TableBody>
          </Table>
        </div>
      </SectionCard>

      {totalColumns > columns.length && (
        <div className="flex items-center justify-center gap-3 text-sm">
          <span className="text-muted-foreground">
            Showing {formatInteger(columns.length)} of {formatInteger(totalColumns)} columns
          </span>
          <button
            type="button"
            className="font-medium underline-offset-4 hover:underline disabled:opacity-50"
            disabled={loadingMore}
            onClick={onLoadMore}
          >
            {loadingMore ? 'Loading…' : 'Load more columns'}
          </button>
        </div>
      )}
    </div>
  )
}
