import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'

import type { Histogram, ValueCount } from '../api'
import { formatCompact, formatInteger, formatPct, formatStat } from '@/lib/format'

/**
 * Single-series column histogram of a numerical column's distribution.
 * Columns grow from one baseline, are capped at 24px, have 4px rounded data-ends and a
 * 2px gap. Every bin is focusable and carries its own tooltip (range + count).
 */
export function HistogramChart({ histogram, label }: { histogram: Histogram; label: string }) {
  const { counts, bin_edges: edges } = histogram
  const max = Math.max(1, ...counts)
  const total = counts.reduce((sum, count) => sum + count, 0)

  return (
    <figure className="space-y-1.5">
      <div
        role="list"
        aria-label={`Distribution of ${label}: ${counts.length} bins`}
        className="flex h-36 items-end gap-0.5 border-b border-border"
      >
        {counts.map((count, index) => {
          const share = total ? (count / total) * 100 : 0
          const range = `${formatStat(edges[index])} to ${formatStat(edges[index + 1])}`
          return (
            <Tooltip key={index}>
              <TooltipTrigger asChild>
                <div
                  role="listitem"
                  tabIndex={0}
                  aria-label={`${range}: ${formatInteger(count)} values (${formatPct(share)})`}
                  className="group flex h-full min-w-0 flex-1 cursor-default items-end justify-center outline-none"
                >
                  <div
                    className="w-full max-w-6 rounded-t-[4px] bg-[var(--viz-series-1)] transition-colors group-hover:bg-[var(--viz-series-1-hover)] group-focus-visible:ring-2 group-focus-visible:ring-ring"
                    style={{ height: count ? `max(2px, ${(count / max) * 100}%)` : 0 }}
                  />
                </div>
              </TooltipTrigger>
              <TooltipContent side="top">
                <p className="font-semibold tabular-nums">{formatInteger(count)} values</p>
                <p className="opacity-80">
                  {range} · {formatPct(share)}
                </p>
              </TooltipContent>
            </Tooltip>
          )
        })}
      </div>
      <figcaption className="flex justify-between text-xs tabular-nums text-muted-foreground">
        <span>{formatStat(edges[0])}</span>
        <span>Peak bin: {formatCompact(max)} values</span>
        <span>{formatStat(edges[edges.length - 1])}</span>
      </figcaption>
    </figure>
  )
}

/** Horizontal bars for value frequencies; the share is labelled at each bar's tip. */
export function ValueBars({
  values,
  otherCount,
  total,
  label,
}: {
  values: ValueCount[]
  otherCount?: number
  total: number
  label: string
}) {
  const rows = otherCount ? [...values, { value: 'All other values', count: otherCount, pct: (otherCount / total) * 100 }] : values
  const max = Math.max(1, ...rows.map((row) => row.count))

  return (
    <ul aria-label={label} className="space-y-2">
      {rows.map((row, index) => {
        const isOther = Boolean(otherCount) && index === rows.length - 1
        return (
          <li key={`${row.value}-${index}`} className="grid grid-cols-[minmax(0,9rem)_minmax(0,1fr)] items-center gap-3 text-sm">
            <span className={isOther ? 'truncate italic text-muted-foreground' : 'truncate font-mono text-xs'} title={row.value}>
              {row.value === '' ? '(empty string)' : row.value}
            </span>
            <Tooltip>
              <TooltipTrigger asChild>
                <div
                  tabIndex={0}
                  aria-label={`${row.value}: ${formatInteger(row.count)} (${formatPct(row.pct)})`}
                  className="group flex min-w-0 items-center gap-2 outline-none"
                >
                  <div className="h-3 min-w-0 flex-1">
                    <div
                      className={
                        isOther
                          ? 'h-full rounded-r-[4px] bg-muted-foreground/40'
                          : 'h-full rounded-r-[4px] bg-[var(--viz-series-1)] transition-colors group-hover:bg-[var(--viz-series-1-hover)] group-focus-visible:ring-2 group-focus-visible:ring-ring'
                      }
                      style={{ width: row.count ? `max(2px, ${(row.count / max) * 100}%)` : 0 }}
                    />
                  </div>
                  <span className="w-16 shrink-0 text-right text-xs tabular-nums text-muted-foreground">
                    {formatPct(row.pct)}
                  </span>
                </div>
              </TooltipTrigger>
              <TooltipContent side="top">
                <p className="font-semibold tabular-nums">{formatInteger(row.count)}</p>
                <p className="opacity-80">{row.value}</p>
              </TooltipContent>
            </Tooltip>
          </li>
        )
      })}
    </ul>
  )
}
