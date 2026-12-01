import { useState } from 'react'

import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { formatPct } from '@/lib/format'
import { cn } from '@/lib/utils'

/** Legend for the two-series reference/production charts (identity never by colour alone). */
export function SeriesLegend({ className }: { className?: string }) {
  return (
    <div className={cn('flex flex-wrap items-center gap-4 text-xs text-muted-foreground', className)}>
      <span className="flex items-center gap-1.5">
        <span className="size-2.5 rounded-[2px] bg-[var(--viz-series-1)]" aria-hidden /> Reference
      </span>
      <span className="flex items-center gap-1.5">
        <span className="size-2.5 rounded-[2px] bg-[var(--viz-series-2)]" aria-hidden /> Production
      </span>
    </div>
  )
}

/**
 * Paired columns per bin: reference (slot 1) and production (slot 2), each capped at
 * 12px with a 2px gap, growing from one baseline. Every bin has a focusable tooltip.
 */
export function PairedColumns({
  labels,
  reference,
  production,
  label,
  height = 160,
}: {
  labels: string[]
  reference: number[]
  production: number[]
  label: string
  height?: number
}) {
  const max = Math.max(1e-9, ...reference, ...production)
  return (
    <figure className="space-y-2">
      <SeriesLegend />
      <div role="list" aria-label={label} className="flex items-end gap-1 border-b" style={{ height }}>
        {labels.map((bin, index) => (
          <Tooltip key={index}>
            <TooltipTrigger asChild>
              <div
                role="listitem"
                tabIndex={0}
                aria-label={`${bin}: reference ${formatPct(reference[index] * 100)}, production ${formatPct(production[index] * 100)}`}
                className="group flex h-full min-w-0 flex-1 items-end justify-center gap-0.5 outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                {[reference[index], production[index]].map((value, series) => (
                  <div
                    key={series}
                    className={cn(
                      'w-full max-w-3 rounded-t-[4px] transition-opacity group-hover:opacity-80',
                      series === 0 ? 'bg-[var(--viz-series-1)]' : 'bg-[var(--viz-series-2)]',
                    )}
                    style={{ height: value ? `max(2px, ${(value / max) * 100}%)` : 0 }}
                  />
                ))}
              </div>
            </TooltipTrigger>
            <TooltipContent side="top">
              <p className="font-medium">{bin}</p>
              <p className="tabular-nums">
                <span className="font-semibold">{formatPct(reference[index] * 100)}</span> reference ·{' '}
                <span className="font-semibold">{formatPct(production[index] * 100)}</span> production
              </p>
            </TooltipContent>
          </Tooltip>
        ))}
      </div>
      {labels.length > 0 && (
        <figcaption className="flex justify-between gap-4 text-xs text-muted-foreground">
          <span className="truncate">{labels[0]}</span>
          <span className="truncate">{labels[labels.length - 1]}</span>
        </figcaption>
      )}
    </figure>
  )
}

/** Paired horizontal bars per category, with both shares labelled. */
export function PairedBars({
  categories,
  reference,
  production,
  flags,
  label,
}: {
  categories: string[]
  reference: number[]
  production: number[]
  flags?: boolean[]
  label: string
}) {
  const max = Math.max(1e-9, ...reference, ...production)
  return (
    <figure className="space-y-3">
      <SeriesLegend />
      <ul aria-label={label} className="space-y-2.5">
        {categories.map((category, index) => (
          <li key={category} className="grid grid-cols-[minmax(0,9rem)_minmax(0,1fr)] items-center gap-3 text-sm">
            <span className="truncate font-mono text-xs" title={category}>
              {category}
              {flags?.[index] && <span className="ml-1.5 rounded bg-muted px-1 font-sans text-[10px] text-muted-foreground">new</span>}
            </span>
            <div className="space-y-0.5">
              {[reference[index], production[index]].map((value, series) => (
                <div key={series} className="flex items-center gap-2">
                  <div className="h-2.5 min-w-0 flex-1">
                    <div
                      className={cn('h-full rounded-r-[4px]', series === 0 ? 'bg-[var(--viz-series-1)]' : 'bg-[var(--viz-series-2)]')}
                      style={{ width: value ? `max(2px, ${(value / max) * 100}%)` : 0 }}
                    />
                  </div>
                  <span className="w-14 shrink-0 text-right text-[11px] tabular-nums text-muted-foreground">
                    {formatPct((value ?? 0) * 100, 1)}
                  </span>
                </div>
              ))}
            </div>
          </li>
        ))}
      </ul>
    </figure>
  )
}

/**
 * Sequential timeline: one 2px line over batches, a horizontal reference line (e.g. the
 * Page-Hinkley threshold), and markers at detections. A crosshair snaps to the nearest
 * batch and shows its value.
 */
export function Timeline({
  values,
  detections,
  threshold,
  label,
  valueLabel,
}: {
  values: (number | null)[]
  detections: number[]
  threshold?: number
  label: string
  valueLabel: string
}) {
  const [hover, setHover] = useState<number | null>(null)
  const width = 640
  const height = 150
  const pad = { left: 40, right: 12, top: 10, bottom: 22 }
  const finite = values.filter((v): v is number => v !== null && Number.isFinite(v))
  if (finite.length < 2) return <p className="text-sm text-muted-foreground">Not enough batches to plot.</p>
  const low = Math.min(...finite, threshold ?? Infinity, 0)
  const high = Math.max(...finite, threshold ?? -Infinity, 0)
  const span = high - low || 1
  const x = (i: number) => pad.left + (i / Math.max(1, values.length - 1)) * (width - pad.left - pad.right)
  const y = (v: number) => pad.top + (1 - (v - low) / span) * (height - pad.top - pad.bottom)
  const path = values
    .map((v, i) => (v === null || !Number.isFinite(v) ? null : `${x(i).toFixed(1)},${y(v).toFixed(1)}`))
    .filter(Boolean)
    .join(' L ')

  return (
    <figure className="space-y-1">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="h-auto w-full touch-none"
        role="img"
        aria-label={`${label}: ${values.length} batches, ${detections.length} detection(s)`}
        onPointerMove={(event) => {
          const rect = event.currentTarget.getBoundingClientRect()
          const px = ((event.clientX - rect.left) / rect.width) * width
          const index = Math.round(((px - pad.left) / (width - pad.left - pad.right)) * (values.length - 1))
          setHover(Math.max(0, Math.min(values.length - 1, index)))
        }}
        onPointerLeave={() => setHover(null)}
      >
        <line x1={pad.left} x2={width - pad.right} y1={y(0)} y2={y(0)} className="stroke-border" strokeWidth={1} />
        {threshold !== undefined && (
          <>
            <line x1={pad.left} x2={width - pad.right} y1={y(threshold)} y2={y(threshold)} className="stroke-muted-foreground/60" strokeWidth={1} />
            <text x={width - pad.right} y={y(threshold) - 4} textAnchor="end" className="fill-muted-foreground text-[10px]">
              threshold {threshold}
            </text>
          </>
        )}
        <text x={pad.left - 6} y={y(high) + 4} textAnchor="end" className="fill-muted-foreground text-[10px] tabular-nums">
          {high.toFixed(2)}
        </text>
        <text x={pad.left - 6} y={y(low) + 4} textAnchor="end" className="fill-muted-foreground text-[10px] tabular-nums">
          {low.toFixed(2)}
        </text>
        <text x={pad.left} y={height - 6} className="fill-muted-foreground text-[10px]">
          batch 0
        </text>
        <text x={width - pad.right} y={height - 6} textAnchor="end" className="fill-muted-foreground text-[10px]">
          batch {values.length - 1}
        </text>
        <path d={`M ${path}`} fill="none" stroke="var(--viz-series-1)" strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
        {detections.map((batch) => (
          <g key={batch}>
            <line x1={x(batch)} x2={x(batch)} y1={pad.top} y2={height - pad.bottom} stroke="var(--viz-series-2)" strokeWidth={1} />
            <circle cx={x(batch)} cy={pad.top + 4} r={4} fill="var(--viz-series-2)" stroke="var(--card)" strokeWidth={2} />
          </g>
        ))}
        {hover !== null && (
          <g>
            <line x1={x(hover)} x2={x(hover)} y1={pad.top} y2={height - pad.bottom} className="stroke-foreground/30" strokeWidth={1} />
            {values[hover] !== null && (
              <circle cx={x(hover)} cy={y(values[hover] as number)} r={4} fill="var(--viz-series-1)" stroke="var(--card)" strokeWidth={2} />
            )}
          </g>
        )}
      </svg>
      <figcaption className="flex justify-between text-xs text-muted-foreground">
        <span>{label}</span>
        <span className="tabular-nums">
          {hover !== null
            ? `Batch ${hover}: ${valueLabel} ${values[hover] === null ? '—' : (values[hover] as number).toFixed(3)}${detections.includes(hover) ? ' · detection' : ''}`
            : `${detections.length} detection(s) · hover for values`}
        </span>
      </figcaption>
    </figure>
  )
}
