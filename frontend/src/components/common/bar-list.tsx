import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { cn } from '@/lib/utils'

export interface BarItem {
  key: string
  label: string
  value: number | null
  display: string
  /** Visually emphasised (e.g. the best run). */
  highlight?: boolean
  detail?: string
}

/**
 * Single-series horizontal bars: one hue, square at the baseline, 4px rounded data-end,
 * value labelled at the tip. Each bar is focusable and has a tooltip. Bars start at
 * zero; negative values (e.g. R² below 0) draw no bar but keep their label.
 */
export function BarList({ items, label, emptyText = 'No values' }: { items: BarItem[]; label: string; emptyText?: string }) {
  const values = items.map((item) => item.value ?? 0)
  const max = Math.max(0, ...values)
  if (items.length === 0) return <p className="text-sm text-muted-foreground">{emptyText}</p>

  return (
    <ul aria-label={label} className="space-y-2.5">
      {items.map((item) => {
        const width = item.value !== null && item.value > 0 && max > 0 ? (item.value / max) * 100 : 0
        return (
          <li key={item.key} className="grid grid-cols-[minmax(0,12rem)_minmax(0,1fr)] items-center gap-3 text-sm">
            <span className={cn('truncate', item.highlight && 'font-semibold')} title={item.label}>
              {item.label}
            </span>
            <Tooltip>
              <TooltipTrigger asChild>
                <div
                  tabIndex={0}
                  aria-label={`${item.label}: ${item.display}`}
                  className="group flex min-w-0 items-center gap-2 outline-none"
                >
                  <div className="h-3.5 min-w-0 flex-1">
                    <div
                      className="h-full rounded-r-[4px] bg-[var(--viz-series-1)] transition-colors group-hover:bg-[var(--viz-series-1-hover)] group-focus-visible:ring-2 group-focus-visible:ring-ring"
                      style={{ width: width ? `max(2px, ${width}%)` : 0 }}
                    />
                  </div>
                  <span className={cn('w-20 shrink-0 text-right text-xs tabular-nums', item.highlight ? 'font-semibold' : 'text-muted-foreground')}>
                    {item.display}
                  </span>
                </div>
              </TooltipTrigger>
              <TooltipContent side="top">
                <p className="font-semibold tabular-nums">{item.display}</p>
                <p className="opacity-80">{item.label}</p>
                {item.detail && <p className="opacity-80">{item.detail}</p>}
              </TooltipContent>
            </Tooltip>
          </li>
        )
      })}
    </ul>
  )
}
