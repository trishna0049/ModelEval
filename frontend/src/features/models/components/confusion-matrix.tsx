import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { formatInteger, formatPct } from '@/lib/format'

/**
 * Confusion matrix as a sequential heatmap (one hue, darker = larger share of the
 * actual class). Every cell prints its count, so colour is never the only channel.
 */
export function ConfusionMatrix({ matrix, labels, split }: { matrix: number[][]; labels: string[]; split: string }) {
  const rowTotals = matrix.map((row) => row.reduce((sum, value) => sum + value, 0))
  return (
    <div className="overflow-x-auto">
      <table className="border-separate border-spacing-0.5 text-sm" aria-label={`Confusion matrix (${split} split)`}>
        <thead>
          <tr>
            <th className="p-1" />
            <th colSpan={labels.length} className="pb-1 text-center text-xs font-medium text-muted-foreground">
              Predicted
            </th>
          </tr>
          <tr>
            <th className="pr-2 text-right text-xs font-medium text-muted-foreground">Actual</th>
            {labels.map((label) => (
              <th key={label} scope="col" className="min-w-20 px-2 pb-1 text-center font-mono text-xs font-medium">
                {label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={labels[i]}>
              <th scope="row" className="pr-2 text-right font-mono text-xs font-medium">
                {labels[i]}
              </th>
              {row.map((count, j) => {
                const share = rowTotals[i] ? count / rowTotals[i] : 0
                const strong = share > 0.55
                return (
                  <Tooltip key={j}>
                    <TooltipTrigger asChild>
                      <td
                        tabIndex={0}
                        aria-label={`Actual ${labels[i]}, predicted ${labels[j]}: ${count}`}
                        className="relative h-14 rounded-[4px] px-3 text-center outline-none focus-visible:ring-2 focus-visible:ring-ring"
                      >
                        <span
                          aria-hidden
                          className="absolute inset-0 rounded-[4px] bg-[var(--viz-series-1)]"
                          style={{ opacity: 0.08 + share * 0.92 }}
                        />
                        <span className={`relative font-semibold tabular-nums ${strong ? 'text-white' : 'text-foreground'}`}>
                          {formatInteger(count)}
                        </span>
                        <span className={`relative block text-[10px] tabular-nums ${strong ? 'text-white/85' : 'text-muted-foreground'}`}>
                          {formatPct(share * 100, 1)}
                        </span>
                      </td>
                    </TooltipTrigger>
                    <TooltipContent>
                      <p className="font-semibold tabular-nums">{formatInteger(count)} rows</p>
                      <p className="opacity-80">
                        Actual {labels[i]} → predicted {labels[j]} ({formatPct(share * 100, 1)} of actual {labels[i]})
                      </p>
                    </TooltipContent>
                  </Tooltip>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
