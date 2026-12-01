import { X } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router'

import { BarList } from '@/components/common/bar-list'
import { Callout, ErrorState, LoadingRows, SectionCard } from '@/components/common/feedback'
import { Button } from '@/components/ui/button'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { useResource } from '@/lib/use-resource'
import { cn } from '@/lib/utils'

import { METRICS, formatMetric, modelsApi, type AlgorithmSpec } from '../api'

type Split = 'validation' | 'test'

export function ComparisonPanel({
  runIds,
  algorithms,
  onClear,
}: {
  runIds: string[]
  algorithms: AlgorithmSpec[]
  onClear: () => void
}) {
  const comparison = useResource(runIds.length >= 2 ? runIds.join(',') : null, (signal) => modelsApi.compare(runIds, signal))
  const [split, setSplit] = useState<Split>('validation')
  const [metricChoice, setMetricChoice] = useState<string | null>(null)
  const data = comparison.data
  const metric = metricChoice && data?.metric_names.includes(metricChoice) ? metricChoice : (data?.metric_names.includes('f1') ? 'f1' : data?.metric_names.includes('rmse') ? 'rmse' : data?.metric_names[0]) ?? ''
  const lowerIsBetter = data?.lower_is_better.includes(metric) ?? false
  const algorithmName = (id: string) => algorithms.find((a) => a.id === id)?.name ?? id

  const values = data?.runs.map((run) => {
    const value = run.metrics[split]?.[metric]
    return typeof value === 'number' ? value : null
  })
  const defined = (values ?? []).filter((value): value is number => value !== null)
  const best = defined.length ? (lowerIsBetter ? Math.min(...defined) : Math.max(...defined)) : null

  return (
    <SectionCard
      title="Model comparison"
      description={`${runIds.length} runs selected. Pick models on validation scores; read test scores as the final, held-out estimate.`}
      actions={
        <Button size="sm" variant="ghost" onClick={onClear}>
          <X aria-hidden />
          Clear selection
        </Button>
      }
    >
      {runIds.length < 2 ? (
        <p className="text-sm text-muted-foreground">Select at least two completed runs of the same task in the table below.</p>
      ) : comparison.error ? (
        <ErrorState error={comparison.error} onRetry={() => comparison.reload()} what="the comparison" />
      ) : !data ? (
        <LoadingRows rows={3} />
      ) : (
        <div className="space-y-5">
          <div className="flex flex-wrap items-center gap-3">
            <label htmlFor="compare-metric" className="text-sm font-medium">
              Metric
            </label>
            <select
              id="compare-metric"
              className="h-8 rounded-lg border bg-background px-2 text-sm"
              value={metric}
              onChange={(event) => setMetricChoice(event.target.value)}
            >
              {data.metric_names.map((name) => (
                <option key={name} value={name}>
                  {METRICS[name]?.label ?? name}
                </option>
              ))}
            </select>
            <div role="radiogroup" aria-label="Split" className="flex rounded-lg border p-0.5">
              {(['validation', 'test'] as const).map((option) => (
                <button
                  key={option}
                  type="button"
                  role="radio"
                  aria-checked={split === option}
                  onClick={() => setSplit(option)}
                  className={cn('rounded-md px-2.5 py-1 text-xs capitalize', split === option ? 'bg-muted font-medium' : 'text-muted-foreground')}
                >
                  {option}
                </button>
              ))}
            </div>
            <span className="text-xs text-muted-foreground">{lowerIsBetter ? 'Lower is better.' : 'Higher is better.'}</span>
          </div>

          <figure className="space-y-2">
            <figcaption className="text-sm font-medium">
              {METRICS[metric]?.label ?? metric} on the {split} split
            </figcaption>
            <BarList
              label={`${METRICS[metric]?.label ?? metric} by run (${split})`}
              items={data.runs.map((run, index) => ({
                key: run.id,
                label: run.name,
                value: values?.[index] ?? null,
                display: formatMetric(metric, values?.[index]),
                highlight: values?.[index] !== null && values?.[index] === best,
                detail: algorithmName(run.algorithm),
              }))}
            />
          </figure>

          <div className="-mx-5 overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead className="pl-5">Metric</TableHead>
                  {data.runs.map((run) => (
                    <TableHead key={run.id} className="max-w-48 text-right">
                      <Link to={`/models/runs/${run.id}`} className="block truncate hover:underline" title={run.name}>
                        {run.name}
                      </Link>
                    </TableHead>
                  ))}
                </TableRow>
              </TableHeader>
              <TableBody>
                {data.metric_names.map((name) => (
                  <TableRow key={name}>
                    <TableCell className="pl-5">
                      {METRICS[name]?.label ?? name}
                      <span className="block text-xs text-muted-foreground">validation · test</span>
                    </TableCell>
                    {data.runs.map((run) => (
                      <TableCell key={run.id} className="text-right text-xs tabular-nums">
                        {formatMetric(name, run.metrics.validation?.[name])}
                        <span className="block font-medium">{formatMetric(name, run.metrics.test?.[name])}</span>
                      </TableCell>
                    ))}
                  </TableRow>
                ))}
                <TableRow>
                  <TableCell className="pl-5 text-muted-foreground">Setup</TableCell>
                  {data.runs.map((run) => (
                    <TableCell key={run.id} className="text-right text-xs text-muted-foreground">
                      {algorithmName(run.algorithm)}
                      <span className="block">
                        {run.feature_count} features · {run.split_strategy} · seed {run.random_seed}
                        {run.class_weighting === 'balanced' && ' · balanced'}
                      </span>
                    </TableCell>
                  ))}
                </TableRow>
              </TableBody>
            </Table>
          </div>
          {data.notes.map((note) => (
            <Callout key={note}>{note}</Callout>
          ))}
        </div>
      )}
    </SectionCard>
  )
}
