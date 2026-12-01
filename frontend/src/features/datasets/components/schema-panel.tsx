import { CircleCheck, Fingerprint, LoaderCircle, Lightbulb, Search, TriangleAlert } from 'lucide-react'
import { useMemo, useState } from 'react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { Input } from '@/components/ui/input'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { ApiError } from '@/lib/api/client'
import { cn } from '@/lib/utils'

import { datasetsApi, type ColumnKind, type ColumnSelection, type DatasetSchema } from '../api'
import { formatInteger, formatPct } from '@/lib/format'
import { Callout, SectionCard, StatTile } from '@/components/common/feedback'
import { ColumnKindBadge } from './status-badge'

type KindFilter = 'all' | ColumnKind

const CONFIDENCE_CLASS = {
  high: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300',
  medium: 'border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-300',
  low: 'text-muted-foreground',
} as const

export function SchemaPanel({
  schema,
  onSaved,
}: {
  schema: DatasetSchema
  onSaved: (selection: ColumnSelection) => void
}) {
  const counts = useMemo(() => {
    const result = { numerical: 0, categorical: 0, empty: 0, integer: 0, float: 0 }
    for (const column of schema.columns) {
      result[column.kind] += 1
      if (column.kind !== 'numerical') continue
      if (column.data_type === 'integer') result.integer += 1
      if (column.data_type === 'float') result.float += 1
    }
    return result
  }, [schema.columns])

  return (
    <div className="space-y-6">
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatTile label="Numerical columns" value={counts.numerical} detail={`${counts.integer} integer · ${counts.float} float typed`} />
        <StatTile label="Categorical columns" value={counts.categorical} detail="Text, booleans and low-cardinality integer codes" />
        <StatTile
          label="Potential identifiers"
          value={schema.identifier_columns.length}
          detail={schema.identifier_columns.length ? schema.identifier_columns.join(', ') : 'None detected'}
        />
        <StatTile
          label="Target suggestions"
          value={schema.target_suggestions.length}
          detail={schema.target_suggestions[0] ? `Top: ${schema.target_suggestions[0].column}` : 'None detected'}
        />
      </div>
      {/* Reset the editor whenever the saved selection changes. */}
      <SelectionEditor key={JSON.stringify(schema.selection)} schema={schema} onSaved={onSaved} />
    </div>
  )
}

function SelectionEditor({ schema, onSaved }: { schema: DatasetSchema; onSaved: (selection: ColumnSelection) => void }) {
  const saved = schema.selection
  const hasSaved = saved.feature_columns !== null
  const [target, setTarget] = useState<string | null>(saved.target_column)
  const [features, setFeatures] = useState<Set<string>>(
    () => new Set(hasSaved ? saved.feature_columns : schema.recommended_feature_columns),
  )
  const [query, setQuery] = useState('')
  const [kindFilter, setKindFilter] = useState<KindFilter>('all')
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [justSaved, setJustSaved] = useState(false)

  const byName = useMemo(() => new Map(schema.columns.map((column) => [column.name, column])), [schema.columns])
  const effectiveFeatures = [...features].filter((name) => name !== target)
  const dirty =
    target !== saved.target_column ||
    !hasSaved ||
    effectiveFeatures.length !== saved.feature_columns?.length ||
    effectiveFeatures.some((name) => !saved.feature_columns?.includes(name))

  const visible = schema.columns.filter(
    (column) =>
      (kindFilter === 'all' || column.kind === kindFilter) &&
      column.name.toLowerCase().includes(query.trim().toLowerCase()),
  )
  const identifiersSelected = effectiveFeatures.filter((name) => byName.get(name)?.is_identifier_candidate)
  const suggestedInFeatures = schema.target_suggestions
    .map((suggestion) => suggestion.column)
    .filter((name) => effectiveFeatures.includes(name))
  const targetColumn = target ? byName.get(target) : undefined
  const topSuggestion = schema.target_suggestions[0]

  const chooseTarget = (name: string | null) => {
    setTarget(name)
    setJustSaved(false)
  }
  const toggle = (name: string, checked: boolean) => {
    setFeatures((current) => {
      const next = new Set(current)
      if (checked) next.add(name)
      else next.delete(name)
      return next
    })
    setJustSaved(false)
  }
  const setVisible = (checked: boolean) => {
    setFeatures((current) => {
      const next = new Set(current)
      for (const column of visible) {
        if (column.name === target) continue
        if (checked) next.add(column.name)
        else next.delete(column.name)
      }
      return next
    })
  }

  const save = async () => {
    setSaving(true)
    setError(null)
    try {
      const result = await datasetsApi.saveSelection(schema.dataset_id, {
        target_column: target,
        feature_columns: effectiveFeatures,
      })
      setJustSaved(true)
      onSaved(result)
    } catch (cause) {
      setError(cause instanceof ApiError ? cause.message : 'The selection could not be saved.')
    } finally {
      setSaving(false)
    }
  }

  return (
    <SectionCard
      title="Schema, target and features"
      description="Inferred types are shown for every column. Nothing is selected for you: confirm a target (optional) and the feature columns, then save."
    >
      <div className="space-y-5">
        {topSuggestion ? (
          <Callout
            icon={Lightbulb}
            title={
              <span className="flex flex-wrap items-center gap-2">
                Suggested target: <span className="font-mono">{topSuggestion.column}</span>
                <Badge variant="outline" className={CONFIDENCE_CLASS[topSuggestion.confidence]}>
                  {topSuggestion.confidence} confidence
                </Badge>
                <span className="text-xs font-normal text-muted-foreground">(suggestion only, not selected)</span>
              </span>
            }
            action={
              target !== topSuggestion.column && (
                <Button size="sm" variant="outline" onClick={() => chooseTarget(topSuggestion.column)}>
                  Use as target
                </Button>
              )
            }
          >
            <ul className="mt-1 list-disc space-y-0.5 pl-4">
              {topSuggestion.reasons.map((reason) => (
                <li key={reason}>{reason}</li>
              ))}
            </ul>
            {schema.target_suggestions.length > 1 && (
              <p className="mt-2">
                Other candidates:{' '}
                {schema.target_suggestions.slice(1).map((suggestion, index) => (
                  <span key={suggestion.column}>
                    {index > 0 && ', '}
                    <button
                      type="button"
                      className="font-mono underline-offset-2 hover:underline"
                      onClick={() => chooseTarget(suggestion.column)}
                    >
                      {suggestion.column}
                    </button>{' '}
                    ({suggestion.confidence})
                  </span>
                ))}
              </p>
            )}
          </Callout>
        ) : (
          <Callout title="No likely target column detected">
            Pick a target below if this dataset is for supervised learning, or leave it empty.
          </Callout>
        )}

        <div className="grid gap-4 lg:grid-cols-[minmax(0,20rem)_minmax(0,1fr)] lg:items-end">
          <div className="space-y-1.5">
            <label htmlFor="target-column" className="text-sm font-medium">
              Target column
            </label>
            <select
              id="target-column"
              value={target ?? ''}
              onChange={(event) => chooseTarget(event.target.value || null)}
              className="h-9 w-full rounded-lg border bg-background px-2.5 text-sm"
            >
              <option value="">No target (not selected)</option>
              {schema.columns
                .filter((column) => column.kind !== 'empty')
                .map((column) => (
                  <option key={column.name} value={column.name}>
                    {column.name} · {column.kind}
                    {schema.target_suggestions.some((s) => s.column === column.name) ? ' · suggested' : ''}
                  </option>
                ))}
            </select>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative min-w-48 flex-1">
              <Search className="pointer-events-none absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-muted-foreground" aria-hidden />
              <Input
                aria-label="Filter columns by name"
                placeholder="Filter columns…"
                className="h-9 pl-8"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
              />
            </div>
            <div role="group" aria-label="Filter by kind" className="flex rounded-lg border p-0.5">
              {(['all', 'numerical', 'categorical', 'empty'] as const).map((kind) => (
                <button
                  key={kind}
                  type="button"
                  aria-pressed={kindFilter === kind}
                  onClick={() => setKindFilter(kind)}
                  className={cn(
                    'rounded-md px-2.5 py-1 text-xs capitalize',
                    kindFilter === kind ? 'bg-muted font-medium' : 'text-muted-foreground hover:text-foreground',
                  )}
                >
                  {kind}
                </button>
              ))}
            </div>
          </div>
        </div>

        {targetColumn && (targetColumn.is_identifier_candidate || targetColumn.is_constant || targetColumn.kind === 'numerical') && (
          <Callout tone="warning" title={`Check the target “${targetColumn.name}”`}>
            {targetColumn.is_identifier_candidate
              ? 'This column looks like an identifier, which is rarely a meaningful target.'
              : targetColumn.is_constant
                ? 'This column holds a single value, so there is nothing to predict.'
                : 'This is a continuous numerical column, which implies a regression task.'}
          </Callout>
        )}
        {identifiersSelected.length > 0 && (
          <Callout tone="warning" title="Identifier-like columns selected as features">
            {identifiersSelected.join(', ')} look like identifiers; they usually leak row identity rather than signal.
          </Callout>
        )}
        {target === null && suggestedInFeatures.length > 0 && (
          <Callout title="Suggested target included as a feature">
            {suggestedInFeatures.join(', ')} {suggestedInFeatures.length === 1 ? 'is' : 'are'} suggested as a target but
            currently selected as {suggestedInFeatures.length === 1 ? 'a feature' : 'features'}. Choose a target above,
            or untick {suggestedInFeatures.length === 1 ? 'it' : 'them'}, if that is not what you intend.
          </Callout>
        )}

        <div className="-mx-5 max-h-[30rem] overflow-auto [&_[data-slot=table-container]]:overflow-visible border-y">
          <Table>
            <TableHeader className="sticky top-0 z-10 bg-card">
              <TableRow>
                <TableHead className="w-10 pl-5">
                  <Checkbox
                    aria-label="Select all visible columns as features"
                    checked={
                      visible.length > 0 && visible.every((c) => c.name === target || features.has(c.name))
                        ? true
                        : visible.some((c) => features.has(c.name) && c.name !== target)
                          ? 'indeterminate'
                          : false
                    }
                    onCheckedChange={(checked) => setVisible(checked === true)}
                  />
                </TableHead>
                <TableHead>Column</TableHead>
                <TableHead>Kind</TableHead>
                <TableHead>Type</TableHead>
                <TableHead className="text-right">Missing</TableHead>
                <TableHead className="text-right">Unique</TableHead>
                <TableHead className="pr-5">Notes</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {visible.map((column) => {
                const isTarget = column.name === target
                return (
                  <TableRow key={column.name} data-state={isTarget ? 'selected' : undefined}>
                    <TableCell className="pl-5">
                      <Checkbox
                        aria-label={`Use ${column.name} as a feature`}
                        disabled={isTarget}
                        checked={!isTarget && features.has(column.name)}
                        onCheckedChange={(checked) => toggle(column.name, checked === true)}
                      />
                    </TableCell>
                    <TableCell className="max-w-56">
                      <span className="block truncate font-mono text-xs font-medium" title={column.name}>
                        {column.name}
                      </span>
                      {isTarget && <span className="text-xs text-muted-foreground">Target (excluded from features)</span>}
                    </TableCell>
                    <TableCell>
                      <Tooltip>
                        <TooltipTrigger asChild>
                          <span>
                            <ColumnKindBadge kind={column.kind} />
                          </span>
                        </TooltipTrigger>
                        <TooltipContent className="max-w-xs">{column.kind_reason}</TooltipContent>
                      </Tooltip>
                    </TableCell>
                    <TableCell className="text-muted-foreground">{column.data_type}</TableCell>
                    <TableCell className="text-right tabular-nums">
                      {column.missing_count ? (
                        <>
                          {formatInteger(column.missing_count)}{' '}
                          <span className="text-muted-foreground">({formatPct(column.missing_pct)})</span>
                        </>
                      ) : (
                        <span className="text-muted-foreground">0</span>
                      )}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">{formatInteger(column.unique_count)}</TableCell>
                    <TableCell className="pr-5">
                      <div className="flex flex-wrap gap-1">
                        {column.is_identifier_candidate && (
                          <Tooltip>
                            <TooltipTrigger asChild>
                              <Badge variant="outline" className="gap-1">
                                <Fingerprint aria-hidden />
                                Identifier?
                              </Badge>
                            </TooltipTrigger>
                            <TooltipContent className="max-w-xs">{column.identifier_reason}</TooltipContent>
                          </Tooltip>
                        )}
                        {column.is_constant && <Badge variant="outline">Constant</Badge>}
                        {schema.target_suggestions.some((s) => s.column === column.name) && (
                          <Badge variant="outline" className="gap-1">
                            <Lightbulb aria-hidden />
                            Target candidate
                          </Badge>
                        )}
                      </div>
                    </TableCell>
                  </TableRow>
                )
              })}
              {visible.length === 0 && (
                <TableRow>
                  <TableCell colSpan={7} className="py-8 text-center text-muted-foreground">
                    No columns match the filter.
                  </TableCell>
                </TableRow>
              )}
            </TableBody>
          </Table>
        </div>

        {error && (
          <Callout tone="error" title="Selection not saved">
            {error}
          </Callout>
        )}

        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="space-y-0.5 text-sm">
            <p>
              <span className="font-medium">{formatInteger(effectiveFeatures.length)}</span> feature
              {effectiveFeatures.length === 1 ? '' : 's'} · target{' '}
              <span className="font-medium">{target ?? 'none'}</span>
            </p>
            <p className="flex items-center gap-1.5 text-xs text-muted-foreground">
              {justSaved && !dirty ? (
                <>
                  <CircleCheck className="size-3.5 text-emerald-600" aria-hidden /> Selection saved.
                </>
              ) : !hasSaved ? (
                <>
                  <TriangleAlert className="size-3.5" aria-hidden /> Not saved yet: features are pre-filled from the
                  recommendation (identifiers, empty and constant columns excluded).
                </>
              ) : dirty ? (
                'Unsaved changes.'
              ) : (
                `Saved selection: ${saved.target_column ? `target ${saved.target_column}, ` : ''}${saved.feature_columns?.length ?? 0} features.`
              )}
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <Button
              variant="ghost"
              size="sm"
              onClick={() => {
                setFeatures(new Set(schema.recommended_feature_columns))
                setJustSaved(false)
              }}
            >
              Use recommended features
            </Button>
            {hasSaved && dirty && (
              <Button
                variant="outline"
                size="sm"
                onClick={() => {
                  setTarget(saved.target_column)
                  setFeatures(new Set(saved.feature_columns))
                }}
              >
                Discard changes
              </Button>
            )}
            <Button size="sm" disabled={saving || !dirty || effectiveFeatures.length === 0} onClick={() => void save()}>
              {saving && <LoaderCircle className="animate-spin" aria-hidden />}
              Save selection
            </Button>
          </div>
        </div>
        {effectiveFeatures.length === 0 && (
          <p className="text-right text-xs text-muted-foreground">Select at least one feature column to save.</p>
        )}
      </div>
    </SectionCard>
  )
}
