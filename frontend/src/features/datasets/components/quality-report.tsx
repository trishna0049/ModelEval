import { CircleCheck, Copy, Info, Rows3, ScanLine, TriangleAlert } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'

import type { DatasetProfile } from '../api'
import { formatCompact, formatInteger, formatPct, formatStat } from '@/lib/format'
import { ValueBars } from './charts'
import { Callout, SectionCard, StatTile } from '@/components/common/feedback'

export function QualityReport({
  profile,
  focusTarget,
  targetIsSaved,
}: {
  profile: DatasetProfile
  /** The saved target, or otherwise the top suggestion (clearly labelled as such). */
  focusTarget: string | null
  targetIsSaved: boolean
}) {
  const { summary, duplicates } = profile
  const missingColumns = profile.columns
    .filter((column) => column.missing_count > 0)
    .sort((a, b) => b.missing_count - a.missing_count)
  const numerical = profile.columns.filter((column) => column.kind === 'numerical')
  const targetProfile = focusTarget ? profile.columns.find((column) => column.name === focusTarget) : undefined
  const truncated = profile.total_columns > profile.columns.length

  return (
    <div className="space-y-6">
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatTile
          label="Dimensions"
          icon={Rows3}
          value={`${formatCompact(summary.total_rows)} × ${formatInteger(summary.total_columns)}`}
          detail={`${summary.numerical_columns} numerical · ${summary.categorical_columns} categorical${
            summary.empty_columns ? ` · ${summary.empty_columns} empty` : ''
          }`}
        />
        <StatTile
          label="Missing cells"
          icon={ScanLine}
          value={formatInteger(summary.missing_cells)}
          detail={`${formatPct(summary.missing_cells_pct)} of cells · ${summary.columns_with_missing} column(s) affected`}
        />
        <StatTile
          label="Duplicate rows"
          icon={Copy}
          value={formatInteger(duplicates.count)}
          detail={`${formatPct(duplicates.pct)} of ${formatInteger(duplicates.rows_checked)} rows checked`}
        />
        <StatTile
          label="IQR outlier values"
          icon={TriangleAlert}
          value={formatInteger(summary.outlier_values)}
          detail={`In ${summary.columns_with_outliers} of ${summary.numerical_columns} numerical column(s)`}
        />
      </div>

      {summary.is_sample && (
        <Callout tone="warning" title="Statistics are based on a sample">
          Column statistics cover the first {formatInteger(summary.profiled_rows)} of {formatInteger(summary.total_rows)}{' '}
          rows (profiling cell limit). Row and column counts are exact.
        </Callout>
      )}

      <SectionCard title="Findings" description="Data-quality observations. Nothing has been changed in the data.">
        {profile.alerts.length === 0 ? (
          <Callout tone="success" icon={CircleCheck} title="No data-quality issues detected" />
        ) : (
          <ul className="space-y-2">
            {profile.alerts.map((alert) => (
              <li key={alert.code}>
                <Callout tone={alert.severity === 'warning' ? 'warning' : 'info'} title={alert.message}>
                  {alert.columns.length > 0 && (
                    <span className="font-mono text-xs">
                      {alert.columns.slice(0, 12).join(', ')}
                      {alert.columns.length > 12 && ` … and ${alert.columns.length - 12} more`}
                    </span>
                  )}
                </Callout>
              </li>
            ))}
          </ul>
        )}
      </SectionCard>

      <div className="grid gap-6 xl:grid-cols-2">
        <SectionCard title="Missing values" description="Empty cells and tokens such as NA, null, N/A, NaN or None.">
          {missingColumns.length === 0 ? (
            <Callout tone="success" icon={CircleCheck} title="No missing values">
              Every profiled cell has a value.
            </Callout>
          ) : (
            <div className="-mx-5 max-h-80 overflow-auto [&_[data-slot=table-container]]:overflow-visible">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead className="pl-5">Column</TableHead>
                    <TableHead className="text-right">Missing</TableHead>
                    <TableHead className="pr-5 text-right">Share</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {missingColumns.map((column) => (
                    <TableRow key={column.name}>
                      <TableCell className="pl-5 font-mono text-xs">{column.name}</TableCell>
                      <TableCell className="text-right tabular-nums">{formatInteger(column.missing_count)}</TableCell>
                      <TableCell className="pr-5 text-right tabular-nums">{formatPct(column.missing_pct)}</TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
          )}
        </SectionCard>

        <SectionCard title="Duplicate rows" description="Rows identical to an earlier row across every column.">
          {duplicates.count === 0 ? (
            <Callout tone="success" icon={CircleCheck} title="No duplicate rows">
              Checked {formatInteger(duplicates.rows_checked)} rows.
            </Callout>
          ) : (
            <div className="space-y-3 text-sm">
              <p>
                <span className="text-2xl font-semibold">{formatInteger(duplicates.count)}</span>{' '}
                <span className="text-muted-foreground">
                  duplicate rows ({formatPct(duplicates.pct)} of {formatInteger(duplicates.rows_checked)} checked)
                </span>
              </p>
              <p className="text-muted-foreground">
                First repeated rows (1-based data row numbers, viewable in the preview):{' '}
                <span className="font-mono text-foreground">{duplicates.example_rows.map(formatInteger).join(', ')}</span>
              </p>
              <p className="text-xs text-muted-foreground">
                The first occurrence of each row is not counted. Duplicates are reported only; the stored file is
                unchanged.
              </p>
            </div>
          )}
        </SectionCard>
      </div>

      <SectionCard
        title="Outliers (IQR method)"
        description="Values below Q1 − 1.5×IQR or above Q3 + 1.5×IQR, per numerical column. Flagged for review, not removed: they may be valid extremes."
      >
        {numerical.length === 0 ? (
          <p className="text-sm text-muted-foreground">There are no numerical columns.</p>
        ) : (
          <div className="-mx-5 max-h-[28rem] overflow-auto [&_[data-slot=table-container]]:overflow-visible">
            <Table>
              <TableHeader className="sticky top-0 bg-card">
                <TableRow>
                  <TableHead className="pl-5">Column</TableHead>
                  <TableHead className="text-right">Outliers</TableHead>
                  <TableHead className="text-right">Share</TableHead>
                  <TableHead className="text-right">Low / high</TableHead>
                  <TableHead className="pr-5 text-right">Fences</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {numerical.map((column) => {
                  const outliers = column.outliers
                  return (
                    <TableRow key={column.name}>
                      <TableCell className="pl-5 font-mono text-xs">{column.name}</TableCell>
                      {outliers?.applicable ? (
                        <>
                          <TableCell className="text-right tabular-nums">{formatInteger(outliers.count ?? 0)}</TableCell>
                          <TableCell className="text-right tabular-nums">{formatPct(outliers.pct)}</TableCell>
                          <TableCell className="text-right tabular-nums">
                            {formatInteger(outliers.low_count ?? 0)} / {formatInteger(outliers.high_count ?? 0)}
                          </TableCell>
                          <TableCell className="pr-5 text-right text-xs whitespace-nowrap tabular-nums text-muted-foreground">
                            [{formatStat(outliers.lower_fence)}, {formatStat(outliers.upper_fence)}]
                          </TableCell>
                        </>
                      ) : (
                        <TableCell colSpan={4} className="pr-5 text-right text-xs text-muted-foreground">
                          Not applicable: {outliers?.note ?? 'no finite values.'}
                        </TableCell>
                      )}
                    </TableRow>
                  )
                })}
              </TableBody>
            </Table>
          </div>
        )}
      </SectionCard>

      {targetProfile?.categorical && (
        <SectionCard
          title={
            <span className="flex flex-wrap items-center gap-2">
              Target distribution: <span className="font-mono">{targetProfile.name}</span>
              <Badge variant="outline">{targetIsSaved ? 'Selected target' : 'Suggested target'}</Badge>
            </span>
          }
          description="Informational: class balance describes the target, it is not a data-quality defect."
        >
          <div className="space-y-4">
            <ValueBars
              values={targetProfile.categorical.top_values}
              otherCount={targetProfile.categorical.other_count}
              total={targetProfile.count}
              label={`Class distribution of ${targetProfile.name}`}
            />
            {targetProfile.categorical.imbalance_ratio !== null && targetProfile.categorical.imbalance_ratio >= 3 && (
              <Callout icon={Info} title="Imbalanced classes">
                The minority class is {formatPct(targetProfile.categorical.minority_pct)} of rows (majority-to-minority
                ratio {formatStat(targetProfile.categorical.imbalance_ratio)} : 1). This is common for problems like
                fraud detection; account for it when choosing metrics and validation, rather than treating it as an
                error in the data.
              </Callout>
            )}
          </div>
        </SectionCard>
      )}

      <SectionCard title="How this report is computed">
        <ul className="list-disc space-y-1 pl-5 text-sm text-muted-foreground">
          {profile.notes.map((note) => (
            <li key={note}>{note}</li>
          ))}
          {truncated && (
            <li>
              Per-column tables show the first {profile.columns.length} of {profile.total_columns} columns; dataset totals
              above cover every column.
            </li>
          )}
        </ul>
      </SectionCard>
    </div>
  )
}
