import { Callout } from '@/components/common/feedback'
import { Badge } from '@/components/ui/badge'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { formatInteger, formatPct } from '@/lib/format'
import { cn } from '@/lib/utils'

import type { SchemaColumn, SchemaReport } from '../api'

const STATUS_LABEL: Record<SchemaColumn['status'], string> = {
  compatible: 'Compatible',
  warning: 'Warning',
  missing_in_production: 'Missing in production',
  missing_in_reference: 'Missing in reference',
  type_mismatch: 'Type mismatch',
  excluded: 'Excluded',
  extra: 'Not used',
}

const STATUS_CLASS: Partial<Record<SchemaColumn['status'], string>> = {
  compatible: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300',
  warning: 'border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-300',
  missing_in_production: 'border-destructive/40 bg-destructive/10 text-destructive',
  missing_in_reference: 'border-destructive/40 bg-destructive/10 text-destructive',
  type_mismatch: 'border-destructive/40 bg-destructive/10 text-destructive',
}

const rate = (value: number | null) => (value === null ? '—' : formatPct(value * 100, 1))

export function SchemaReportView({ report }: { report: SchemaReport }) {
  const tone = report.status === 'incompatible' ? 'error' : report.status === 'compatible_with_warnings' ? 'warning' : 'success'
  return (
    <div className="space-y-4">
      <Callout
        tone={tone}
        title={
          report.status === 'incompatible'
            ? 'Schemas are incompatible'
            : report.status === 'compatible_with_warnings'
              ? 'Compatible, with warnings'
              : 'Schemas are compatible'
        }
      >
        {formatInteger(report.features_to_analyse.length)} feature(s) will be analysed · reference {formatInteger(report.reference_rows)} rows ·
        production {formatInteger(report.production_rows)} rows · labels {report.labels_available ? 'available (performance can be measured)' : 'not available'} ·
        predictions {report.predictions_possible ? 'possible' : 'not possible'}.
        {report.issues.length > 0 && (
          <ul className="mt-2 list-disc pl-4 text-foreground">
            {report.issues.map((issue) => (
              <li key={issue}>{issue}</li>
            ))}
          </ul>
        )}
        {report.warnings.length > 0 && (
          <ul className="mt-2 list-disc pl-4">
            {report.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        )}
      </Callout>
      <div className="max-h-80 overflow-auto rounded-lg border [&_[data-slot=table-container]]:overflow-visible">
        <Table>
          <TableHeader className="sticky top-0 bg-card">
            <TableRow>
              <TableHead className="pl-4">Column</TableHead>
              <TableHead>Role</TableHead>
              <TableHead>Reference</TableHead>
              <TableHead>Production</TableHead>
              <TableHead className="text-right">Missing (ref → prod)</TableHead>
              <TableHead className="pr-4">Status</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {report.columns.map((column) => (
              <TableRow key={`${column.role}-${column.name}`} className={cn(column.status === 'extra' && 'text-muted-foreground')}>
                <TableCell className="pl-4 font-mono text-xs">{column.name}</TableCell>
                <TableCell className="text-xs capitalize">{column.role}</TableCell>
                <TableCell className="text-xs">{column.reference_type ?? '—'}</TableCell>
                <TableCell className="text-xs">{column.production_type ?? '—'}</TableCell>
                <TableCell className="text-right text-xs tabular-nums">
                  {rate(column.reference_missing_rate)} → {rate(column.production_missing_rate)}
                </TableCell>
                <TableCell className="pr-4">
                  <Badge variant="outline" className={STATUS_CLASS[column.status] ?? 'text-muted-foreground'} title={column.message ?? undefined}>
                    {STATUS_LABEL[column.status]}
                  </Badge>
                  {column.message && <span className="mt-0.5 block max-w-xs text-[11px] text-muted-foreground">{column.message}</span>}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
    </div>
  )
}
