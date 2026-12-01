import { CircleAlert, CircleCheck, LoaderCircle } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { cn } from '@/lib/utils'

import type { ColumnKind, DatasetStatus } from '../api'

const STATUS_META: Record<DatasetStatus, { label: string; icon: typeof CircleCheck; className: string }> = {
  processing: {
    label: 'Processing',
    icon: LoaderCircle,
    className: 'border-sky-500/30 bg-sky-500/10 text-sky-700 dark:text-sky-300 [&>svg]:animate-spin',
  },
  ready: {
    label: 'Ready',
    icon: CircleCheck,
    className: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300',
  },
  failed: {
    label: 'Failed',
    icon: CircleAlert,
    className: 'border-destructive/30 bg-destructive/10 text-destructive',
  },
}

export function DatasetStatusBadge({ status }: { status: DatasetStatus }) {
  const meta = STATUS_META[status]
  return (
    <Badge variant="outline" className={cn('gap-1 font-medium', meta.className)}>
      <meta.icon aria-hidden />
      {meta.label}
    </Badge>
  )
}

const KIND_META: Record<ColumnKind, { label: string; className: string }> = {
  numerical: { label: 'Numerical', className: 'border-blue-500/30 bg-blue-500/10 text-blue-700 dark:text-blue-300' },
  categorical: {
    label: 'Categorical',
    className: 'border-violet-500/30 bg-violet-500/10 text-violet-700 dark:text-violet-300',
  },
  empty: { label: 'Empty', className: 'text-muted-foreground' },
}

export function ColumnKindBadge({ kind }: { kind: ColumnKind }) {
  const meta = KIND_META[kind]
  return (
    <Badge variant="outline" className={cn('font-medium', meta.className)}>
      {meta.label}
    </Badge>
  )
}
