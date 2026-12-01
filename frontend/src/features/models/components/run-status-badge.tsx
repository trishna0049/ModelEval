import { CircleAlert, CircleCheck, Clock, LoaderCircle } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { cn } from '@/lib/utils'

import { STAGE_LABEL, type RunStatus } from '../api'

const META: Record<RunStatus, { label: string; icon: typeof CircleCheck; className: string }> = {
  queued: { label: 'Queued', icon: Clock, className: 'text-muted-foreground' },
  running: {
    label: 'Training',
    icon: LoaderCircle,
    className: 'border-sky-500/30 bg-sky-500/10 text-sky-700 dark:text-sky-300 [&>svg]:animate-spin',
  },
  completed: {
    label: 'Completed',
    icon: CircleCheck,
    className: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300',
  },
  failed: { label: 'Failed', icon: CircleAlert, className: 'border-destructive/30 bg-destructive/10 text-destructive' },
}

export function RunStatusBadge({ status, stage }: { status: RunStatus; stage?: string | null }) {
  const meta = META[status]
  const label = status === 'running' && stage ? (STAGE_LABEL[stage] ?? meta.label) : meta.label
  return (
    <Badge variant="outline" className={cn('gap-1 font-medium', meta.className)}>
      <meta.icon aria-hidden />
      {label}
    </Badge>
  )
}
