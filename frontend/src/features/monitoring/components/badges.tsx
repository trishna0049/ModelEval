import { CircleAlert, CircleCheck, CircleDashed, CircleHelp, LoaderCircle, TriangleAlert, type LucideIcon } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { cn } from '@/lib/utils'

import { FEATURE_STATUS_LABEL, HEALTH_LABEL, SEVERITY_LABEL, STAGE_LABEL, type FeatureStatus, type MonitoringStatus, type Severity } from '../api'

// Status colours always ship with an icon and a text label.
const SEVERITY_STYLE: Record<Severity, { className: string; icon: LucideIcon }> = {
  none: { className: 'text-muted-foreground', icon: CircleCheck },
  low: { className: 'border-sky-500/30 bg-sky-500/10 text-sky-700 dark:text-sky-300', icon: CircleDashed },
  moderate: { className: 'border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-300', icon: TriangleAlert },
  high: { className: 'border-orange-500/40 bg-orange-500/10 text-orange-700 dark:text-orange-300', icon: TriangleAlert },
  critical: { className: 'border-destructive/40 bg-destructive/10 text-destructive', icon: CircleAlert },
}

export function SeverityBadge({ severity }: { severity: Severity | null | undefined }) {
  if (!severity) {
    return (
      <Badge variant="outline" className="gap-1 text-muted-foreground">
        <CircleHelp aria-hidden />
        n/a
      </Badge>
    )
  }
  const style = SEVERITY_STYLE[severity]
  return (
    <Badge variant="outline" className={cn('gap-1 font-medium', style.className)}>
      <style.icon aria-hidden />
      {SEVERITY_LABEL[severity]}
    </Badge>
  )
}

export function FeatureStatusText({ status }: { status: FeatureStatus }) {
  return <span className="text-xs text-muted-foreground">{FEATURE_STATUS_LABEL[status]}</span>
}

const HEALTH_TONE: Record<string, 'good' | 'warn' | 'bad' | 'neutral'> = {
  no_drift: 'good',
  stable: 'good',
  improved: 'good',
  no_evidence: 'good',
  minor_drift: 'warn',
  inconclusive: 'warn',
  drift: 'bad',
  degraded: 'bad',
  evidence: 'bad',
  insufficient_data: 'neutral',
  unavailable: 'neutral',
}

const TONE_STYLE = {
  good: { className: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300', icon: CircleCheck },
  warn: { className: 'border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-300', icon: TriangleAlert },
  bad: { className: 'border-destructive/40 bg-destructive/10 text-destructive', icon: CircleAlert },
  neutral: { className: 'text-muted-foreground', icon: CircleHelp },
} as const

export function HealthBadge({ status }: { status: string | null | undefined }) {
  const key = status ?? 'unavailable'
  const tone = TONE_STYLE[HEALTH_TONE[key] ?? 'neutral']
  return (
    <Badge variant="outline" className={cn('gap-1 font-medium', tone.className)}>
      <tone.icon aria-hidden />
      {HEALTH_LABEL[key] ?? key}
    </Badge>
  )
}

export function MonitoringStatusBadge({ status, stage }: { status: MonitoringStatus; stage?: string | null }) {
  if (status === 'completed') {
    return (
      <Badge variant="outline" className="gap-1 text-muted-foreground">
        <CircleCheck aria-hidden />
        Completed
      </Badge>
    )
  }
  if (status === 'failed') {
    return (
      <Badge variant="outline" className="gap-1 border-destructive/40 bg-destructive/10 text-destructive">
        <CircleAlert aria-hidden />
        Failed
      </Badge>
    )
  }
  return (
    <Badge variant="outline" className="gap-1 border-sky-500/30 bg-sky-500/10 text-sky-700 dark:text-sky-300 [&>svg]:animate-spin">
      <LoaderCircle aria-hidden />
      {status === 'queued' ? 'Queued' : (STAGE_LABEL[stage ?? ''] ?? 'Running')}
    </Badge>
  )
}
