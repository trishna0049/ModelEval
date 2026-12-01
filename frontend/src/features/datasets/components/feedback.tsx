import { CircleAlert, Info, LoaderCircle, TriangleAlert, type LucideIcon } from 'lucide-react'
import type { ReactNode } from 'react'

import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import type { ApiError } from '@/lib/api/client'
import { cn } from '@/lib/utils'

type Tone = 'info' | 'warning' | 'error' | 'success'

const TONES: Record<Tone, { icon: LucideIcon; className: string }> = {
  info: { icon: Info, className: 'border-border bg-muted/40 text-foreground [&_svg]:text-muted-foreground' },
  warning: {
    icon: TriangleAlert,
    className: 'border-amber-500/30 bg-amber-500/10 text-foreground [&_svg]:text-amber-600 dark:[&_svg]:text-amber-400',
  },
  error: { icon: CircleAlert, className: 'border-destructive/30 bg-destructive/10 text-foreground [&_svg]:text-destructive' },
  success: {
    icon: Info,
    className: 'border-emerald-500/30 bg-emerald-500/10 text-foreground [&_svg]:text-emerald-600',
  },
}

export function Callout({
  tone = 'info',
  title,
  children,
  icon,
  action,
  className,
}: {
  tone?: Tone
  title?: ReactNode
  children?: ReactNode
  icon?: LucideIcon
  action?: ReactNode
  className?: string
}) {
  const meta = TONES[tone]
  const Icon = icon ?? meta.icon
  return (
    <div
      role={tone === 'error' ? 'alert' : undefined}
      className={cn('flex gap-3 rounded-lg border px-3.5 py-3 text-sm', meta.className, className)}
    >
      <Icon className="mt-0.5 size-4 shrink-0" aria-hidden />
      <div className="min-w-0 flex-1 space-y-1">
        {title && <p className="font-medium">{title}</p>}
        {children && <div className="text-muted-foreground">{children}</div>}
      </div>
      {action && <div className="shrink-0 self-center">{action}</div>}
    </div>
  )
}

export function ErrorState({ error, onRetry, what }: { error: ApiError; onRetry?: () => void; what: string }) {
  return (
    <Callout
      tone="error"
      title={`Could not load ${what}`}
      action={
        onRetry && (
          <Button size="sm" variant="outline" onClick={onRetry}>
            Retry
          </Button>
        )
      }
    >
      {error.message}
      {error.requestId && <span className="ml-1 text-xs opacity-70">(request {error.requestId})</span>}
    </Callout>
  )
}

export function LoadingRows({ rows = 4 }: { rows?: number }) {
  return (
    <div className="space-y-2" aria-busy="true" aria-label="Loading">
      {Array.from({ length: rows }, (_, index) => (
        <Skeleton key={index} className="h-9 w-full" />
      ))}
    </div>
  )
}

export function ProcessingState({ what }: { what: string }) {
  return (
    <div className="flex flex-col items-center justify-center gap-2 rounded-xl border border-dashed px-6 py-14 text-center">
      <LoaderCircle className="size-5 animate-spin text-muted-foreground" aria-hidden />
      <p className="font-medium">Profiling in progress</p>
      <p className="max-w-sm text-sm text-muted-foreground">
        The file passed validation and is being profiled. {what} will appear here automatically.
      </p>
    </div>
  )
}

export function SectionCard({
  title,
  description,
  actions,
  children,
  className,
}: {
  title: ReactNode
  description?: ReactNode
  actions?: ReactNode
  children: ReactNode
  className?: string
}) {
  return (
    <section className={cn('rounded-xl border bg-card text-card-foreground', className)}>
      <div className="flex flex-wrap items-start justify-between gap-3 border-b px-5 py-4">
        <div className="min-w-0 space-y-0.5">
          <h2 className="font-semibold">{title}</h2>
          {description && <p className="text-sm text-muted-foreground">{description}</p>}
        </div>
        {actions && <div className="flex shrink-0 items-center gap-2">{actions}</div>}
      </div>
      <div className="p-5">{children}</div>
    </section>
  )
}

export function StatTile({
  label,
  value,
  detail,
  icon: Icon,
}: {
  label: string
  value: ReactNode
  detail?: ReactNode
  icon?: LucideIcon
}) {
  return (
    <div className="rounded-xl border bg-card p-4 text-card-foreground">
      <div className="flex items-center justify-between gap-2 text-sm text-muted-foreground">
        <span>{label}</span>
        {Icon && <Icon className="size-4" aria-hidden />}
      </div>
      <p className="mt-2 text-2xl font-semibold tracking-tight">{value}</p>
      {detail && <p className="mt-0.5 text-xs text-muted-foreground">{detail}</p>}
    </div>
  )
}
