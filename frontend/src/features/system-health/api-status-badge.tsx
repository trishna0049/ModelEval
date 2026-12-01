import { Badge } from '@/components/ui/badge'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { cn } from '@/lib/utils'

import type { ConnectionState } from './health-context'
import { useSystemHealth } from './use-system-health'

const STATE_META: Record<ConnectionState, { label: string; dot: string }> = {
  checking: { label: 'Checking API', dot: 'bg-muted-foreground animate-pulse' },
  online: { label: 'API online', dot: 'bg-emerald-500' },
  degraded: { label: 'API degraded', dot: 'bg-amber-500' },
  offline: { label: 'API offline', dot: 'bg-destructive' },
}

export function ApiStatusBadge() {
  const { state, data, error, lastCheckedAt, refresh } = useSystemHealth()
  const meta = STATE_META[state]

  const detail =
    error ??
    (data
      ? `Database: ${data.dependencies.database?.status ?? 'unknown'} · v${data.version} (${data.environment})`
      : 'Contacting the API…')

  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <button
          type="button"
          onClick={refresh}
          aria-label={`${meta.label}. Click to re-check.`}
          className="rounded-full focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <Badge variant="outline" className="gap-1.5 font-normal">
            <span className={cn('size-2 rounded-full', meta.dot)} aria-hidden />
            <span className="hidden sm:inline">{meta.label}</span>
          </Badge>
        </button>
      </TooltipTrigger>
      <TooltipContent side="bottom" align="end">
        <p>{detail}</p>
        {lastCheckedAt && (
          <p className="opacity-70">Last checked {lastCheckedAt.toLocaleTimeString()} · click to re-check</p>
        )}
      </TooltipContent>
    </Tooltip>
  )
}
