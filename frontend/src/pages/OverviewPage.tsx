import { CircleCheck, CircleAlert, CircleX, LoaderCircle, RefreshCw, type LucideIcon } from 'lucide-react'
import { Link } from 'react-router'

import { NAV_GROUPS, getNavItem } from '@/app/navigation'
import { EmptyState } from '@/components/common/empty-state'
import { PageHeader } from '@/components/common/page-header'
import { Button } from '@/components/ui/button'
import { env } from '@/config/env'
import { datasetsApi } from '@/features/datasets/api'
import { formatBytes, formatInteger } from '@/features/datasets/format'
import { useResource } from '@/features/datasets/use-resource'
import type { ConnectionState } from '@/features/system-health/health-context'
import { useSystemHealth } from '@/features/system-health/use-system-health'
import { cn } from '@/lib/utils'

type RowStatus = 'ok' | 'warn' | 'error' | 'pending'

const ROW_ICON: Record<RowStatus, { icon: LucideIcon; className: string }> = {
  ok: { icon: CircleCheck, className: 'text-emerald-600' },
  warn: { icon: CircleAlert, className: 'text-amber-600' },
  error: { icon: CircleX, className: 'text-destructive' },
  pending: { icon: LoaderCircle, className: 'animate-spin text-muted-foreground' },
}

function apiRowStatus(state: ConnectionState): RowStatus {
  if (state === 'checking') return 'pending'
  return state === 'offline' ? 'error' : 'ok'
}

function StatusRow({ label, value, status }: { label: string; value: string; status: RowStatus }) {
  const { icon: Icon, className } = ROW_ICON[status]
  return (
    <div className="flex items-center justify-between gap-4 py-3 text-sm">
      <dt className="flex items-center gap-2 text-muted-foreground">
        <Icon className={cn('size-4', className)} aria-hidden />
        {label}
      </dt>
      <dd className="truncate text-right font-medium">{value}</dd>
    </div>
  )
}

function SystemStatusCard() {
  const { state, data, error, lastCheckedAt, refresh } = useSystemHealth()
  const database = data?.dependencies.database

  const databaseStatus: RowStatus =
    state === 'checking' ? 'pending' : !database ? 'error' : database.status === 'ok' ? 'ok' : 'warn'
  const databaseValue = database
    ? database.status === 'ok'
      ? `Connected${database.latency_ms !== null ? ` · ${database.latency_ms} ms` : ''}`
      : 'Unavailable'
    : state === 'checking'
      ? 'Checking…'
      : 'Unknown (API unreachable)'

  return (
    <section aria-labelledby="system-status-title" className="rounded-xl border bg-card p-5 text-card-foreground">
      <div className="flex items-start justify-between gap-4">
        <div>
          <h2 id="system-status-title" className="font-semibold">
            System status
          </h2>
          <p className="text-sm text-muted-foreground">
            {lastCheckedAt ? `Last checked at ${lastCheckedAt.toLocaleTimeString()}` : 'Checking services…'}
          </p>
        </div>
        <Button variant="outline" size="sm" onClick={refresh} disabled={state === 'checking'}>
          <RefreshCw aria-hidden />
          Re-check
        </Button>
      </div>

      <dl className="mt-4 divide-y">
        <StatusRow
          label="API"
          status={apiRowStatus(state)}
          value={state === 'checking' ? 'Checking…' : state === 'offline' ? 'Unreachable' : 'Online'}
        />
        <StatusRow label="Database" status={databaseStatus} value={databaseValue} />
        <StatusRow label="API endpoint" status={state === 'offline' ? 'error' : 'ok'} value={env.apiBaseUrl} />
        {data && <StatusRow label="Version" status="ok" value={`v${data.version} · ${data.environment}`} />}
      </dl>

      {error && (
        <p role="alert" className="mt-4 rounded-md bg-destructive/10 px-3 py-2 text-sm text-destructive">
          {error} Make sure the backend is running and that this origin is listed in CORS_ORIGINS.
        </p>
      )}
    </section>
  )
}

function ModulesCard() {
  const modules = NAV_GROUPS.slice(1)
  return (
    <section aria-labelledby="modules-title" className="rounded-xl border bg-card p-5 text-card-foreground">
      <h2 id="modules-title" className="font-semibold">
        Modules
      </h2>
      <p className="text-sm text-muted-foreground">The evaluation workflow, from data to validated fixes.</p>
      <ol className="mt-4 space-y-4">
        {modules.map((group) => (
          <li key={group.label}>
            <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">{group.label}</p>
            <ul className="mt-1.5 flex flex-wrap gap-2">
              {group.items.map((item) => (
                <li key={item.path} className="flex items-center gap-1.5 rounded-md border px-2 py-1 text-sm">
                  <item.icon className="size-3.5 text-muted-foreground" aria-hidden />
                  {item.title}
                </li>
              ))}
            </ul>
          </li>
        ))}
      </ol>
    </section>
  )
}

function DatasetsSummaryCard() {
  const overview = useResource('overview', (signal) => datasetsApi.overview(signal))
  const data = overview.data
  const datasets = getNavItem('/datasets')
  if (!data) return null
  if (data.total_datasets === 0) {
    return (
      <EmptyState
        icon={getNavItem('/').icon}
        title="Your workspace is empty"
        description="Workspace activity will be summarised here once you register a dataset and a model."
        action={
          <Button variant="outline" asChild>
            <Link to="/datasets">Upload a dataset</Link>
          </Button>
        }
      />
    )
  }
  return (
    <section aria-labelledby="datasets-summary-title" className="rounded-xl border bg-card p-5 text-card-foreground">
      <div className="flex items-start justify-between gap-4">
        <div>
          <h2 id="datasets-summary-title" className="flex items-center gap-2 font-semibold">
            <datasets.icon className="size-4 text-muted-foreground" aria-hidden />
            Datasets
          </h2>
          <p className="text-sm text-muted-foreground">
            {formatInteger(data.total_datasets)} uploaded · {formatInteger(data.total_rows)} rows ·{' '}
            {formatBytes(data.total_size_bytes)}
          </p>
        </div>
        <Button variant="outline" size="sm" asChild>
          <Link to="/datasets">Manage datasets</Link>
        </Button>
      </div>
      <ul className="mt-3 divide-y">
        {data.recent.map((dataset) => (
          <li key={dataset.id} className="flex items-center justify-between gap-3 py-2 text-sm">
            <Link to={`/datasets/${dataset.id}`} className="truncate font-medium hover:underline">
              {dataset.name}
            </Link>
            <span className="shrink-0 text-muted-foreground">
              {formatInteger(dataset.row_count)} × {formatInteger(dataset.column_count)} · {dataset.status}
            </span>
          </li>
        ))}
      </ul>
    </section>
  )
}

export function OverviewPage() {
  const item = getNavItem('/')
  return (
    <>
      <PageHeader title={item.title} description={item.description} />
      <div className="grid gap-6 lg:grid-cols-2">
        <SystemStatusCard />
        <ModulesCard />
      </div>
      <DatasetsSummaryCard />
    </>
  )
}
