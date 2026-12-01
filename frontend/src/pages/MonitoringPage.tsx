import { getNavItem } from '@/app/navigation'
import { ModulePlaceholder } from '@/components/common/module-placeholder'

export function MonitoringPage() {
  return (
    <ModulePlaceholder
      item={getNavItem('/monitoring')}
      emptyTitle="Nothing is being monitored yet"
      emptyDescription="Monitoring starts once at least one model and an evaluation dataset are registered."
      highlights={[
        'Performance metrics tracked over time',
        'Data and prediction drift detection',
        'Alerts when metrics cross defined thresholds',
      ]}
    />
  )
}
