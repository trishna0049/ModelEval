import { getNavItem } from '@/app/navigation'
import { ModulePlaceholder } from '@/components/common/module-placeholder'

export function ExperimentsPage() {
  return (
    <ModulePlaceholder
      item={getNavItem('/experiments')}
      emptyTitle="No experiments yet"
      emptyDescription="Experiment runs comparing models and remediation strategies will be listed here."
      highlights={[
        'Side-by-side comparison of runs',
        'Metric deltas against a baseline',
        'Reproducible configuration for every run',
      ]}
    />
  )
}
