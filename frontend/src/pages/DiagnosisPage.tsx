import { getNavItem } from '@/app/navigation'
import { ModulePlaceholder } from '@/components/common/module-placeholder'

export function DiagnosisPage() {
  return (
    <ModulePlaceholder
      item={getNavItem('/diagnosis')}
      emptyTitle="No diagnoses yet"
      emptyDescription="Diagnoses of model failures will appear here once monitoring has detected an issue."
      highlights={[
        'Root-cause analysis of failure modes',
        'Error slices by feature and segment',
        'Budget-aware selection of diagnostic checks',
      ]}
    />
  )
}
