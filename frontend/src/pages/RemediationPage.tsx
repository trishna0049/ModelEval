import { getNavItem } from '@/app/navigation'
import { ModulePlaceholder } from '@/components/common/module-placeholder'

export function RemediationPage() {
  return (
    <ModulePlaceholder
      item={getNavItem('/remediation')}
      emptyTitle="No remediation plans"
      emptyDescription="Remediation plans are proposed after a diagnosis identifies a failure to fix."
      highlights={[
        'Recommended fixes ranked by cost and expected impact',
        'Automated execution of approved fixes',
        'Validation against the original failure',
      ]}
    />
  )
}
