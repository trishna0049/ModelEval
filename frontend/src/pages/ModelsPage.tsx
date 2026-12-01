import { getNavItem } from '@/app/navigation'
import { ModulePlaceholder } from '@/components/common/module-placeholder'

export function ModelsPage() {
  return (
    <ModulePlaceholder
      item={getNavItem('/models')}
      emptyTitle="No models registered"
      emptyDescription="Registered models and their versions will appear here once you add them."
      highlights={[
        'Register trained models and their artifacts',
        'Link each model version to its training dataset',
        'Review evaluation results per version',
      ]}
    />
  )
}
