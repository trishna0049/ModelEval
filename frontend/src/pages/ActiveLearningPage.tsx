import { getNavItem } from '@/app/navigation'
import { ModulePlaceholder } from '@/components/common/module-placeholder'

export function ActiveLearningPage() {
  return (
    <ModulePlaceholder
      item={getNavItem('/active-learning')}
      emptyTitle="No active learning rounds"
      emptyDescription="Sampling rounds will appear here once a model and an unlabelled data pool are available."
      highlights={[
        'Uncertainty and diversity based sample selection',
        'Labelling budget planning per round',
        'Impact of each round on model quality',
      ]}
    />
  )
}
