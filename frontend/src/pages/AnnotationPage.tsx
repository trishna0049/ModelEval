import { getNavItem } from '@/app/navigation'
import { ModulePlaceholder } from '@/components/common/module-placeholder'

export function AnnotationPage() {
  return (
    <ModulePlaceholder
      item={getNavItem('/annotation')}
      emptyTitle="No annotation tasks"
      emptyDescription="Labelling tasks created from active learning rounds will be managed here."
      highlights={[
        'Annotation task queues',
        'Reviewer agreement and label quality checks',
        'Export of labelled samples for retraining',
      ]}
    />
  )
}
