import { getNavItem } from '@/app/navigation'
import { ModulePlaceholder } from '@/components/common/module-placeholder'

export function DatasetsPage() {
  return (
    <ModulePlaceholder
      item={getNavItem('/datasets')}
      emptyTitle="No datasets registered"
      emptyDescription="Datasets you register will be listed here with their schema, size and version history."
      highlights={[
        'Upload or connect tabular datasets',
        'Inspect schema, class balance and data quality',
        'Track dataset versions used by each model',
      ]}
    />
  )
}
