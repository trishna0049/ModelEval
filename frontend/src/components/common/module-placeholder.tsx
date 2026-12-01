import type { NavItem } from '@/app/navigation'

import { EmptyState } from './empty-state'
import { PageHeader } from './page-header'

interface ModulePlaceholderProps {
  item: NavItem
  emptyTitle: string
  emptyDescription: string
  highlights: string[]
}

/** Standard layout for modules that are not implemented yet. */
export function ModulePlaceholder({ item, emptyTitle, emptyDescription, highlights }: ModulePlaceholderProps) {
  return (
    <>
      <PageHeader title={item.title} description={item.description} />
      <EmptyState icon={item.icon} title={emptyTitle} description={emptyDescription} highlights={highlights} />
    </>
  )
}
