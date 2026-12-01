import { useLocation } from 'react-router'

import { findNavItem } from '@/app/navigation'
import { Separator } from '@/components/ui/separator'
import { SidebarTrigger } from '@/components/ui/sidebar'
import { ApiStatusBadge } from '@/features/system-health/api-status-badge'

export function AppHeader() {
  const { pathname } = useLocation()
  const current = findNavItem(pathname)

  return (
    <header className="sticky top-0 z-10 flex h-14 shrink-0 items-center gap-2 border-b bg-background/95 px-4 backdrop-blur supports-[backdrop-filter]:bg-background/80">
      <SidebarTrigger className="-ml-1" />
      <Separator orientation="vertical" className="mr-2 data-vertical:h-4 data-vertical:self-center" />
      <nav aria-label="Breadcrumb" className="flex min-w-0 items-center gap-1.5 text-sm">
        <span className="hidden text-muted-foreground sm:inline">ModelEval</span>
        <span className="hidden text-muted-foreground sm:inline" aria-hidden>
          /
        </span>
        <span className="truncate font-medium" aria-current="page">
          {current?.title ?? 'Not found'}
        </span>
      </nav>
      <div className="ml-auto flex items-center gap-2">
        <ApiStatusBadge />
      </div>
    </header>
  )
}
