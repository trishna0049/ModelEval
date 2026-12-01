import { Outlet } from 'react-router'

import { SidebarInset, SidebarProvider } from '@/components/ui/sidebar'
import { TooltipProvider } from '@/components/ui/tooltip'
import { SystemHealthProvider } from '@/features/system-health/system-health-provider'

import { AppHeader } from './app-header'
import { AppSidebar } from './app-sidebar'

export function AppShell() {
  return (
    <SystemHealthProvider>
      <TooltipProvider delayDuration={200}>
        <SidebarProvider>
          <AppSidebar />
          <SidebarInset>
            <AppHeader />
            <main id="main-content" className="flex flex-1 flex-col gap-6 p-4 md:p-6 lg:p-8">
              <Outlet />
            </main>
          </SidebarInset>
        </SidebarProvider>
      </TooltipProvider>
    </SystemHealthProvider>
  )
}
