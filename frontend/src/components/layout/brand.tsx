import { ScanSearch } from 'lucide-react'

export function BrandMark() {
  return (
    <div className="flex aspect-square size-8 shrink-0 items-center justify-center rounded-lg bg-sidebar-primary text-sidebar-primary-foreground">
      <ScanSearch className="size-4" aria-hidden />
    </div>
  )
}

export function Brand() {
  return (
    <div className="flex items-center gap-2">
      <BrandMark />
      <div className="grid flex-1 text-left leading-tight group-data-[collapsible=icon]:hidden">
        <span className="truncate text-sm font-semibold">ModelEval</span>
        <span className="truncate text-xs text-muted-foreground">Model failure diagnosis</span>
      </div>
    </div>
  )
}
