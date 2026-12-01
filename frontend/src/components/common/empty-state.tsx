import type { LucideIcon } from 'lucide-react'
import type { ReactNode } from 'react'

interface EmptyStateProps {
  icon: LucideIcon
  title: string
  description: string
  /** Optional list of what will appear here once the module is available. */
  highlights?: string[]
  action?: ReactNode
}

export function EmptyState({ icon: Icon, title, description, highlights, action }: EmptyStateProps) {
  return (
    <section
      aria-labelledby="empty-state-title"
      className="flex flex-1 flex-col items-center justify-center rounded-xl border border-dashed bg-muted/30 px-6 py-16 text-center"
    >
      <div className="mb-4 flex size-12 items-center justify-center rounded-full bg-background ring-1 ring-border">
        <Icon className="size-5 text-muted-foreground" aria-hidden />
      </div>
      <h2 id="empty-state-title" className="text-base font-semibold">
        {title}
      </h2>
      <p className="mt-1 max-w-md text-sm text-muted-foreground">{description}</p>

      {highlights && highlights.length > 0 && (
        <ul className="mt-6 grid max-w-md gap-2 text-left text-sm text-muted-foreground">
          {highlights.map((item) => (
            <li key={item} className="flex gap-2">
              <span className="mt-2 size-1.5 shrink-0 rounded-full bg-muted-foreground/50" aria-hidden />
              <span>{item}</span>
            </li>
          ))}
        </ul>
      )}

      {action && <div className="mt-6">{action}</div>}
    </section>
  )
}
