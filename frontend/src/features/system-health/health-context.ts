import { createContext } from 'react'

import type { ReadinessResponse } from './api'

export type ConnectionState = 'checking' | 'online' | 'degraded' | 'offline'

export interface SystemHealthValue {
  state: ConnectionState
  data: ReadinessResponse | null
  error: string | null
  lastCheckedAt: Date | null
  refresh: () => void
}

export const SystemHealthContext = createContext<SystemHealthValue | null>(null)
