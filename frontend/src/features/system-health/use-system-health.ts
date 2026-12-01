import { useContext } from 'react'

import { SystemHealthContext, type SystemHealthValue } from './health-context'

export function useSystemHealth(): SystemHealthValue {
  const value = useContext(SystemHealthContext)
  if (!value) throw new Error('useSystemHealth must be used within <SystemHealthProvider>.')
  return value
}
