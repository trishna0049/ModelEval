import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'

import { ApiError } from '@/lib/api/client'

import { fetchReadiness, type ReadinessResponse } from './api'
import { SystemHealthContext, type ConnectionState, type SystemHealthValue } from './health-context'

const POLL_INTERVAL_MS = 30_000

/** Polls the backend readiness endpoint once for the whole app. */
export function SystemHealthProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<ConnectionState>('checking')
  const [data, setData] = useState<ReadinessResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [lastCheckedAt, setLastCheckedAt] = useState<Date | null>(null)
  const controllerRef = useRef<AbortController | null>(null)

  const check = useCallback(async () => {
    controllerRef.current?.abort()
    const controller = new AbortController()
    controllerRef.current = controller

    try {
      const result = await fetchReadiness(controller.signal)
      setData(result)
      setError(null)
      setState(result.status === 'ok' ? 'online' : 'degraded')
    } catch (cause) {
      if (controller.signal.aborted) return
      setData(null)
      setError(cause instanceof ApiError ? cause.message : 'Unexpected error while checking API health.')
      setState('offline')
    } finally {
      if (!controller.signal.aborted) setLastCheckedAt(new Date())
    }
  }, [])

  useEffect(() => {
    // Polling an external service is a legitimate effect; state is only set after the awaited fetch.
    // oxlint-disable-next-line react/set-state-in-effect
    void check()
    const id = window.setInterval(() => void check(), POLL_INTERVAL_MS)
    return () => {
      window.clearInterval(id)
      controllerRef.current?.abort()
    }
  }, [check])

  const value = useMemo<SystemHealthValue>(
    () => ({ state, data, error, lastCheckedAt, refresh: () => void check() }),
    [state, data, error, lastCheckedAt, check],
  )

  return <SystemHealthContext.Provider value={value}>{children}</SystemHealthContext.Provider>
}
