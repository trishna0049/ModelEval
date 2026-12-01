import { useCallback, useEffect, useRef, useState } from 'react'

import { ApiError } from '@/lib/api/client'

export interface Resource<T> {
  data: T | null
  error: ApiError | null
  loading: boolean
  /** Refetch. With `silent`, current data stays visible while reloading (no flash). */
  reload: (options?: { silent?: boolean }) => void
}

function toApiError(cause: unknown): ApiError {
  if (cause instanceof ApiError) return cause
  return new ApiError('Unexpected error while loading data.', 0, 'client_error', null)
}

/**
 * Loads `load()` whenever `key` changes (null = idle). Aborts stale requests so a slow
 * response for an old key can never overwrite newer data.
 */
export function useResource<T>(key: string | null, load: (signal: AbortSignal) => Promise<T>): Resource<T> {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<ApiError | null>(null)
  const [loading, setLoading] = useState(key !== null)
  const loadRef = useRef(load)
  const controllerRef = useRef<AbortController | null>(null)
  const keyRef = useRef(key)

  useEffect(() => {
    loadRef.current = load
  })

  const run = useCallback(async (silent: boolean) => {
    controllerRef.current?.abort()
    if (keyRef.current === null) return
    const controller = new AbortController()
    controllerRef.current = controller
    if (!silent) setLoading(true)
    try {
      const result = await loadRef.current(controller.signal)
      if (controller.signal.aborted) return
      setData(result)
      setError(null)
    } catch (cause) {
      if (controller.signal.aborted) return
      setError(toApiError(cause))
      if (!silent) setData(null)
    } finally {
      if (!controller.signal.aborted) setLoading(false)
    }
  }, [])

  useEffect(() => {
    keyRef.current = key
    // Fetching from an external API is a legitimate effect; state is set after the await.
    // oxlint-disable-next-line react/set-state-in-effect
    void run(false)
    return () => controllerRef.current?.abort()
  }, [key, run])

  const reload = useCallback((options?: { silent?: boolean }) => void run(options?.silent ?? false), [run])

  return { data, error, loading, reload }
}

/** Calls `tick` every `intervalMs` while `enabled`. */
export function useInterval(enabled: boolean, intervalMs: number, tick: () => void): void {
  const tickRef = useRef(tick)
  useEffect(() => {
    tickRef.current = tick
  })
  useEffect(() => {
    if (!enabled) return
    const id = window.setInterval(() => tickRef.current(), intervalMs)
    return () => window.clearInterval(id)
  }, [enabled, intervalMs])
}
