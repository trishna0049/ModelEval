import { env } from '@/config/env'

/** Error envelope returned by the backend for every failed request. */
interface ApiErrorBody {
  error?: { code?: string; message?: string; request_id?: string }
}

export class ApiError extends Error {
  readonly status: number
  readonly code: string
  readonly requestId: string | null

  constructor(message: string, status: number, code: string, requestId: string | null) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
    this.requestId = requestId
  }

  /** True when the request never reached the server (network error, CORS, timeout). */
  get isNetworkError(): boolean {
    return this.status === 0
  }
}

export interface RequestOptions extends Omit<RequestInit, 'signal'> {
  signal?: AbortSignal
  timeoutMs?: number
  /** Non-2xx statuses whose JSON body should be returned instead of thrown. */
  acceptStatuses?: readonly number[]
}

const DEFAULT_TIMEOUT_MS = 10_000

/** Typed JSON request against the versioned API. `path` is relative to /api/v1. */
export async function apiRequest<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const { timeoutMs = DEFAULT_TIMEOUT_MS, acceptStatuses = [], signal, headers, ...init } = options
  const url = `${env.apiBaseUrl}${env.apiV1Prefix}${path}`

  const timeoutSignal = AbortSignal.timeout(timeoutMs)
  const combinedSignal = signal ? AbortSignal.any([signal, timeoutSignal]) : timeoutSignal

  let response: Response
  try {
    response = await fetch(url, {
      ...init,
      headers: { Accept: 'application/json', ...headers },
      signal: combinedSignal,
    })
  } catch (cause) {
    if (signal?.aborted) throw cause
    const message = timeoutSignal.aborted ? 'The API did not respond in time.' : 'Unable to reach the API.'
    throw new ApiError(message, 0, timeoutSignal.aborted ? 'timeout' : 'network_error', null)
  }

  if (response.status === 204) {
    return null as T
  }

  if (response.ok || acceptStatuses.includes(response.status)) {
    return (await response.json()) as T
  }

  const body = (await response.json().catch(() => ({}))) as ApiErrorBody
  throw new ApiError(
    body.error?.message ?? `Request failed with status ${response.status}.`,
    response.status,
    body.error?.code ?? 'http_error',
    body.error?.request_id ?? response.headers.get('X-Request-ID'),
  )
}
