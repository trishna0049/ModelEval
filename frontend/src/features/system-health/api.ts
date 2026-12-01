import { apiRequest } from '@/lib/api/client'

export interface DependencyStatus {
  status: 'ok' | 'unavailable'
  latency_ms: number | null
  error: string | null
}

export interface ReadinessResponse {
  status: 'ok' | 'degraded'
  service: string
  version: string
  environment: string
  timestamp: string
  dependencies: Record<string, DependencyStatus>
}

/** Readiness returns 503 with a valid body when a dependency is down. */
export function fetchReadiness(signal?: AbortSignal): Promise<ReadinessResponse> {
  return apiRequest<ReadinessResponse>('/health/ready', { signal, acceptStatuses: [503], timeoutMs: 12_000 })
}
