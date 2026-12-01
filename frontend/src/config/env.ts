/**
 * Build-time environment configuration.
 * Vite inlines VITE_* variables at build time; nothing secret belongs here.
 */

const DEFAULT_API_BASE_URL = 'http://localhost:8000'

function normaliseBaseUrl(value: string | undefined): string {
  const url = value?.trim() || DEFAULT_API_BASE_URL
  return url.replace(/\/+$/, '')
}

export const env = {
  apiBaseUrl: normaliseBaseUrl(import.meta.env.VITE_API_BASE_URL),
  apiV1Prefix: '/api/v1',
} as const
