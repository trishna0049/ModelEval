import { env } from '@/config/env'
import { ApiError, apiRequest } from '@/lib/api/client'

// ---------------------------------------------------------------------------
// Types (mirror backend/app/schemas/dataset.py)
// ---------------------------------------------------------------------------

export type DatasetStatus = 'processing' | 'ready' | 'failed'
export type ColumnKind = 'numerical' | 'categorical' | 'empty'
export type ColumnDataType = 'integer' | 'float' | 'boolean' | 'string' | 'empty'

export interface DatasetSummary {
  id: string
  name: string
  original_filename: string
  file_size_bytes: number
  row_count: number
  column_count: number
  status: DatasetStatus
  error_message: string | null
  target_column: string | null
  created_at: string
  processed_at: string | null
}

export interface DatasetDetail extends DatasetSummary {
  content_type: string
  sha256: string
  encoding: string
  delimiter: string
  feature_columns: string[] | null
  processing_ms: number | null
  updated_at: string
  warnings: string[]
}

export interface DatasetPage {
  items: DatasetSummary[]
  total: number
  page: number
  page_size: number
  pages: number
}

export interface DatasetOverview {
  total_datasets: number
  ready_datasets: number
  processing_datasets: number
  failed_datasets: number
  total_rows: number
  total_size_bytes: number
  recent: DatasetSummary[]
}

export interface DatasetLimits {
  max_upload_bytes: number
  allowed_extensions: string[]
  accepted_content_types: string[]
  max_columns: number
  preview_default_rows: number
  preview_max_rows: number
  preview_max_columns: number
  list_max_page_size: number
  profile_max_cells: number
  profile_column_page_max: number
}

export interface ColumnSchema {
  name: string
  position: number
  kind: ColumnKind
  data_type: ColumnDataType
  non_missing_count: number
  missing_count: number
  missing_pct: number
  unique_count: number
  unique_count_exact: boolean
  is_constant: boolean
  is_identifier_candidate: boolean
  identifier_reason: string | null
  kind_reason: string
}

export interface TargetSuggestion {
  column: string
  confidence: 'high' | 'medium' | 'low'
  score: number
  reasons: string[]
}

export interface ColumnSelection {
  target_column: string | null
  feature_columns: string[] | null
}

export interface DatasetSchema {
  dataset_id: string
  row_count: number
  column_count: number
  profiled_rows: number
  columns: ColumnSchema[]
  target_suggestions: TargetSuggestion[]
  identifier_columns: string[]
  recommended_feature_columns: string[]
  selection: ColumnSelection
}

export interface NumericStats {
  count: number
  mean: number | null
  std: number | null
  min: number | null
  q1: number | null
  median: number | null
  q3: number | null
  max: number | null
  zero_count: number
  negative_count: number
  non_finite_count: number
}

export interface OutlierStats {
  method: 'iqr'
  applicable: boolean
  multiplier: number
  lower_fence: number | null
  upper_fence: number | null
  count: number | null
  pct: number | null
  low_count: number | null
  high_count: number | null
  note: string | null
}

export interface Histogram {
  bin_edges: number[]
  counts: number[]
}

export interface ValueCount {
  value: string
  count: number
  pct: number
}

export interface CategoricalStats {
  unique_count: number
  unique_count_exact: boolean
  mode: string | null
  mode_count: number | null
  mode_pct: number | null
  top_values: ValueCount[]
  other_count: number
  top_values_exact: boolean
  minority_pct: number | null
  imbalance_ratio: number | null
}

export interface ColumnProfile {
  name: string
  kind: ColumnKind
  kind_reason: string
  data_type: ColumnDataType
  count: number
  missing_count: number
  missing_pct: number
  unique_count: number
  unique_count_exact: boolean
  numeric: NumericStats | null
  outliers: OutlierStats | null
  histogram: Histogram | null
  categorical: CategoricalStats | null
}

export interface QualityAlert {
  code: string
  severity: 'info' | 'warning'
  message: string
  columns: string[]
}

export interface ProfileSummary {
  total_rows: number
  total_columns: number
  profiled_rows: number
  is_sample: boolean
  numerical_columns: number
  categorical_columns: number
  empty_columns: number
  total_cells: number
  missing_cells: number
  missing_cells_pct: number
  columns_with_missing: number
  columns_with_outliers: number
  outlier_values: number
}

export interface DuplicateStats {
  count: number
  pct: number
  rows_checked: number
  example_rows: number[]
}

export interface DatasetProfile {
  dataset_id: string
  summary: ProfileSummary
  duplicates: DuplicateStats
  alerts: QualityAlert[]
  notes: string[]
  columns: ColumnProfile[]
  column_offset: number
  column_limit: number
  total_columns: number
}

export interface PreviewColumn {
  name: string
  position: number
  kind: ColumnKind | null
  data_type: ColumnDataType | null
}

export interface DatasetPreview {
  dataset_id: string
  columns: PreviewColumn[]
  rows: (string | null)[][]
  offset: number
  limit: number
  total_rows: number
  column_offset: number
  column_limit: number
  total_columns: number
  max_cell_chars: number
}

// ---------------------------------------------------------------------------
// Requests
// ---------------------------------------------------------------------------

const BASE = '/datasets'

function query(params: Record<string, number | string | undefined>): string {
  const search = new URLSearchParams()
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined) search.set(key, String(value))
  }
  const text = search.toString()
  return text ? `?${text}` : ''
}

export const datasetsApi = {
  limits: (signal?: AbortSignal) => apiRequest<DatasetLimits>(`${BASE}/limits`, { signal }),
  overview: (signal?: AbortSignal) => apiRequest<DatasetOverview>(`${BASE}/overview`, { signal }),
  list: (page: number, pageSize: number, signal?: AbortSignal) =>
    apiRequest<DatasetPage>(`${BASE}${query({ page, page_size: pageSize })}`, { signal }),
  get: (id: string, signal?: AbortSignal) => apiRequest<DatasetDetail>(`${BASE}/${id}`, { signal }),
  schema: (id: string, signal?: AbortSignal) => apiRequest<DatasetSchema>(`${BASE}/${id}/schema`, { signal }),
  profile: (id: string, params: { columnOffset?: number; columnLimit?: number }, signal?: AbortSignal) =>
    apiRequest<DatasetProfile>(
      `${BASE}/${id}/profile${query({ column_offset: params.columnOffset, column_limit: params.columnLimit })}`,
      { signal, timeoutMs: 20_000 },
    ),
  preview: (
    id: string,
    params: { offset: number; limit: number; columnOffset: number; columnLimit?: number },
    signal?: AbortSignal,
  ) =>
    apiRequest<DatasetPreview>(
      `${BASE}/${id}/preview${query({
        offset: params.offset,
        limit: params.limit,
        column_offset: params.columnOffset,
        column_limit: params.columnLimit,
      })}`,
      { signal },
    ),
  saveSelection: (id: string, selection: { target_column: string | null; feature_columns: string[] }) =>
    apiRequest<ColumnSelection>(`${BASE}/${id}/selection`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(selection),
    }),
  clearSelection: (id: string) => apiRequest<null>(`${BASE}/${id}/selection`, { method: 'DELETE' }),
  remove: (id: string) => apiRequest<null>(`${BASE}/${id}`, { method: 'DELETE' }),
}

let limitsPromise: Promise<DatasetLimits> | null = null

/** Server-side limits change only on redeploy, so they are fetched once per page load. */
export function getLimits(): Promise<DatasetLimits> {
  limitsPromise ??= datasetsApi.limits().catch((cause: unknown) => {
    limitsPromise = null
    throw cause
  })
  return limitsPromise
}

// ---------------------------------------------------------------------------
// Upload (XMLHttpRequest, because fetch cannot report upload progress)
// ---------------------------------------------------------------------------

export interface UploadProgress {
  loaded: number
  total: number
}

export interface UploadHandle {
  promise: Promise<DatasetDetail>
  abort: () => void
}

export class UploadAbortedError extends Error {
  constructor() {
    super('Upload cancelled.')
    this.name = 'UploadAbortedError'
  }
}

/** Streams the raw file as the request body; the server validates as it receives. */
export function uploadDataset(
  file: File,
  contentType: string,
  callbacks: { onProgress?: (progress: UploadProgress) => void; onUploaded?: () => void } = {},
): UploadHandle {
  const xhr = new XMLHttpRequest()
  const url = `${env.apiBaseUrl}${env.apiV1Prefix}${BASE}${query({ filename: file.name })}`

  const promise = new Promise<DatasetDetail>((resolve, reject) => {
    xhr.open('POST', url)
    xhr.setRequestHeader('Content-Type', contentType)
    xhr.setRequestHeader('Accept', 'application/json')
    xhr.responseType = 'text'

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) callbacks.onProgress?.({ loaded: event.loaded, total: event.total })
    }
    xhr.upload.onload = () => callbacks.onUploaded?.()

    xhr.onload = () => {
      let body: unknown = null
      try {
        body = xhr.responseText ? JSON.parse(xhr.responseText) : null
      } catch {
        body = null
      }
      if (xhr.status >= 200 && xhr.status < 300 && body) {
        resolve(body as DatasetDetail)
        return
      }
      const error = (body as { error?: { code?: string; message?: string; request_id?: string } } | null)?.error
      reject(
        new ApiError(
          error?.message ?? `Upload failed with status ${xhr.status}.`,
          xhr.status,
          error?.code ?? 'http_error',
          error?.request_id ?? xhr.getResponseHeader('X-Request-ID'),
        ),
      )
    }
    xhr.onerror = () =>
      reject(
        new ApiError(
          'The upload could not be completed. Check your connection and that the API is reachable.',
          0,
          'network_error',
          null,
        ),
      )
    xhr.onabort = () => reject(new UploadAbortedError())
    xhr.send(file)
  })

  return { promise, abort: () => xhr.abort() }
}
