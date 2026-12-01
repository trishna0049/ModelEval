import { apiRequest } from '@/lib/api/client'

// Types mirror backend/app/schemas/monitoring.py and the stored report structures.

export type Severity = 'none' | 'low' | 'moderate' | 'high' | 'critical'
export type MonitoringStatus = 'queued' | 'running' | 'completed' | 'failed'
export type FeatureStatus =
  | 'no_drift'
  | 'drift'
  | 'significant_negligible'
  | 'not_significant'
  | 'drift_unconfirmed'
  | 'insufficient_data'

export interface PsiThresholds {
  low: number
  moderate: number
  high: number
  critical: number
}

export interface DriftConfig {
  methods: { ks: boolean; chi_square: boolean; jensen_shannon: boolean }
  significance_level: number
  multiple_testing: 'benjamini_hochberg' | 'none'
  psi_bins: number
  psi_thresholds: PsiThresholds
  js_threshold: number
  feature_thresholds: Record<string, PsiThresholds>
  min_sample_size: number
  overall_drift_share: number
  missing_rate_threshold: number
  new_category_share_threshold: number
  max_categories: number
  histogram_bins: number
  include_target: boolean
  include_identifiers: boolean
  sequential: {
    enabled: boolean
    order_column: string | null
    confirm_file_order: boolean
    batch_size: number
    delta: number
    threshold: number
    min_batches: number
  }
  performance: { ratio_tolerance: number; error_tolerance: number; min_labelled_rows: number; bootstrap_resamples: number }
  random_seed: number
}

export interface SchemaColumn {
  name: string
  role: 'feature' | 'target' | 'identifier' | 'order' | 'extra'
  reference_type: string | null
  production_type: string | null
  status: 'compatible' | 'warning' | 'missing_in_production' | 'missing_in_reference' | 'type_mismatch' | 'excluded' | 'extra'
  reference_missing_rate: number | null
  production_missing_rate: number | null
  message: string | null
}

export interface SchemaReport {
  status: 'compatible' | 'compatible_with_warnings' | 'incompatible'
  columns: SchemaColumn[]
  features_to_analyse: string[]
  excluded_features: string[]
  missing_features: string[]
  extra_columns: string[]
  type_mismatches: string[]
  labels_available: boolean
  predictions_possible: boolean
  reference_rows: number
  production_rows: number
  issues: string[]
  warnings: string[]
}

export interface ValidationResult {
  schema: SchemaReport
  reference_dataset: { id: string; name: string; is_training_dataset: boolean }
  production_dataset: { id: string; name: string }
  model: { name: string; version: number; task_type: string; target_column: string; feature_columns: string[] }
}

export interface HealthEntry {
  status: string
  severity?: Severity | null
  evidence?: string | null
  reason?: string | null
}

export interface RunSummaryBlock {
  features_analysed: number
  features_with_drift: number
  features_significant: number
  high_severity_features: string[]
  overall_severity: Severity | null
  overall_assessment: string
  schema_status: string
  data_drift: HealthEntry
  prediction_drift: HealthEntry
  concept_drift: HealthEntry
  performance: HealthEntry
}

export interface FullSummary extends RunSummaryBlock {
  model: { name: string; version: number }
  insufficient_features: string[]
  new_category_features: string[]
  missing_rate_features: string[]
  recommendations: { kind: string; text: string }[]
  methods: { numerical: string[]; categorical: string[]; multiple_testing: string; sequential: string | null }
  sampling: { reference_rows_used: number; production_rows_used: number; reference_sampled: boolean; production_sampled: boolean; max_rows: number }
}

export interface MonitoringRunSummary {
  id: string
  name: string
  status: MonitoringStatus
  progress_stage: string | null
  error_message: string | null
  registered_model_id: string | null
  model_name: string
  model_version: number
  reference_dataset_id: string | null
  reference_dataset_name: string
  production_dataset_id: string | null
  production_dataset_name: string
  created_at: string
  completed_at: string | null
  duration_ms: number | null
  summary: RunSummaryBlock | null
}

export interface FeatureRow {
  name: string
  kind: 'numerical' | 'categorical'
  data_type: string
  reference_size: number
  production_size: number
  primary_test: 'ks' | 'chi_square' | null
  statistic: number | null
  p_value: number | null
  adjusted_p_value: number | null
  test_valid: boolean | null
  psi: number | null
  js_divergence: number | null
  ks_statistic: number | null
  cramers_v: number | null
  js_flag: boolean
  significant: boolean | null
  severity: Severity | null
  status: FeatureStatus
  practical_drift: boolean
  missing_rate_change: number | null
  missing_rate_flag: boolean
  new_category_count?: number
  new_category_flag: boolean
}

export interface FeatureReport extends FeatureRow {
  reference_missing_rate: number
  production_missing_rate: number
  explanation: string
  thresholds: PsiThresholds
  significance_level: number
  multiple_testing: string
  js_threshold: number
  test_note?: string | null
  degrees_of_freedom?: number | null
  reference_stats?: Record<string, number | null>
  production_stats?: Record<string, number | null>
  mean_shift_sd?: number | null
  std_ratio?: number | null
  histogram?: { bin_edges: number[]; reference: number[]; production: number[] }
  psi_bins?: { labels: string[]; reference: number[]; production: number[]; contributions: number[] }
  categories?: { values: string[]; reference: number[]; production: number[]; contributions: number[]; is_new: boolean[]; total_categories: number }
  new_categories?: { value: string; production_count: number; production_share: number }[]
  missing_categories?: string[]
}

export interface PredictionDrift {
  status: string
  severity: Severity | null
  reference_rows: number
  production_rows: number
  outputs: FeatureReport[]
  class_changes?: { class: string; reference_share: number; production_share: number; change: number; reference_mean_probability: number; production_mean_probability: number }[]
  positive_class?: string | null
  mean_change?: number
  variance_ratio?: number | null
  note: string
}

export interface PerformanceResult {
  status: 'stable' | 'degraded' | 'improved' | 'insufficient_data'
  labelled_rows: number
  unlabelled_rows: number
  notes: string[]
  message?: string
  primary_metric?: string
  primary_value?: number | null
  reference_value?: number | null
  confidence_interval?: [number, number] | null
  lower_is_better?: boolean
  metrics?: Record<string, number | string | null>
  comparison?: { metric: string; reference: number; production: number; change: number }[]
  reason?: string
  matched_rows?: number
  evaluated_at?: string
}

export interface SequentialStream {
  name: string
  kind?: string
  batch_values: (number | null)[]
  statistic: number[]
  detections: { batch: number; start_row: number; end_row: number; order_value: string | null; direction: string }[]
  sufficient: boolean
}

export interface SequentialResult {
  enabled: boolean
  order: string
  batch_size: number
  batches: number
  sufficient: boolean
  noise_sd: number
  config: DriftConfig['sequential']
  streams: SequentialStream[]
  affected: string[]
  note: string
}

export interface LabelEvaluation {
  id: string
  labels_dataset_id: string | null
  labels_dataset_name: string
  labels_dataset_sha256: string
  label_column: string
  join_column: string | null
  created_at: string
  result: PerformanceResult
}

export interface MonitoringRunDetail extends Omit<MonitoringRunSummary, 'summary'> {
  summary: FullSummary | null
  training_run_id: string | null
  reference_dataset_sha256: string
  production_dataset_sha256: string
  config: DriftConfig
  schema_report: SchemaReport | null
  prediction_drift: PredictionDrift | null
  performance: PerformanceResult | null
  sequential: SequentialResult | null
  label_evaluations: LabelEvaluation[]
  started_at: string | null
}

export interface MonitoringRunPage {
  items: MonitoringRunSummary[]
  total: number
  page: number
  page_size: number
  pages: number
}

export interface MonitoringOverview {
  total_runs: number
  completed_runs: number
  active_runs: number
  failed_runs: number
  models_monitored: number
  features_analysed: number
  features_with_drift: number
  high_severity_alerts: number
  latest: MonitoringRunSummary | null
}

export interface RunComparison {
  runs: (MonitoringRunSummary & { config_alpha: number })[]
  features: { name: string; values: ({ psi: number | null; js_divergence: number | null; ks_statistic: number | null; adjusted_p_value: number | null; severity: Severity | null; status: FeatureStatus } | null)[] }[]
  notes: string[]
}

export interface MonitoringTarget {
  registered_model_id: string
  version: number
  reference_dataset_id?: string | null
  production_dataset_id: string
}

const BASE = '/monitoring'
const json = (body: unknown) => ({ headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })

export const monitoringApi = {
  config: (signal?: AbortSignal) =>
    apiRequest<{ config: DriftConfig; source: 'defaults' | 'saved'; updated_at: string | null }>(`${BASE}/config`, { signal }),
  saveConfig: (config: DriftConfig) =>
    apiRequest<{ config: DriftConfig; source: string }>(`${BASE}/config`, { method: 'PUT', ...json(config) }),
  validate: (target: MonitoringTarget, config: DriftConfig) =>
    apiRequest<ValidationResult>(`${BASE}/validate`, { method: 'POST', ...json({ ...target, config }) }),
  start: (body: MonitoringTarget & { name?: string; config: DriftConfig; allow_partial_schema: boolean }) =>
    apiRequest<MonitoringRunDetail>(`${BASE}/runs`, { method: 'POST', ...json(body) }),
  overview: (signal?: AbortSignal) => apiRequest<MonitoringOverview>(`${BASE}/overview`, { signal }),
  runs: (params: { page: number; pageSize: number; modelId?: string; version?: number }, signal?: AbortSignal) => {
    const search = new URLSearchParams({ page: String(params.page), page_size: String(params.pageSize) })
    if (params.modelId) search.set('registered_model_id', params.modelId)
    if (params.version) search.set('version', String(params.version))
    return apiRequest<MonitoringRunPage>(`${BASE}/runs?${search}`, { signal })
  },
  run: (id: string, signal?: AbortSignal) => apiRequest<MonitoringRunDetail>(`${BASE}/runs/${id}`, { signal, timeoutMs: 20_000 }),
  features: (id: string, signal?: AbortSignal) =>
    apiRequest<{ run_id: string; features: FeatureRow[]; total: number }>(`${BASE}/runs/${id}/features?sort=severity`, { signal }),
  feature: (id: string, name: string, signal?: AbortSignal) =>
    apiRequest<FeatureReport>(`${BASE}/runs/${id}/features/${encodeURIComponent(name)}`, { signal }),
  compare: (ids: string[], signal?: AbortSignal) =>
    apiRequest<RunComparison>(`${BASE}/runs/compare?${ids.map((id) => `run_id=${id}`).join('&')}`, { signal }),
  submitLabels: (id: string, body: { labels_dataset_id: string; label_column?: string; join_column?: string }) =>
    apiRequest<LabelEvaluation>(`${BASE}/runs/${id}/labels`, { method: 'POST', timeoutMs: 120_000, ...json(body) }),
}

// ---------------------------------------------------------------------------
// Presentation helpers
// ---------------------------------------------------------------------------

export const SEVERITY_LABEL: Record<Severity, string> = {
  none: 'No drift',
  low: 'Low',
  moderate: 'Moderate',
  high: 'High',
  critical: 'Critical',
}

export const FEATURE_STATUS_LABEL: Record<FeatureStatus, string> = {
  no_drift: 'No drift',
  drift: 'Drift',
  significant_negligible: 'Significant, negligible',
  not_significant: 'Not significant',
  drift_unconfirmed: 'Unconfirmed',
  insufficient_data: 'Insufficient data',
}

export const HEALTH_LABEL: Record<string, string> = {
  no_drift: 'No drift',
  minor_drift: 'Minor drift',
  drift: 'Drift detected',
  insufficient_data: 'Insufficient data',
  unavailable: 'Unavailable',
  no_evidence: 'No evidence',
  inconclusive: 'Inconclusive',
  evidence: 'Evidence found',
  stable: 'Stable',
  degraded: 'Degraded',
  improved: 'Improved',
}

export const STAGE_LABEL: Record<string, string> = {
  loading: 'Loading data',
  feature_drift: 'Testing features',
  prediction_drift: 'Comparing predictions',
  performance: 'Measuring performance',
  sequential: 'Sequential detection',
  report: 'Writing report',
}

export function formatP(value: number | null | undefined): string {
  if (value === null || value === undefined) return '—'
  if (value === 0) return '< 1e-300'
  if (value < 0.0001) return value.toExponential(1)
  return value.toFixed(4)
}

export function formatScore(value: number | null | undefined, digits = 3): string {
  return value === null || value === undefined ? '—' : value.toFixed(digits)
}
