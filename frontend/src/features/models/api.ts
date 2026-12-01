import { apiRequest } from '@/lib/api/client'

// Types mirror backend/app/schemas/model.py

export type TaskType = 'classification' | 'regression'
export type RunStatus = 'queued' | 'running' | 'completed' | 'failed'
export type SplitStrategy = 'random' | 'chronological'
export type ClassWeighting = 'none' | 'balanced'

export interface HyperparameterSpec {
  name: string
  label: string
  type: 'int' | 'float' | 'bool' | 'choice'
  default: number | string | boolean | null
  minimum: number | null
  maximum: number | null
  choices: string[] | null
  nullable: boolean
  description: string
}

export interface AlgorithmSpec {
  id: string
  name: string
  task_type: TaskType
  description: string
  supports_class_weighting: boolean
  hyperparameters: HyperparameterSpec[]
}

export interface TrainingOptions {
  dataset_id: string
  suggested_task_type: TaskType | null
  task_type_reason: string
  target_column: string | null
  feature_columns: string[]
  time_column_candidates: { name: string; reason: string }[]
  selection_saved: boolean
}

export interface SplitConfig {
  strategy: SplitStrategy
  train_fraction: number
  validation_fraction: number
  test_fraction: number
  stratify: boolean
  time_column: string | null
}

export interface TrainingRequest {
  dataset_id: string
  name?: string
  task_type: TaskType
  algorithm: string
  target_column: string
  feature_columns: string[]
  hyperparameters: Record<string, number | string | boolean | null>
  split: SplitConfig
  class_weighting: ClassWeighting
  positive_class: string | null
  random_seed: number
}

/** Metrics for one split; keys depend on the task type. */
export type SplitMetrics = Record<string, number | string | null>

export interface RunSummary {
  id: string
  name: string
  dataset_id: string | null
  dataset_name: string
  task_type: TaskType
  algorithm: string
  target_column: string
  status: RunStatus
  progress_stage: string | null
  error_message: string | null
  random_seed: number
  created_at: string
  started_at: string | null
  completed_at: string | null
  training_ms: number | null
  test_metrics: SplitMetrics | null
  registered_as: string | null
}

export interface RunDetail extends RunSummary {
  dataset_sha256: string
  feature_columns: string[]
  hyperparameters: Record<string, number | string | boolean | null>
  split_config: SplitConfig
  class_weighting: ClassWeighting
  positive_class: string | null
  warnings: string[]
  split_sizes: {
    train: number
    validation: number
    test: number
    rows_used: number
    rows_dropped_missing_target: number
    rows_dropped_missing_time: number
  } | null
  metrics: Partial<Record<'train' | 'validation' | 'test' | 'baseline_test', SplitMetrics>> | null
  details: {
    label_classes: string[] | null
    positive_class: string | null
    confusion_matrices?: Record<string, number[][]>
    class_distribution?: Record<string, number[]>
    feature_importances: { feature: string; importance: number }[]
    importance_method: string
  } | null
  artifact_key: string | null
  artifact_size_bytes: number | null
  artifact_sha256: string | null
  environment: Record<string, string> | null
  updated_at: string
}

export interface RunPage {
  items: RunSummary[]
  total: number
  page: number
  page_size: number
  pages: number
}

export interface ModelsOverview {
  total_runs: number
  queued_runs: number
  running_runs: number
  completed_runs: number
  failed_runs: number
  registered_models: number
  model_versions: number
}

export interface ComparedRun {
  id: string
  name: string
  algorithm: string
  dataset_name: string
  target_column: string
  feature_count: number
  class_weighting: ClassWeighting
  split_strategy: SplitStrategy
  random_seed: number
  metrics: Record<'validation' | 'test' | 'train' | 'baseline_test', SplitMetrics | null>
  registered_as: string | null
}

export interface RunComparison {
  task_type: TaskType
  metric_names: string[]
  lower_is_better: string[]
  runs: ComparedRun[]
  notes: string[]
}

export interface ModelVersion {
  id: string
  version: number
  description: string | null
  created_at: string
  run: RunSummary
}

export interface RegisteredModel {
  id: string
  name: string
  task_type: TaskType
  description: string | null
  created_at: string
  updated_at: string
  version_count: number
  latest_version: number | null
  versions: ModelVersion[]
}

const BASE = '/models'

export const modelsApi = {
  algorithms: (signal?: AbortSignal) => apiRequest<AlgorithmSpec[]>(`${BASE}/algorithms`, { signal }),
  options: (datasetId: string, signal?: AbortSignal) =>
    apiRequest<TrainingOptions>(`${BASE}/training-options?dataset_id=${datasetId}`, { signal }),
  overview: (signal?: AbortSignal) => apiRequest<ModelsOverview>(`${BASE}/overview`, { signal }),
  train: (body: TrainingRequest) =>
    apiRequest<RunDetail>(`${BASE}/runs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  runs: (page: number, pageSize: number, signal?: AbortSignal) =>
    apiRequest<RunPage>(`${BASE}/runs?page=${page}&page_size=${pageSize}`, { signal }),
  run: (id: string, signal?: AbortSignal) => apiRequest<RunDetail>(`${BASE}/runs/${id}`, { signal }),
  deleteRun: (id: string) => apiRequest<null>(`${BASE}/runs/${id}`, { method: 'DELETE' }),
  compare: (ids: string[], signal?: AbortSignal) =>
    apiRequest<RunComparison>(`${BASE}/runs/compare?${ids.map((id) => `run_id=${id}`).join('&')}`, { signal }),
  registry: (signal?: AbortSignal) =>
    apiRequest<{ items: RegisteredModel[]; total: number }>(`${BASE}/registry`, { signal }),
  register: (body: { run_id: string; model_name: string; description?: string }) =>
    apiRequest<ModelVersion>(`${BASE}/registry`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  deleteVersion: (modelId: string, version: number) =>
    apiRequest<null>(`${BASE}/registry/${modelId}/versions/${version}`, { method: 'DELETE' }),
  deleteModel: (modelId: string) => apiRequest<null>(`${BASE}/registry/${modelId}`, { method: 'DELETE' }),
}

// ---------------------------------------------------------------------------
// Presentation metadata
// ---------------------------------------------------------------------------

export interface MetricMeta {
  label: string
  /** Shown as a percentage when true (0..1 scores). */
  ratio: boolean
  lowerIsBetter: boolean
  description: string
}

export const METRICS: Record<string, MetricMeta> = {
  accuracy: { label: 'Accuracy', ratio: true, lowerIsBetter: false, description: 'Share of correct predictions.' },
  balanced_accuracy: {
    label: 'Balanced accuracy',
    ratio: true,
    lowerIsBetter: false,
    description: 'Mean recall across classes; robust to imbalance.',
  },
  precision: { label: 'Precision', ratio: true, lowerIsBetter: false, description: 'Of predicted positives, the share that are positive.' },
  recall: { label: 'Recall', ratio: true, lowerIsBetter: false, description: 'Of actual positives, the share that were found.' },
  f1: { label: 'F1', ratio: true, lowerIsBetter: false, description: 'Harmonic mean of precision and recall.' },
  roc_auc: { label: 'ROC-AUC', ratio: true, lowerIsBetter: false, description: 'Ranking quality across all thresholds.' },
  average_precision: {
    label: 'PR-AUC (avg. precision)',
    ratio: true,
    lowerIsBetter: false,
    description: 'Precision-recall area; informative for rare positives.',
  },
  log_loss: { label: 'Log loss', ratio: false, lowerIsBetter: true, description: 'Penalises confident wrong probabilities.' },
  mae: { label: 'MAE', ratio: false, lowerIsBetter: true, description: 'Mean absolute error, in target units.' },
  rmse: { label: 'RMSE', ratio: false, lowerIsBetter: true, description: 'Root mean squared error, in target units.' },
  r2: { label: 'R²', ratio: false, lowerIsBetter: false, description: 'Share of target variance explained (1 is perfect).' },
}

export const HEADLINE_METRICS: Record<TaskType, string[]> = {
  classification: ['f1', 'roc_auc'],
  regression: ['rmse', 'r2'],
}

export const STAGE_LABEL: Record<string, string> = {
  loading_data: 'Loading data',
  splitting: 'Splitting',
  checking_leakage: 'Checking for leakage',
  fitting: 'Fitting model',
  evaluating: 'Evaluating',
  saving_artifact: 'Saving artifact',
}

export function formatMetric(name: string, value: number | string | null | undefined): string {
  if (value === null || value === undefined || typeof value === 'string') return '—'
  const meta = METRICS[name]
  if (meta?.ratio) return `${(value * 100).toFixed(2)}%`
  const magnitude = Math.abs(value)
  return value.toLocaleString(undefined, { maximumFractionDigits: magnitude >= 100 ? 2 : 4 })
}
