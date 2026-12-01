import { Boxes, Trash2 } from 'lucide-react'
import { Link } from 'react-router'

import { EmptyState } from '@/components/common/empty-state'
import { ErrorState, LoadingRows, SectionCard } from '@/components/common/feedback'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import type { ApiError } from '@/lib/api/client'
import { formatDateTime } from '@/lib/format'

import { HEADLINE_METRICS, METRICS, formatMetric, modelsApi, type AlgorithmSpec, type RegisteredModel } from '../api'
import { ConfirmDialog } from './confirm-dialog'

export function RegistryPanel({
  models,
  loading,
  error,
  algorithms,
  onChanged,
  onRetry,
}: {
  models: RegisteredModel[] | null
  loading: boolean
  error: ApiError | null
  algorithms: AlgorithmSpec[]
  onChanged: () => void
  onRetry: () => void
}) {
  const algorithmName = (id: string) => algorithms.find((a) => a.id === id)?.name ?? id
  return (
    <SectionCard title="Registered models" description="Version history of every registered model, newest version first.">
      {error && !models ? (
        <ErrorState error={error} onRetry={onRetry} what="registered models" />
      ) : !models && loading ? (
        <LoadingRows rows={3} />
      ) : !models || models.length === 0 ? (
        <EmptyState icon={Boxes} title="No registered models" description="Register a completed training run to create version 1 of a model." />
      ) : (
        <div className="space-y-6">
          {models.map((model) => {
            const headline = HEADLINE_METRICS[model.task_type]
            return (
              <section key={model.id} aria-labelledby={`model-${model.id}`} className="rounded-lg border">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b px-4 py-3">
                  <div className="flex flex-wrap items-center gap-2">
                    <h3 id={`model-${model.id}`} className="font-semibold">
                      {model.name}
                    </h3>
                    <Badge variant="outline" className="capitalize">
                      {model.task_type}
                    </Badge>
                    <span className="text-sm text-muted-foreground">
                      {model.version_count} version{model.version_count === 1 ? '' : 's'}
                      {model.latest_version !== null && ` · latest v${model.latest_version}`}
                    </span>
                  </div>
                  <ConfirmDialog
                    title={`Delete registered model “${model.name}”?`}
                    description="All of its versions are removed from the registry. The underlying training runs and their artifacts are kept."
                    confirmLabel="Delete model"
                    onConfirm={async () => {
                      await modelsApi.deleteModel(model.id)
                      onChanged()
                    }}
                    trigger={
                      <Button size="sm" variant="ghost">
                        <Trash2 aria-hidden />
                        Delete model
                      </Button>
                    }
                  />
                </div>
                {model.versions.length === 0 ? (
                  <p className="px-4 py-3 text-sm text-muted-foreground">No versions.</p>
                ) : (
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead className="pl-4">Version</TableHead>
                        <TableHead>Training run</TableHead>
                        {headline.map((metric) => (
                          <TableHead key={metric} className="text-right">
                            Test {METRICS[metric].label}
                          </TableHead>
                        ))}
                        <TableHead>Registered</TableHead>
                        <TableHead className="pr-4 text-right">
                          <span className="sr-only">Actions</span>
                        </TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {model.versions.map((version, index) => (
                        <TableRow key={version.id}>
                          <TableCell className="pl-4 font-medium">
                            v{version.version}
                            {index === 0 && (
                              <Badge variant="outline" className="ml-2">
                                latest
                              </Badge>
                            )}
                          </TableCell>
                          <TableCell className="max-w-72">
                            <Link to={`/models/runs/${version.run.id}`} className="block truncate hover:underline">
                              {version.run.name}
                            </Link>
                            <span className="block truncate text-xs text-muted-foreground">
                              {algorithmName(version.run.algorithm)} · {version.run.dataset_name}
                              {version.description && ` · ${version.description}`}
                            </span>
                          </TableCell>
                          {headline.map((metric) => (
                            <TableCell key={metric} className="text-right tabular-nums">
                              {formatMetric(metric, version.run.test_metrics?.[metric])}
                            </TableCell>
                          ))}
                          <TableCell className="whitespace-nowrap text-muted-foreground">{formatDateTime(version.created_at)}</TableCell>
                          <TableCell className="pr-4 text-right">
                            <ConfirmDialog
                              title={`Remove ${model.name} v${version.version}?`}
                              description="The version is removed from the registry; its training run and artifact are kept."
                              confirmLabel="Remove version"
                              onConfirm={async () => {
                                await modelsApi.deleteVersion(model.id, version.version)
                                onChanged()
                              }}
                              trigger={
                                <Button size="icon-sm" variant="ghost" aria-label={`Remove version ${version.version}`}>
                                  <Trash2 aria-hidden />
                                </Button>
                              }
                            />
                          </TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                )}
              </section>
            )
          })}
        </div>
      )}
    </SectionCard>
  )
}
