import { LoaderCircle } from 'lucide-react'
import { useState, type ReactNode } from 'react'

import {
  AlertDialog,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from '@/components/ui/alert-dialog'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { ApiError } from '@/lib/api/client'

import { modelsApi, type ModelVersion, type RegisteredModel, type RunSummary } from '../api'

/** Register a completed run as the next version of a new or existing model. */
export function RegisterDialog({
  run,
  models,
  trigger,
  onRegistered,
}: {
  run: Pick<RunSummary, 'id' | 'name' | 'task_type'>
  models: RegisteredModel[]
  trigger: ReactNode
  onRegistered: (version: ModelVersion) => void
}) {
  const compatible = models.filter((model) => model.task_type === run.task_type)
  const [open, setOpen] = useState(false)
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const existing = compatible.find((model) => model.name.toLowerCase() === name.trim().toLowerCase())

  const submit = async () => {
    setPending(true)
    setError(null)
    try {
      const version = await modelsApi.register({
        run_id: run.id,
        model_name: name.trim(),
        description: description.trim() || undefined,
      })
      setOpen(false)
      onRegistered(version)
    } catch (cause) {
      setError(cause instanceof ApiError ? cause.message : 'The run could not be registered.')
    } finally {
      setPending(false)
    }
  }

  return (
    <AlertDialog
      open={open}
      onOpenChange={(next) => {
        if (pending) return
        setOpen(next)
        if (!next) setError(null)
      }}
    >
      <AlertDialogTrigger asChild>{trigger}</AlertDialogTrigger>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>Register “{run.name}”</AlertDialogTitle>
          <AlertDialogDescription>
            Registering adds this run’s artifact to the model registry as a new version. Pick an existing{' '}
            {run.task_type} model to add a version, or type a new name.
          </AlertDialogDescription>
        </AlertDialogHeader>
        <form
          className="space-y-3"
          onSubmit={(event) => {
            event.preventDefault()
            if (name.trim() && !pending) void submit()
          }}
        >
          <div className="space-y-1.5">
            <label htmlFor={`register-${run.id}`} className="text-sm font-medium">
              Model name
            </label>
            <Input
              id={`register-${run.id}`}
              list={`register-models-${run.id}`}
              maxLength={100}
              value={name}
              autoComplete="off"
              placeholder="e.g. fraud-detector"
              onChange={(event) => setName(event.target.value)}
            />
            <datalist id={`register-models-${run.id}`}>
              {compatible.map((model) => (
                <option key={model.id} value={model.name} />
              ))}
            </datalist>
            <p className="text-xs text-muted-foreground">
              {name.trim()
                ? existing
                  ? `Will become version ${(existing.latest_version ?? 0) + 1} of ${existing.name}.`
                  : 'Creates a new registered model (version 1).'
                : 'Letters, digits, spaces, “.”, “_” or “-”.'}
            </p>
          </div>
          <div className="space-y-1.5">
            <label htmlFor={`register-desc-${run.id}`} className="text-sm font-medium">
              Notes (optional)
            </label>
            <Input
              id={`register-desc-${run.id}`}
              maxLength={2000}
              value={description}
              onChange={(event) => setDescription(event.target.value)}
            />
          </div>
          {error && (
            <p role="alert" className="text-sm text-destructive">
              {error}
            </p>
          )}
          <AlertDialogFooter className="pt-1">
            <AlertDialogCancel disabled={pending}>Cancel</AlertDialogCancel>
            <Button type="submit" disabled={!name.trim() || pending}>
              {pending && <LoaderCircle className="animate-spin" aria-hidden />}
              Register version
            </Button>
          </AlertDialogFooter>
        </form>
      </AlertDialogContent>
    </AlertDialog>
  )
}
