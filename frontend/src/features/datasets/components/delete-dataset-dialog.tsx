import { LoaderCircle, Trash2 } from 'lucide-react'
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

import { datasetsApi, type DatasetSummary } from '../api'
import { formatInteger } from '@/lib/format'

/** Deletion requires typing the dataset name, so a stray click cannot delete data. */
export function DeleteDatasetDialog({
  dataset,
  onDeleted,
  trigger,
}: {
  dataset: Pick<DatasetSummary, 'id' | 'name' | 'original_filename' | 'row_count'>
  onDeleted: () => void
  trigger: ReactNode
}) {
  const [open, setOpen] = useState(false)
  const [confirmation, setConfirmation] = useState('')
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const confirmed = confirmation.trim() === dataset.name

  const reset = (next: boolean) => {
    if (pending) return
    setOpen(next)
    if (!next) {
      setConfirmation('')
      setError(null)
    }
  }

  const remove = async () => {
    setPending(true)
    setError(null)
    try {
      await datasetsApi.remove(dataset.id)
      setOpen(false)
      onDeleted()
    } catch (cause) {
      if (cause instanceof ApiError && cause.status === 404) {
        // Already gone (e.g. deleted in another tab): treat as success.
        setOpen(false)
        onDeleted()
        return
      }
      setError(cause instanceof ApiError ? cause.message : 'The dataset could not be deleted.')
    } finally {
      setPending(false)
    }
  }

  return (
    <AlertDialog open={open} onOpenChange={reset}>
      <AlertDialogTrigger asChild>{trigger}</AlertDialogTrigger>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>Delete “{dataset.name}”?</AlertDialogTitle>
          <AlertDialogDescription>
            This permanently removes the stored file ({dataset.original_filename}, {formatInteger(dataset.row_count)}{' '}
            rows), its profile and the saved target/feature selection. This cannot be undone.
          </AlertDialogDescription>
        </AlertDialogHeader>
        <form
          className="space-y-2"
          onSubmit={(event) => {
            event.preventDefault()
            if (confirmed && !pending) void remove()
          }}
        >
          <label htmlFor={`confirm-${dataset.id}`} className="text-sm">
            Type <span className="font-mono font-medium">{dataset.name}</span> to confirm
          </label>
          <Input
            id={`confirm-${dataset.id}`}
            value={confirmation}
            autoComplete="off"
            onChange={(event) => setConfirmation(event.target.value)}
            disabled={pending}
          />
          {error && (
            <p role="alert" className="text-sm text-destructive">
              {error}
            </p>
          )}
          <AlertDialogFooter className="pt-2">
            <AlertDialogCancel disabled={pending}>Cancel</AlertDialogCancel>
            <Button type="submit" variant="destructive" disabled={!confirmed || pending}>
              {pending ? <LoaderCircle className="animate-spin" aria-hidden /> : <Trash2 aria-hidden />}
              Delete dataset
            </Button>
          </AlertDialogFooter>
        </form>
      </AlertDialogContent>
    </AlertDialog>
  )
}
