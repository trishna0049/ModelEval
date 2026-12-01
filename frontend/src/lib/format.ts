const integer = new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 })
const compact = new Intl.NumberFormat(undefined, { notation: 'compact', maximumFractionDigits: 1 })
const dateTime = new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' })

export function formatInteger(value: number): string {
  return integer.format(value)
}

export function formatCompact(value: number): string {
  return Math.abs(value) < 10_000 ? integer.format(value) : compact.format(value)
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  const units = ['KB', 'MB', 'GB', 'TB']
  let value = bytes / 1024
  let unit = 0
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024
    unit += 1
  }
  return `${value.toFixed(value >= 100 ? 0 : 1)} ${units[unit]}`
}

export function formatPct(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined) return '—'
  if (value === 0) return '0%'
  if (Math.abs(value) < 10 ** -digits) return `<${10 ** -digits}%`
  return `${value.toFixed(digits)}%`
}

/** Statistics: fixed precision for ordinary magnitudes, scientific for extremes. */
export function formatStat(value: number | null | undefined): string {
  if (value === null || value === undefined) return '—'
  if (value === 0) return '0'
  const magnitude = Math.abs(value)
  if (magnitude >= 1e9 || magnitude < 1e-4) return value.toExponential(3)
  if (Number.isInteger(value)) return integer.format(value)
  const digits = magnitude >= 1000 ? 2 : magnitude >= 1 ? 4 : 6
  return value.toLocaleString(undefined, { maximumFractionDigits: digits })
}

export function formatDateTime(iso: string): string {
  return dateTime.format(new Date(iso))
}

export function formatRelative(iso: string): string {
  const seconds = Math.round((Date.now() - new Date(iso).getTime()) / 1000)
  const rtf = new Intl.RelativeTimeFormat(undefined, { numeric: 'auto' })
  if (Math.abs(seconds) < 60) return rtf.format(-seconds, 'second')
  const minutes = Math.round(seconds / 60)
  if (Math.abs(minutes) < 60) return rtf.format(-minutes, 'minute')
  const hours = Math.round(minutes / 60)
  if (Math.abs(hours) < 24) return rtf.format(-hours, 'hour')
  return rtf.format(-Math.round(hours / 24), 'day')
}

export function delimiterLabel(delimiter: string): string {
  return { ',': 'Comma', ';': 'Semicolon', '\t': 'Tab', '|': 'Pipe' }[delimiter] ?? delimiter
}
