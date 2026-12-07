import type { Cell } from './api'

// "late_delivery_rate_pct" -> "Late delivery rate pct"
export function humanize(column: string): string {
  const words = column.replace(/_/g, ' ').trim()
  return words.charAt(0).toUpperCase() + words.slice(1)
}

// IDs and years read better without thousands separators.
function isIdentifier(column: string): boolean {
  return /(^|_)id$/i.test(column) || /^year$/i.test(column)
}

const numberFormat = new Intl.NumberFormat('en-IN', { maximumFractionDigits: 2 })

export function formatCell(value: Cell, column: string): string {
  if (value === null) return '—'
  if (typeof value === 'number') {
    return isIdentifier(column) ? String(value) : numberFormat.format(value)
  }
  if (typeof value === 'boolean') return value ? 'Yes' : 'No'
  // ISO timestamps: show date and minutes, not seconds and the "T".
  if (/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}/.test(value)) return value.slice(0, 16).replace('T', ' ')
  return value
}

export function isNumericColumn(rows: Cell[][], index: number): boolean {
  return rows.length > 0 && rows.every((row) => row[index] === null || typeof row[index] === 'number')
}
