import type { Cell } from './api'

const isPercent = (column: string) => /_(pct|percent|percentage)$/i.test(column)
const isRupees = (column: string) => /(^|_)inr(_|$)/i.test(column)
// IDs and years read better without thousands separators.
const isIdentifier = (column: string) => /(^|_)(id|year)$/i.test(column)

// "late_delivery_rate_pct" -> "Late delivery rate"; the cells carry the % sign.
// "freight_cost_inr" -> "Freight cost"; "inr_per_tonne" -> "₹ per tonne".
export function humanize(column: string): string {
  const words = column
    .replace(/_(pct|percent|percentage|inr)$/i, '')
    .replace(/(^|_)inr(?=_)/i, '$1₹')
    .replace(/_/g, ' ')
    .trim()
  return words.charAt(0).toUpperCase() + words.slice(1)
}

const number = new Intl.NumberFormat('en-IN', { maximumFractionDigits: 2 })
const rupees = new Intl.NumberFormat('en-IN', { style: 'currency', currency: 'INR', maximumFractionDigits: 2 })

export function formatCell(value: Cell, column: string): string {
  if (value === null) return '—'
  if (typeof value === 'number') {
    if (isIdentifier(column)) return String(value)
    if (isPercent(column)) return `${number.format(value)}%`
    return (isRupees(column) ? rupees : number).format(value)
  }
  if (typeof value === 'boolean') return value ? 'Yes' : 'No'
  if (Array.isArray(value)) return value.join(', ')
  // ISO timestamps: show date and minutes, not seconds and the "T".
  if (/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}/.test(value)) return value.slice(0, 16).replace('T', ' ')
  return value
}

export function isNumericColumn(rows: Cell[][], index: number): boolean {
  return rows.length > 0 && rows.every((row) => row[index] === null || typeof row[index] === 'number')
}

/** Put each main clause on its own line. Leaves SQL that already has line breaks alone. */
export function formatSql(sql: string): string {
  const text = sql.trim()
  if (text.includes('\n')) return text
  const clause = /^(FROM|(?:LEFT |RIGHT |FULL |INNER |CROSS )?(?:OUTER )?JOIN|WHERE|GROUP BY|HAVING|ORDER BY|LIMIT|UNION(?: ALL)?)\b/i
  let out = ''
  let depth = 0
  let quote = ''
  for (let i = 0; i < text.length; i++) {
    const c = text[i]
    if (quote) {
      if (c === quote) quote = ''
    } else if (c === "'" || c === '"') quote = c
    else if (c === '(') depth++
    else if (c === ')') depth--
    else if (depth === 0 && c === ' ') {
      const match = clause.exec(text.slice(i + 1))
      if (match) {
        out += '\n' + match[0]
        i += match[0].length
        continue
      }
    }
    out += c
  }
  return out
}
