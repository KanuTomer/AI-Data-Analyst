import { useEffect, useRef, useState } from 'react'
import type { Cell } from '../api'
import { formatCell, humanize, isNumericColumn } from '../format'

interface Props {
  label: string
  columns: string[]
  rows: Cell[][]
  rowCount: number
  truncated: boolean
}

export function ResultTable({ label, columns, rows, rowCount, truncated }: Props) {
  const scroller = useRef<HTMLDivElement>(null)
  const [moreRight, setMoreRight] = useState(false)
  const [scrolls, setScrolls] = useState(false)

  // Say when columns are hidden off to the right, and let the keyboard reach them.
  useEffect(() => {
    const el = scroller.current
    if (!el) return
    const measure = () => {
      setMoreRight(el.scrollLeft + el.clientWidth < el.scrollWidth - 2)
      setScrolls(el.scrollWidth > el.clientWidth + 2 || el.scrollHeight > el.clientHeight + 2)
    }
    measure()
    el.addEventListener('scroll', measure, { passive: true })
    const observer = new ResizeObserver(measure)
    observer.observe(el)
    return () => {
      el.removeEventListener('scroll', measure)
      observer.disconnect()
    }
  }, [columns, rows])

  if (columns.length === 0) return null
  if (rows.length === 0) return <p className="note">The query ran and found no matching rows.</p>

  const numeric = columns.map((_, i) => isNumericColumn(rows, i))
  const total = `${rowCount.toLocaleString('en-IN')}${rowCount >= 1000 ? ' or more' : ''}`

  return (
    <div className="result">
      <div className={moreRight ? 'table-frame more-right' : 'table-frame'}>
        <div
          ref={scroller}
          className="table-scroll"
          role="region"
          aria-label={`Result table: ${label}`}
          tabIndex={scrolls ? 0 : undefined}
        >
          <table>
            <thead>
              <tr>
                {columns.map((c, i) => (
                  <th key={c + i} scope="col" className={numeric[i] ? 'num' : undefined}>
                    {humanize(c)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row, r) => (
                <tr key={r}>
                  {row.map((value, i) => (
                    <td key={i} className={numeric[i] ? 'num' : undefined}>
                      {formatCell(value, columns[i])}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      <p className="note">
        {truncated ? `Showing the first ${rows.length} of ${total} rows.` : rowCount === 1 ? '1 row.' : `${total} rows.`}
        {moreRight && ' Scroll the table sideways for more columns.'}
      </p>
    </div>
  )
}
