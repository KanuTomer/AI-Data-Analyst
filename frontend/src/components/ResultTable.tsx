import type { Cell } from '../api'
import { formatCell, humanize, isNumericColumn } from '../format'

interface Props {
  columns: string[]
  rows: Cell[][]
  rowCount: number
  truncated: boolean
}

export function ResultTable({ columns, rows, rowCount, truncated }: Props) {
  if (columns.length === 0) return null
  const numeric = columns.map((_, i) => isNumericColumn(rows, i))
  const countText = rowCount === 1 ? '1 row' : `${rowCount.toLocaleString('en-IN')} rows`

  return (
    <div className="result">
      <div className="table-scroll">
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
      <p className="table-note">
        {truncated ? `Showing the first ${rows.length} of ${countText}${rowCount >= 1000 ? ' or more' : ''}.` : countText}
      </p>
    </div>
  )
}
