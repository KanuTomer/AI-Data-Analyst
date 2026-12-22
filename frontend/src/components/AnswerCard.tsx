import { useState } from 'react'
import type { AskResponse } from '../api'
import { formatSql } from '../format'
import { STATUS } from '../status'
import { ResultTable } from './ResultTable'

interface Props {
  question: string
  response: AskResponse
  onRetry?: () => void
}

export function AnswerCard({ question, response, onRetry }: Props) {
  const status = STATUS[response.status] ?? STATUS.error
  const failed = response.status === 'error' || response.status === 'gave_up'

  return (
    <div className="answer">
      {status.label && <p className={`status ${status.tone}`}>{status.label}</p>}
      <p className="answer-text">{response.answer}</p>
      {status.hint && <p className="note">{status.hint}</p>}
      {failed && onRetry && (
        <button type="button" className="secondary" onClick={onRetry}>
          Try again
        </button>
      )}

      <ResultTable
        label={question}
        columns={response.columns}
        rows={response.rows}
        rowCount={response.row_count}
        truncated={response.truncated}
      />

      {response.sql && <SqlPanel sql={formatSql(response.sql)} />}
      {response.status !== 'error' && <p className="note">{describeRun(response)}</p>}
    </div>
  )
}

function describeRun({ status, stats }: AskResponse): string {
  const model = stats.model.split(' (')[0]
  const seconds = `${stats.seconds.toFixed(1)} s`
  const queries = (n: number) => (n === 1 ? '1 query' : `${n} queries`)
  if (stats.sql_attempts === 0) return `${model} decided this in ${seconds} without running a query.`
  if (status !== 'answered') return `${model} ran ${queries(stats.sql_attempts)} in ${seconds}.`
  const repaired = stats.failed_queries > 0 ? `, after fixing ${stats.failed_queries} that failed` : ''
  return `${model} answered in ${seconds} with ${queries(stats.sql_attempts - stats.failed_queries)}${repaired}.`
}

function SqlPanel({ sql }: { sql: string }) {
  const [copied, setCopied] = useState<'yes' | 'failed' | null>(null)
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(sql)
      setCopied('yes')
    } catch {
      setCopied('failed')
    }
    setTimeout(() => setCopied(null), 2000)
  }
  return (
    <details className="sql-panel">
      <summary>Show the SQL behind this answer</summary>
      <pre tabIndex={0} aria-label="SQL query">
        <code>{sql}</code>
      </pre>
      <button type="button" className="secondary small" onClick={copy}>
        {copied === 'yes' ? 'Copied' : copied === 'failed' ? 'Select the text to copy' : 'Copy SQL'}
      </button>
    </details>
  )
}
