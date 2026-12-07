import { useState } from 'react'
import type { AskResponse, Status } from '../api'
import { ResultTable } from './ResultTable'

// Plain-English labels, so a non-technical reader knows what happened and what to do next.
const STATUS: Record<Status, { label: string; tone: 'ok' | 'warn' | 'bad'; hint?: string }> = {
  answered: { label: 'Answered', tone: 'ok' },
  cannot_answer: {
    label: "The data can't answer this",
    tone: 'warn',
    hint: 'Try asking about orders, shipments, routes, transporters, customers or distribution centres.',
  },
  refused: {
    label: 'Not allowed',
    tone: 'warn',
    hint: 'LogiQuery can only read data. It never changes or deletes anything.',
  },
  gave_up: {
    label: "Couldn't work this out",
    tone: 'bad',
    hint: 'Try rewording the question, or make it more specific (for example, add a date range).',
  },
  error: { label: 'Something went wrong', tone: 'bad', hint: 'Please try again in a moment.' },
}

export function AnswerCard({ response, onRetry }: { response: AskResponse; onRetry?: () => void }) {
  const status = STATUS[response.status] ?? STATUS.error
  const { stats } = response

  return (
    <article className="answer-card">
      <span className={`badge ${status.tone}`}>{status.label}</span>
      <p className="answer-text">{response.answer}</p>
      {status.hint && <p className="hint">{status.hint}</p>}
      {response.status === 'error' && onRetry && (
        <button type="button" className="secondary" onClick={onRetry}>
          Try again
        </button>
      )}

      <ResultTable
        columns={response.columns}
        rows={response.rows}
        rowCount={response.row_count}
        truncated={response.truncated}
      />

      {response.sql && <SqlPanel sql={response.sql} />}

      <p className="stats">
        {stats.model} · {stats.sql_attempts} {stats.sql_attempts === 1 ? 'query' : 'queries'}
        {stats.failed_queries > 0 && ` (${stats.failed_queries} fixed after an error)`} · {stats.seconds} s
      </p>
    </article>
  )
}

function SqlPanel({ sql }: { sql: string }) {
  const [copied, setCopied] = useState(false)
  const copy = async () => {
    await navigator.clipboard.writeText(sql)
    setCopied(true)
    setTimeout(() => setCopied(false), 1500)
  }
  return (
    <details className="sql-panel">
      <summary>Show the SQL behind this answer</summary>
      <div className="sql-body">
        <button type="button" className="copy" onClick={copy}>
          {copied ? 'Copied' : 'Copy'}
        </button>
        <pre>
          <code>{sql.trim()}</code>
        </pre>
      </div>
    </details>
  )
}
