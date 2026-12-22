import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import { ApiError, ask, health, type AskResponse } from './api'
import { AnswerCard } from './components/AnswerCard'

const EXAMPLES = [
  'Which transporter has the highest late-delivery rate?',
  'How many shipments are still in transit?',
  'Which 5 routes had the most late deliveries in 2026?',
  'What is the average delivery time in days for each vehicle type?',
  'How many orders were placed each month in 2026?',
  'Which distribution centre dispatched the most tonnes this year?',
]

interface Turn {
  id: number
  question: string
  response?: AskResponse
  error?: string
}

export default function App() {
  const [turns, setTurns] = useState<Turn[]>([])
  const [draft, setDraft] = useState('')
  const [busy, setBusy] = useState(false)
  const [serverProblem, setServerProblem] = useState<string | null>(null)
  const nextId = useRef(1)

  useEffect(() => {
    health().then((h) => {
      if (h === null) setServerProblem("Can't reach the LogiQuery server, so questions won't work yet.")
      else if (h.database !== 'ok') setServerProblem('The database is not available, so questions will fail.')
    })
  }, [])

  useEffect(() => {
    // Not scrollIntoView: inside an iframe, that also scrolls the page around it.
    if (turns.length) window.scrollTo({ top: document.documentElement.scrollHeight, behavior: 'smooth' })
  }, [turns])

  async function submit(question: string) {
    const q = question.trim()
    if (!q || busy) return
    const id = nextId.current++
    setTurns((t) => [...t, { id, question: q }])
    setDraft('')
    setBusy(true)
    try {
      const response = await ask(q)
      setTurns((t) => t.map((turn) => (turn.id === id ? { ...turn, response } : turn)))
    } catch (e) {
      const error = e instanceof ApiError ? e.message : 'Something unexpected went wrong. Please try again.'
      setTurns((t) => t.map((turn) => (turn.id === id ? { ...turn, error } : turn)))
    } finally {
      setBusy(false)
    }
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault()
    submit(draft)
  }

  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      submit(draft)
    }
  }

  return (
    <div className="app">
      <header className="header">
        <div>
          <h1>LogiQuery</h1>
          <p className="tagline">Ask questions about the tyre distribution network in plain English.</p>
        </div>
        {turns.length > 0 && (
          <button type="button" className="secondary" onClick={() => setTurns([])} disabled={busy}>
            Clear
          </button>
        )}
      </header>

      <p className="notice">
        Answers are written by an AI from <strong>synthetic data</strong> and can be wrong. Each answer shows the
        table and the SQL it came from, so you can check it.
      </p>
      {serverProblem && (
        <p className="notice problem" role="alert">
          {serverProblem}
        </p>
      )}

      <main className="thread" aria-live="polite">
        {turns.length === 0 && (
          <section className="welcome">
            <h2>Try one of these</h2>
            <div className="examples">
              {EXAMPLES.map((q) => (
                <button key={q} type="button" className="example" onClick={() => submit(q)} disabled={busy}>
                  {q}
                </button>
              ))}
            </div>
            <p className="hint">
              The data covers orders, shipments, routes, transporters, customers and distribution centres from
              January 2025 to 30 November 2026.
            </p>
          </section>
        )}

        {turns.map((turn) => (
          <div key={turn.id} className="turn">
            <p className="question">{turn.question}</p>
            {turn.response && (
              <AnswerCard response={turn.response} onRetry={busy ? undefined : () => submit(turn.question)} />
            )}
            {turn.error && (
              <article className="answer-card">
                <span className="badge bad">Couldn't get an answer</span>
                <p className="answer-text">{turn.error}</p>
                {!busy && (
                  <button type="button" className="secondary" onClick={() => submit(turn.question)}>
                    Try again
                  </button>
                )}
              </article>
            )}
            {!turn.response && !turn.error && (
              <p className="thinking">
                Looking at the data<span className="dots" aria-hidden="true" />
              </p>
            )}
          </div>
        ))}
      </main>

      <form className="composer" onSubmit={onSubmit}>
        <label htmlFor="question" className="visually-hidden">
          Your question
        </label>
        <textarea
          id="question"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={onKeyDown}
          placeholder="Ask a question, e.g. Which routes into the North-East run late most often?"
          rows={2}
          maxLength={500}
          disabled={busy}
        />
        <button type="submit" disabled={busy || !draft.trim()}>
          {busy ? 'Working…' : 'Ask'}
        </button>
      </form>
    </div>
  )
}
