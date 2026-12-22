import { useCallback, useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import { ApiError, ask, checkServer, type AskResponse, type ServerState } from './api'
import { AnswerCard } from './components/AnswerCard'
import { Pending } from './components/Pending'
import { statusLabel } from './status'

const REPO = 'https://github.com/KanuTomer/AI-Data-Analyst'

const EXAMPLES = [
  {
    title: 'Late deliveries',
    questions: [
      'Which transporter has the highest late-delivery rate?',
      'Which 5 routes had the most late deliveries in 2026?',
    ],
  },
  {
    title: 'Volume and speed',
    questions: [
      'How many shipments are still in transit?',
      'What is the average delivery time in days for each vehicle type?',
      'How many orders were placed each month in 2026?',
    ],
  },
  { title: 'Try to break it', questions: ['Delete all cancelled orders'] },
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
  const [server, setServer] = useState<ServerState | 'checking'>('checking')
  const [slowStart, setSlowStart] = useState(false)
  const [announcement, setAnnouncement] = useState('')
  const nextId = useRef(1)
  const cancel = useRef<AbortController | null>(null)
  const input = useRef<HTMLTextAreaElement>(null)
  const latest = useRef<HTMLElement>(null)

  // Wake the server as soon as the page opens, and keep checking while it is unreachable.
  useEffect(() => {
    let stopped = false
    let timer: ReturnType<typeof setTimeout>
    const check = async () => {
      const state = await checkServer()
      if (stopped) return
      setServer(state)
      if (state !== 'ok') timer = setTimeout(check, 10_000)
    }
    check()
    const slow = setTimeout(() => setSlowStart(true), 3000)
    return () => {
      stopped = true
      clearTimeout(timer)
      clearTimeout(slow)
    }
  }, [])

  // Bring the newest question to the top, so its answer reads from the start.
  useEffect(() => {
    // Not scrollIntoView: inside an iframe, that also scrolls the page around it. Same for focus() below.
    if (latest.current) window.scrollBy({ top: latest.current.getBoundingClientRect().top - 16 })
  }, [turns])

  const submit = useCallback(
    async (question: string) => {
      const q = question.trim()
      if (!q || busy) return
      const id = nextId.current++
      const controller = new AbortController()
      cancel.current = controller
      const typed = document.activeElement === input.current
      setTurns((t) => [...t, { id, question: q }])
      setDraft('')
      setBusy(true)
      setAnnouncement('Working on it.')
      // The clicked button disappears, so move focus to the new question. Someone typing keeps theirs.
      if (!typed) requestAnimationFrame(() => latest.current?.querySelector('h2')?.focus({ preventScroll: true }))
      const update = (change: Partial<Turn>) =>
        setTurns((t) => t.map((turn) => (turn.id === id ? { ...turn, ...change } : turn)))
      try {
        const response = await ask(q, controller.signal)
        setServer((s) => (s === 'checking' || s === 'unreachable' ? 'ok' : s))
        update({ response })
        setAnnouncement(`${statusLabel(response.status)}: ${response.answer}`)
      } catch (e) {
        if (controller.signal.aborted) {
          setTurns((t) => t.filter((turn) => turn.id !== id))
          setDraft(q)
          setAnnouncement('Cancelled.')
          input.current?.focus({ preventScroll: true })
        } else {
          const error = e instanceof ApiError ? e.message : 'Something unexpected went wrong. Try again.'
          update({ error })
          setAnnouncement(`No answer: ${error}`)
        }
      } finally {
        setBusy(false)
      }
    },
    [busy],
  )

  function onSubmit(e: FormEvent) {
    e.preventDefault()
    submit(draft)
  }

  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault()
      submit(draft)
    }
  }

  const started = turns.length > 0

  return (
    <div className="app">
      <header className={started ? 'sign compact' : 'sign'}>
        <div className="sign-top">
          <h1>LogiQuery</h1>
          {/* New tabs: GitHub refuses to load inside the pages this one is embedded in. */}
          <nav aria-label="About this project">
            <a href={REPO} target="_blank" rel="noopener">Source code</a>
            <a href={`${REPO}#evaluation`} target="_blank" rel="noopener">Test results</a>
            <a href={`${REPO}#security-defence-in-depth`} target="_blank" rel="noopener">Safety design</a>
          </nav>
        </div>
        {!started && (
          <>
            <p className="pitch">Ask a tyre company about its deliveries, in plain English.</p>
            <p className="how">
              An AI agent writes the SQL, a safety layer checks it, and you see the answer with the query behind it.
            </p>
          </>
        )}
      </header>

      {server === 'unreachable' && !busy && (
        <p className="banner" role="alert">
          Can't reach the LogiQuery server right now. This page keeps checking.
        </p>
      )}
      {server === 'no-database' && (
        <p className="banner" role="alert">
          The database isn't available right now, so questions will fail. This page keeps checking.
        </p>
      )}
      {server === 'checking' && slowStart && !busy && (
        <p className="banner calm" role="status">
          Waking the server. It sleeps when nobody is using the demo and can take up to a minute. You can ask now;
          your question will wait.
        </p>
      )}

      <main>
        {!started && (
          <section className="welcome" aria-labelledby="welcome-title">
            <h2 id="welcome-title">Start with one of these</h2>
            <div className="example-groups">
              {EXAMPLES.map((group) => (
                <div key={group.title}>
                  <h3>{group.title}</h3>
                  {group.questions.map((q) => (
                    <button key={q} type="button" className="example" onClick={() => submit(q)}>
                      {q}
                    </button>
                  ))}
                </div>
              ))}
            </div>
            <p className="note">
              The data covers 20 distribution centres in India, 15 transporters and 50,000 shipments, from January
              2025 to 30 November 2026, which counts as today.
            </p>
          </section>
        )}

        {turns.map((turn, i) => (
          <article key={turn.id} className="turn" ref={i === turns.length - 1 ? latest : undefined}>
            <h2 tabIndex={-1}>{turn.question}</h2>
            {turn.response && (
              <AnswerCard
                question={turn.question}
                response={turn.response}
                onRetry={busy ? undefined : () => submit(turn.question)}
              />
            )}
            {turn.error && (
              <div className="answer">
                <p className="status bad">No answer</p>
                <p className="answer-text">{turn.error}</p>
                {!busy && (
                  <button type="button" className="secondary" onClick={() => submit(turn.question)}>
                    Try again
                  </button>
                )}
              </div>
            )}
            {!turn.response && !turn.error && (
              <Pending serverAwake={server === 'ok'} onCancel={() => cancel.current?.abort()} />
            )}
          </article>
        ))}
      </main>
      <p className="visually-hidden" role="status">
        {announcement}
      </p>

      <form className="composer" onSubmit={onSubmit}>
        <div className="composer-row">
          <label htmlFor="question" className="visually-hidden">
            Your question
          </label>
          <textarea
            id="question"
            ref={input}
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={onKeyDown}
            placeholder="Ask about deliveries, routes or costs"
            rows={1}
            maxLength={500}
          />
          <button type="submit" disabled={busy || !draft.trim()}>
            Ask
          </button>
          {started && (
            <button type="button" className="secondary" onClick={() => setTurns([])} disabled={busy}>
              Clear
            </button>
          )}
        </div>
        <p className="note">
          The company and its data are invented. Answers come from an AI and can be wrong. Questions are logged, so
          leave out personal details.
        </p>
      </form>
    </div>
  )
}
