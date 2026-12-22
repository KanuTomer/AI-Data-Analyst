// Calls to the LogiQuery FastAPI server (backend/logiquery/api.py).
// VITE_API_URL is empty in development: Vite proxies /api to localhost:8000.

const API_URL = import.meta.env.VITE_API_URL ?? ''

// The free server can take a minute to wake, and a question may run for a minute.
const ASK_TIMEOUT_MS = 130_000

export type Status = 'answered' | 'cannot_answer' | 'refused' | 'gave_up' | 'error'

export type Cell = string | number | boolean | null

export interface AskResponse {
  status: Status
  answer: string
  sql: string | null
  columns: string[]
  rows: Cell[][]
  row_count: number
  truncated: boolean
  stats: {
    model: string
    llm_calls: number
    sql_attempts: number
    failed_queries: number
    tokens: number
    seconds: number
  }
}

export type ServerState = 'ok' | 'no-database' | 'unreachable'

export class ApiError extends Error {}

/** Rejects with ApiError, or with an AbortError if `cancel` was used. */
export async function ask(question: string, cancel: AbortSignal): Promise<AskResponse> {
  let response: Response
  try {
    response = await fetch(`${API_URL}/api/ask`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question }),
      signal: AbortSignal.any([cancel, AbortSignal.timeout(ASK_TIMEOUT_MS)]),
    })
  } catch (e) {
    if (cancel.aborted) throw e
    if (e instanceof DOMException && e.name === 'TimeoutError') {
      throw new ApiError('The server took more than two minutes, so the page stopped waiting. Try again.')
    }
    throw new ApiError("Can't reach the LogiQuery server. Check your connection, then try again.")
  }
  if (response.ok) return response.json()
  if (response.status === 422) throw new ApiError('Type a question of up to 500 characters.')
  // The server explains rate limits and outages in "detail".
  const detail = (await response.json().catch(() => null))?.detail
  throw new ApiError(typeof detail === 'string' ? detail : 'The server had a problem. Try again in a minute.')
}

export async function checkServer(): Promise<ServerState> {
  try {
    const response = await fetch(`${API_URL}/api/health`)
    if (!response.ok) return 'unreachable'
    return (await response.json()).database === 'ok' ? 'ok' : 'no-database'
  } catch {
    return 'unreachable'
  }
}
