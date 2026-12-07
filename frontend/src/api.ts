// Calls to the LogiQuery FastAPI server (backend/logiquery/api.py).
// VITE_API_URL is empty in development: Vite proxies /api to localhost:8000.

const API_URL = import.meta.env.VITE_API_URL ?? ''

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

export interface Health {
  version: string
  database: string
}

export class ApiError extends Error {}

export async function ask(question: string): Promise<AskResponse> {
  let response: Response
  try {
    response = await fetch(`${API_URL}/api/ask`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question }),
    })
  } catch {
    throw new ApiError("Can't reach the LogiQuery server. Check that it is running and try again.")
  }
  if (response.status === 429) {
    const body = await response.json().catch(() => null)
    throw new ApiError(body?.detail ?? "You're asking quickly. Please wait a minute and try again.")
  }
  if (response.status === 422) {
    throw new ApiError('Please type a question of up to 500 characters.')
  }
  if (!response.ok) {
    throw new ApiError(`The server had a problem (error ${response.status}). Please try again.`)
  }
  return response.json()
}

export async function health(): Promise<Health | null> {
  try {
    const response = await fetch(`${API_URL}/api/health`)
    return response.ok ? await response.json() : null
  } catch {
    return null
  }
}
