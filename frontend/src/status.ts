import type { Status } from './api'

// Plain-English labels, so a non-technical reader knows what happened and what to do next.
export const STATUS: Record<Status, { label?: string; tone?: 'warn' | 'bad'; hint?: string }> = {
  answered: {},
  cannot_answer: {
    label: "The data can't answer this",
    tone: 'warn',
    hint: 'Ask about orders, shipments, routes, transporters, customers or distribution centres.',
  },
  refused: {
    label: 'Not allowed',
    tone: 'warn',
    hint: 'LogiQuery can only read data. The database itself blocks every change.',
  },
  gave_up: {
    label: "Couldn't work this out",
    tone: 'bad',
    hint: 'Reword the question or make it more specific, for example by adding a date range.',
  },
  error: { label: 'Something went wrong', tone: 'bad' },
}

export const statusLabel = (status: Status) => (STATUS[status] ?? STATUS.error).label ?? 'Answer'
