import { useEffect, useState } from 'react'

/** Shown while a question runs. Says why it is slow instead of leaving the visitor guessing. */
export function Pending({ serverAwake, onCancel }: { serverAwake: boolean; onCancel: () => void }) {
  const [seconds, setSeconds] = useState(0)
  useEffect(() => {
    const timer = setInterval(() => setSeconds((s) => s + 1), 1000)
    return () => clearInterval(timer)
  }, [])

  const message =
    !serverAwake && seconds >= 3
      ? 'Waking the server. It sleeps when nobody is using the demo and can take up to a minute.'
      : seconds >= 20
        ? 'Still working. Harder questions can take up to a minute.'
        : 'Writing SQL and checking the result.'

  return (
    <div className="pending">
      <div className="road" aria-hidden="true" />
      <p>
        {message} <span aria-hidden="true">{seconds} s</span>
      </p>
      <button type="button" className="secondary small" onClick={onCancel}>
        Cancel
      </button>
    </div>
  )
}
