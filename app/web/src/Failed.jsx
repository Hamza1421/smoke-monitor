import React from 'react'

export function Failed({ what, error, retry }) {
  return (
    <div className="state" role="alert">
      <p>
        {what} did not load. {error}. Is <code>app/server.py</code> running?
      </p>
      <button type="button" className="btn" onClick={retry}>
        Try again
      </button>
    </div>
  )
}
