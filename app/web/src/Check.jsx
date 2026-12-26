import React, { useEffect, useState } from 'react'

function Result({ busy, error, score }) {
  if (busy) return <p>Scoring. The first clip takes longer because the model has to load.</p>
  if (error) return <p role="alert">{error}.</p>
  if (!score) return <h2>No clip yet</h2>
  return (
    <>
      <h2>{score.smoke ? 'Smoke' : 'No smoke'}</h2>
      <p className="reading">
        <span>{score.score.toFixed(2)}</span> smoke score, where 0.5 or more counts as smoke.
      </p>
    </>
  )
}

export default function Check() {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [result, setResult] = useState({})
  const [dragging, setDragging] = useState(false)

  useEffect(() => {
    if (!file) return
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  async function check(chosen) {
    if (!chosen) return
    setFile(chosen)
    setResult({ busy: true })
    const body = new FormData()
    body.append('file', chosen)
    try {
      const response = await fetch('/api/check', { method: 'POST', body })
      const answer = await response.json()
      if (response.ok) setResult({ score: answer })
      else setResult({ error: answer.detail || 'The server could not score this file' })
    } catch {
      setResult({ error: 'The server did not answer, check that app/server.py is running' })
    }
  }

  function onDrop(event) {
    event.preventDefault()
    setDragging(false)
    check(event.dataTransfer.files[0])
  }

  return (
    <>
      <section className="top">
        <div>
          <h1>Does this clip show smoke?</h1>
          <p>
            The model takes 36 frames from the whole clip and gives one score. It learned from a
            still camera filming one plant from far away.
          </p>
        </div>
      </section>
      <div className="check">
        <div
          className={'drop' + (dragging ? ' over' : '')}
          onDragOver={(event) => {
            event.preventDefault()
            setDragging(true)
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
        >
          {preview && (
            <video
              src={preview}
              width="360"
              height="360"
              muted
              loop
              autoPlay
              playsInline
              controls
            />
          )}
          <label className="btn primary" htmlFor="clip">
            {file ? 'Choose another clip' : 'Choose a clip'}
          </label>
          <input
            id="clip"
            className="visually-hidden"
            type="file"
            accept="video/*"
            onChange={(event) => check(event.target.files[0])}
          />
          <p>
            Or drop a video here, up to 200 MB. It stays on this computer. Only the middle square of
            the picture is used.
          </p>
        </div>
        <div className="result" aria-live="polite">
          <Result {...result} />
          <p>
            On plants it never saw, the model is much less reliable: F 0.66 on 901 clips, against
            0.85 on average across the six main tests. For a new camera, label a few hundred of its
            own clips first.
          </p>
        </div>
      </div>
    </>
  )
}
