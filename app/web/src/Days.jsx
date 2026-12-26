import React, { useMemo } from 'react'
import DayDetail from './DayDetail.jsx'
import { Failed } from './Failed.jsx'
import Ledger, { Legend } from './Ledger.jsx'
import { longDay, useApi, viewName } from './util.js'

const countHigher = (views, i) => views.filter((view) => view.cells[i]?.status === 'higher').length

/** The day with the most views above normal, at the view that rose the most. */
function mostUnusual({ days, views }) {
  const counts = days.map((_, i) => countHigher(views, i))
  const i = counts.indexOf(Math.max(...counts))
  const rise = (view) => view.cells[i].rise ?? 0
  const [top] = views.filter((view) => view.cells[i]).sort((a, b) => rise(b) - rise(a))
  return { day: days[i], view: top.id }
}

function headline(day, views, i) {
  const judged = views.filter((view) => view.cells[i] && view.cells[i].status !== 'not enough days')
  const higher = countHigher(views, i)
  if (!judged.length) return `${longDay(day)}: too few earlier days to judge`
  if (!higher) return `${longDay(day)}: no view clearly above normal`
  return `${longDay(day)}: ${higher} of ${judged.length} views smokier than normal`
}

export default function Days({ ledger, query, setQuery }) {
  const { days, views, from_hour: fromHour, to_hour: toHour } = ledger
  const start = useMemo(() => mostUnusual(ledger), [ledger])
  const day = days.includes(query.day) ? query.day : start.day
  const view = views.some((v) => v.id === query.view) ? query.view : start.view
  const index = days.indexOf(day)

  const { data, error, retry } = useApi(`/api/day/${view}/${day}?normal_days=${query.normal}`)
  const current = data?.view === view && data?.day === day ? data : null

  const select = (patch) => setQuery({ t: '', ...patch }, false)
  const step = (offset) => select({ day: days[index + offset] })

  function detail() {
    if (error) return <Failed what="This day" error={error} retry={retry} />
    if (!current) return <div className="skeleton short" aria-label="Loading the day" />
    if (current.share == null) {
      return (
        <div className="state">
          <p>
            {viewName(view)} has no clear footage on {longDay(day)}. Pick a coloured cell in the
            table.
          </p>
        </div>
      )
    }
    return (
      <DayDetail
        data={current}
        hours={[fromHour, toHour]}
        clipTime={Number(query.t)}
        onPickDay={(picked) => select({ day: picked })}
        onPickClip={(time) => select({ view, day, t: String(time) })}
      />
    )
  }

  return (
    <>
      <section className="top">
        <div>
          <h1>{headline(day, views, index)}</h1>
          <p>
            The number is the percent of the time from {fromHour}:00 to {toHour}:00 with smoke. The
            colour compares it with the same view’s other days.
          </p>
        </div>
        <div className="tools">
          <div className="seg" role="group" aria-label="What counts as normal">
            <button
              type="button"
              aria-pressed={query.normal !== 'earlier'}
              onClick={() => setQuery({ normal: 'all' }, false)}
            >
              All other days
            </button>
            <button
              type="button"
              aria-pressed={query.normal === 'earlier'}
              onClick={() => setQuery({ normal: 'earlier' }, false)}
            >
              Earlier days only
            </button>
          </div>
          <div className="step">
            <button type="button" className="btn" disabled={index === 0} onClick={() => step(-1)}>
              Previous day
            </button>
            <button
              type="button"
              className="btn"
              disabled={index === days.length - 1}
              onClick={() => step(1)}
            >
              Next day
            </button>
          </div>
        </div>
      </section>
      <Ledger ledger={ledger} view={view} day={day} onSelect={select} />
      <Legend />
      <section className="detail" aria-live="polite">
        {detail()}
      </section>
    </>
  )
}
