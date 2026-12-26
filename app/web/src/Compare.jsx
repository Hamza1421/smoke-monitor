import React, { useState } from 'react'
import { Failed } from './Failed.jsx'
import { shortDay, signed, useApi, viewName } from './util.js'

const VERDICTS = {
  more: 'More smoke in the second period',
  less: 'Less smoke in the second period',
  "can't tell": 'Can’t tell: the change is within normal day-to-day swings',
  'not enough days': 'Pick at least 4 days on each side',
}
const NAMES = { before: 'Before', after: 'After' }

const WIDTH = 1000
const HEIGHT = 324
const LEFT = 44
const TOP = 34
const BOTTOM = 34

/** The first of every third month between two days. */
function quarterTicks(first, last) {
  const ticks = []
  const date = new Date(first.slice(0, 7) + '-01T00:00:00Z')
  date.setUTCMonth(date.getUTCMonth() + 1)
  while (date.toISOString().slice(0, 10) <= last) {
    ticks.push(date.toISOString().slice(0, 10))
    date.setUTCMonth(date.getUTCMonth() + 3)
  }
  return ticks
}

function Plot({ result }) {
  const { points } = result
  const start = new Date(points[0].day)
  const span = new Date(points.at(-1).day) - start
  const x = (day) => LEFT + 8 + ((new Date(day) - start) / span) * (WIDTH - LEFT - 24)
  const y = (share) => TOP + (1 - share / 100) * (HEIGHT - BOTTOM - TOP)

  const periods = Object.keys(NAMES)
    .map((group) => ({ group, days: points.filter((point) => point.group === group) }))
    .filter(({ group, days }) => days.length && result[group] != null)
    .map(({ group, days }) => ({
      group,
      mean: result[group],
      from: x(days[0].day) - 8,
      to: x(days.at(-1).day) + 8,
    }))
    .sort((a, b) => a.from - b.from)

  // Keep the two labels apart from each other and inside the plot.
  periods.forEach((period, i) => {
    period.label =
      i === 0
        ? Math.min(period.from, WIDTH - 330)
        : Math.min(Math.max(period.from, periods[0].label + 170), WIDTH - 160)
  })

  return (
    <figure className="plot">
      <svg
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        role="img"
        aria-label="Smoke share of every day, with the average of each period"
      >
        {[0, 25, 50, 75, 100].map((share) => (
          <g key={share}>
            <line className="grid" x1={LEFT} x2={WIDTH} y1={y(share)} y2={y(share)} />
            <text x={LEFT - 8} y={y(share) + 4} textAnchor="end">
              {share}%
            </text>
          </g>
        ))}
        {quarterTicks(points[0].day, points.at(-1).day).map((day) => (
          <text
            key={day}
            x={Math.max(x(day), LEFT)}
            y={HEIGHT - 8}
            textAnchor={x(day) < LEFT + 30 ? 'start' : 'middle'}
          >
            {shortDay(day).slice(2)}
          </text>
        ))}
        {points.map((point) => (
          <circle
            key={point.day}
            className={point.group || 'out'}
            cx={x(point.day)}
            cy={y(point.share)}
            r="5"
          >
            <title>
              {shortDay(point.day)}: {Math.round(point.share)}%
            </title>
          </circle>
        ))}
        {periods.map(({ group, mean, from, to, label }) => (
          <g key={group} className={group}>
            <line x1={from} x2={to} y1={y(mean)} y2={y(mean)} />
            <text x={label} y="14">
              {NAMES[group]}: average {Math.round(mean)}%
            </text>
          </g>
        ))}
      </svg>
      <figcaption>One dot is one day. Grey dots are outside both periods.</figcaption>
    </figure>
  )
}

function Answer({ result }) {
  const tries = result.p < 0.01 ? 'under 1' : Math.round(result.p * 100)
  return (
    <section className="answer" aria-live="polite">
      <h2>{VERDICTS[result.verdict]}</h2>
      {result.change !== undefined && (
        <>
          <p className="reading">
            <span>{signed(result.change)}</span> points, from {Math.round(result.before)}% to{' '}
            {Math.round(result.after)}% of the watched time.
          </p>
          <p>
            The real change is likely between {signed(result.low)} and {signed(result.high)} points
            (95% range from {result.before_days} and {result.after_days} days). A random split of
            the same days gives a gap this big in {tries} of 100 tries.
          </p>
        </>
      )}
      <Plot result={result} />
    </section>
  )
}

export default function Compare({ ledger }) {
  const { days, views } = ledger
  const newYear = days.findIndex((day) => day >= '2019')
  const [choice, setChoice] = useState({
    view: 'all',
    a1: days[0],
    a2: days[newYear - 1],
    b1: days[newYear],
    b2: days.at(-1),
  })
  const { a1, a2, b1, b2 } = choice
  const valid = a1 <= a2 && b1 <= b2 && (a2 < b1 || b2 < a1)
  const { data, error, retry } = useApi(
    valid ? '/api/compare?' + new URLSearchParams(choice) : null,
  )

  const change = (key) => (event) => setChoice({ ...choice, [key]: event.target.value })
  const daySelect = (key, label) => (
    <label>
      {label}
      <select value={choice[key]} onChange={change(key)}>
        {days.map((day) => (
          <option key={day} value={day}>
            {shortDay(day)}
          </option>
        ))}
      </select>
    </label>
  )

  function answer() {
    if (!valid) {
      return (
        <div className="state" role="alert">
          <p>The two periods overlap or run backwards. Change a date so that they are apart.</p>
        </div>
      )
    }
    if (error) return <Failed what="The comparison" error={error} retry={retry} />
    if (!data) return <div className="skeleton short" aria-label="Comparing" />
    return <Answer result={data} />
  }

  return (
    <>
      <section className="top">
        <div>
          <h1>Did the smoke change between two periods?</h1>
          <p>
            Each side is the average of its days. The answer also depends on how much days differ
            anyway.
          </p>
        </div>
      </section>
      <form className="period" onSubmit={(event) => event.preventDefault()}>
        <label>
          Where
          <select value={choice.view} onChange={change('view')}>
            <option value="all">All 15 views, averaged</option>
            {views.map((view) => (
              <option key={view.id} value={view.id}>
                {viewName(view.id)}
              </option>
            ))}
          </select>
        </label>
        <fieldset>
          <legend>Before</legend>
          {daySelect('a1', 'From')}
          {daySelect('a2', 'To')}
        </fieldset>
        <fieldset>
          <legend>After</legend>
          {daySelect('b1', 'From')}
          {daySelect('b2', 'To')}
        </fieldset>
      </form>
      {answer()}
    </>
  )
}
