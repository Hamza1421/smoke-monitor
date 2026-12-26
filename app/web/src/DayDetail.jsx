import React, { useEffect, useState } from 'react'
import { STATUS } from './Ledger.jsx'
import { clock, longDay, plantHour, shortDay, signed, viewName } from './util.js'

const CLIP_MINUTES = 3

/** All days of the view as dots on one line, stacked where they would overlap. */
function History({ data, onPickDay }) {
  const width = 560
  const height = 92
  const axis = height - 24
  const { normal, low, high } = data.verdict
  const x = (share) => 14 + (share / 100) * (width - 28)

  const rows = []
  const dots = [...data.history]
    .sort((a, b) => a.share - b.share)
    .map((entry) => {
      let row = 0
      while (rows[row]?.some((share) => Math.abs(x(share) - x(entry.share)) < 11)) row++
      rows[row] = [...(rows[row] ?? []), entry.share]
      return { ...entry, row }
    })

  const label =
    `${dots.length} days of this view on a line from 0 to 100 percent smoke. ` +
    `This day is at ${Math.round(data.share)} percent.`
  return (
    <figure className="hist">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={label}>
        {low !== undefined && (
          <rect
            className="band"
            x={x(low)}
            y="6"
            width={Math.max(x(high) - x(low), 2)}
            height={axis - 6}
          />
        )}
        {normal !== undefined && (
          <line className="mid" x1={x(normal)} x2={x(normal)} y1="6" y2={axis} />
        )}
        <line className="axis" x1={x(0)} x2={x(100)} y1={axis} y2={axis} />
        {[0, 25, 50, 75, 100].map((share) => (
          <text
            key={share}
            x={x(share)}
            y={height - 6}
            textAnchor={share === 0 ? 'start' : share === 100 ? 'end' : 'middle'}
          >
            {share}%
          </text>
        ))}
        {dots.map(({ day, share, row }) => (
          <circle
            key={day}
            className={day === data.day ? 'this' : ''}
            cx={x(share)}
            cy={axis - 9 - row * 11}
            r={day === data.day ? 6.5 : 4.5}
            onClick={() => onPickDay(day)}
          >
            <title>
              {shortDay(day)}: {Math.round(share)}%
            </title>
          </circle>
        ))}
      </svg>
      <figcaption>
        Each dot is one day of this view. The band holds 8 of 10 of its other days.
      </figcaption>
    </figure>
  )
}

function barClass(clip) {
  if (clip.blind) return 'blind'
  return (clip.p >= 0.5 ? 'smoke' : 'clear') + (clip.used ? '' : ' off')
}

/** One bar per clip, with a button per hour that plays its smokiest clip. */
function Timeline({ data, selected, onPickClip }) {
  const width = 1200
  const height = 96
  const times = data.timeline.map((clip) => plantHour(clip.t))
  const first = Math.floor(Math.min(...times))
  const last = Math.ceil(Math.max(...times) + CLIP_MINUTES / 60)
  const hourWidth = width / (last - first)
  const barWidth = Math.max((hourWidth * CLIP_MINUTES) / 60 - 0.8, 1.2)
  const hours = Array.from({ length: last - first }, (_, i) => first + i)

  function onClick(event) {
    if (!data.evidence.length) return
    const box = event.currentTarget.getBoundingClientRect()
    const time = first + ((event.clientX - box.left) / box.width) * (last - first)
    const distance = (clip) => Math.abs(plantHour(clip.t) - time)
    const nearest = data.evidence.reduce((a, b) => (distance(b) < distance(a) ? b : a))
    onPickClip(nearest.t)
  }

  return (
    <figure className="strip">
      <div className="strip-box">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          preserveAspectRatio="none"
          aria-hidden="true"
          onClick={onClick}
        >
          <line className="half" x1="0" x2={width} y1={height / 2} y2={height / 2} />
          {data.timeline.map((clip, i) => {
            const bar = clip.blind ? height : Math.max(clip.p * height, 1.5)
            return (
              <rect
                key={clip.t}
                className={barClass(clip)}
                x={(times[i] - first) * hourWidth}
                y={height - bar}
                width={barWidth}
                height={bar}
              />
            )
          })}
        </svg>
      </div>
      <div className="hours" role="group" aria-label="Smokiest clip of each hour">
        {hours.map((hour) => {
          const clip = data.evidence.find((c) => Math.floor(plantHour(c.t)) === hour)
          return (
            <button
              key={hour}
              type="button"
              disabled={!clip}
              aria-pressed={!!clip && clip.t === selected?.t}
              onClick={() => onPickClip(clip.t)}
            >
              {String(hour).padStart(2, '0')}
            </button>
          )
        })}
      </div>
      <figcaption>
        One bar is one 3-minute clip. Its height is the smoke score, and amber bars passed the 0.5
        line. Pale bars lie outside 8:00 to 17:00 and do not count; grey blocks are fog or darkness.
        Pick an hour (Pittsburgh time) to play its smokiest clip.
      </figcaption>
    </figure>
  )
}

function Player({ clip }) {
  const [broken, setBroken] = useState(false)
  useEffect(() => setBroken(false), [clip?.t])

  if (!clip) {
    return (
      <div className="player empty">
        <p>No clip was saved for this day.</p>
      </div>
    )
  }
  return (
    <div className="player">
      {broken ? (
        <img src={clip.poster} width="360" height="360" alt={`Frame at ${clock(clip.t)}`} />
      ) : (
        <video
          key={clip.video}
          src={clip.video}
          poster={clip.poster}
          width="360"
          height="360"
          autoPlay
          muted
          loop
          playsInline
          controls
          onError={() => setBroken(true)}
        />
      )}
      <div className="player-bar">
        <span className="num">{clock(clip.t)}</span>
        <span>smoke score {clip.p.toFixed(2)}</span>
      </div>
    </div>
  )
}

/** The smokiest saved clip, preferring those inside the hours that count. */
function defaultClip(evidence, [from, to]) {
  const counts = (clip) => Number(plantHour(clip.t) >= from && plantHour(clip.t) < to)
  return [...evidence].sort((a, b) => counts(b) - counts(a) || b.p - a.p)[0]
}

export default function DayDetail({ data, hours, clipTime, onPickDay, onPickClip }) {
  const { verdict } = data
  const clip = data.evidence.find((c) => c.t === clipTime) ?? defaultClip(data.evidence, hours)
  const blindHours = (data.blind * CLIP_MINUTES) / 60

  return (
    <>
      <Player clip={clip} />
      <div className="facts">
        <h2>
          {viewName(data.view)}, {longDay(data.day)}
        </h2>
        <p className={'call ' + verdict.status.split(' ')[0]}>{STATUS[verdict.status]}</p>
        <p className="reading">
          <span>
            {Math.round(data.share)}
            <small>%</small>
          </span>{' '}
          of the watched time had smoke
          {verdict.normal !== undefined && (
            <>
              , {signed(verdict.rise)} points against the middle of its other days (
              {Math.round(verdict.normal)}%)
            </>
          )}
          .
        </p>
        <History data={data} onPickDay={onPickDay} />
        <dl>
          <div>
            <dt>
              Counted, {hours[0]}:00 to {hours[1]}:00
            </dt>
            <dd>{data.hours} hours</dd>
          </div>
          <div>
            <dt>Left out, picture unclear</dt>
            <dd>{blindHours.toFixed(1)} hours</dd>
          </div>
          <div>
            <dt>People’s labels</dt>
            <dd>
              {data.people == null
                ? 'too few that day'
                : `${Math.round(data.people)}% of ${data.labels} clips`}
            </dd>
          </div>
        </dl>
      </div>
      {data.timeline.length > 0 && <Timeline data={data} selected={clip} onPickClip={onPickClip} />}
    </>
  )
}
