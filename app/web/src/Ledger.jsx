import React, { useRef } from 'react'
import { month, shortDay, viewName } from './util.js'

const FULL_COLOUR = 45 // points above or below normal
const ARROWS = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] }

export const STATUS = {
  higher: 'Smokier than its normal',
  usual: 'Within its normal range',
  lower: 'Cleaner than its normal',
  'not enough days': 'Not enough days to know its normal',
}

/** Count how many days in a row share the same start of the date, such as "2018" or "2018-06". */
function spans(days, length) {
  const groups = new Map()
  for (const day of days) {
    const key = day.slice(0, length)
    groups.set(key, (groups.get(key) ?? 0) + 1)
  }
  return [...groups]
}

function Cell({ cell, view, day, selected, onSelect }) {
  if (!cell) return <span className="none" title={shortDay(day) + ': no clear footage'} />
  const strength = Math.min(Math.abs(cell.rise ?? 0) / FULL_COLOUR, 1) * 100
  const share = Math.round(cell.share)
  return (
    <button
      type="button"
      tabIndex={selected ? 0 : -1}
      aria-pressed={selected}
      className={cell.status === 'higher' ? 'cell flag' : 'cell'}
      data-dir={cell.rise > 0 ? 'up' : 'down'}
      style={{ '--k': strength + '%' }}
      onClick={() => onSelect({ view, day })}
      aria-label={`${viewName(view)}, ${shortDay(day)}: ${share} percent, ${STATUS[cell.status]}`}
    >
      {share}
    </button>
  )
}

export default function Ledger({ ledger, view, day, onSelect }) {
  const { days, views } = ledger
  const wrapper = useRef(null)

  function onKeyDown(event) {
    const arrow = ARROWS[event.key]
    if (!arrow) return
    event.preventDefault()
    let row = views.findIndex((v) => v.id === view)
    let column = days.indexOf(day)
    do {
      row += arrow[0]
      column += arrow[1]
    } while (views[row]?.cells[column] === null)
    if (!views[row]?.cells[column]) return
    onSelect({ view: views[row].id, day: days[column] })
    requestAnimationFrame(() => wrapper.current?.querySelector('[aria-pressed=true]')?.focus())
  }

  return (
    <div className="ledger-wrap" ref={wrapper}>
      <table className="ledger" onKeyDown={onKeyDown}>
        <caption className="visually-hidden">
          Percent of the watched time with smoke, per view and day
        </caption>
        <thead>
          <tr>
            <th rowSpan="3" scope="col" className="name">
              View
            </th>
            {spans(days, 4).map(([year, count]) => (
              <th key={year} colSpan={count} className="year">
                {year}
              </th>
            ))}
            <th rowSpan="3" scope="col" className="usual">
              Normal day
            </th>
          </tr>
          <tr>
            {spans(days, 7).map(([key, count]) => (
              <th key={key} colSpan={count} className="month">
                {month(key + '-01')}
              </th>
            ))}
          </tr>
          <tr>
            {days.map((d) => (
              <th key={d} scope="col" className={d === day ? 'date on' : 'date'}>
                {Number(d.slice(8))}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {views.map((row) => (
            <tr key={row.id} className={row.id === view ? 'on' : ''}>
              <th scope="row" className="name">
                {viewName(row.id)}
              </th>
              {row.cells.map((cell, i) => (
                <td key={days[i]}>
                  <Cell
                    cell={cell}
                    view={row.id}
                    day={days[i]}
                    selected={row.id === view && days[i] === day}
                    onSelect={onSelect}
                  />
                </td>
              ))}
              <td className="usual">
                <b>{Math.round(row.usual)}%</b>{' '}
                <span>
                  {Math.round(row.low)} to {Math.round(row.high)}
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export function Legend() {
  return (
    <div className="legend">
      <span>Cleaner than normal</span>
      <i className="ramp" aria-hidden="true">
        {[-100, -65, -30, 0, 30, 65, 100].map((step) => (
          <b
            key={step}
            data-dir={step > 0 ? 'up' : 'down'}
            style={{ '--k': Math.abs(step) + '%' }}
          />
        ))}
      </i>
      <span>Smokier than normal</span>
      <span className="key">
        <b className="cell flag" aria-hidden="true">
          62
        </b>{' '}
        marked: above 9 of 10 of its other days, and by 15 points or more
      </span>
    </div>
  )
}
