import React from 'react'
import { Failed } from './Failed.jsx'
import { useApi } from './util.js'

const RISES = [10, 20, 30]
const SCOPES = [
  ['one view', 'One view'],
  ['whole plant', 'All 15 views'],
]
const percent = (share) => Math.round(share * 100) + '%'

function testRows({ detector_checks: detector, indicators, alerts }) {
  const rows = []
  if (detector) {
    const { mean, clips } = detector.other_plants
    rows.push(
      [
        'Is there smoke in one clip?',
        'F 0.85',
        'Average of the six test splits of the RISE authors. Their own best model has 0.82.',
      ],
      [
        'The same, on plants it never saw',
        'F ' + mean.toFixed(2),
        `${clips} clips from two other plants. A new site needs its own labelled clips.`,
      ],
    )
  }
  if (alerts) {
    const daily = alerts.daily_all_clips
    const plant = alerts.plant_day.model_all
    const calls = alerts.alert['15']
    rows.push(
      [
        'How far is one day’s smoke share off?',
        daily.mean_abs_error.toFixed(1) + ' points',
        `Average over ${calls.camera_days} view-days, against people’s labels from the same day. ` +
          `${percent(daily.within_10)} are within 10 points, and the worst is ` +
          `${Math.round(daily.worst)} points off.`,
      ],
      [
        'The same, for all 15 views together',
        plant.mean_abs_error.toFixed(1) + ' points',
        'Errors of single views partly cancel out.',
      ],
      [
        'Does “smokier than normal” agree with people?',
        `${calls.both} of ${calls.people_higher}`,
        `People’s labels flag ${calls.people_higher} view-days and the model finds ${calls.both} of ` +
          `them. It flags ${calls.model_higher} in total, so ${calls.model_higher - calls.both} are ` +
          'false alarms. It never says the opposite.',
      ],
    )
  }
  if (indicators) {
    rows.push([
      'Does a drawn smoke outline help?',
      'No',
      `The outline model ranks a smoky clip above a clean one ${percent(indicators.area.auc)} of ` +
        `the time, which is a coin flip. The video model does it ${percent(indicators.score.auc)} ` +
        'of the time, so only the video model is used.',
    ])
  }
  return rows
}

function Tests({ rows }) {
  return (
    <div className="scroll">
      <table className="tests">
        <thead>
          <tr>
            <th scope="col">Question</th>
            <th scope="col">Result</th>
            <th scope="col">What it means</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([question, result, meaning]) => (
            <tr key={question}>
              <td>{question}</td>
              <td className="val">{result}</td>
              <td>{meaning}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function Power({ rows }) {
  const lengths = [...new Set(rows.map((row) => row.days_each))]

  function cells(days, scope) {
    const row = rows.find((r) => r.where === scope && r.days_each === days)
    return RISES.map((rise) => {
      const chance = row['plus_' + rise]
      return (
        <td key={scope + rise} className={chance >= 0.8 ? 'val good' : 'val'}>
          {percent(chance)}
        </td>
      )
    })
  }

  return (
    <div className="scroll">
      <table className="tests power">
        <thead>
          <tr>
            <th scope="col" rowSpan="2">
              Days on each side
            </th>
            {SCOPES.map(([scope, name]) => (
              <th key={scope} colSpan="3" scope="colgroup">
                {name}, smoke rises by
              </th>
            ))}
          </tr>
          <tr>
            {SCOPES.flatMap(([scope]) =>
              RISES.map((rise) => (
                <th key={scope + rise} scope="col">
                  {rise} points
                </th>
              )),
            )}
          </tr>
        </thead>
        <tbody>
          {lengths.map((days) => (
            <tr key={days}>
              <td>{days}</td>
              {SCOPES.flatMap(([scope]) => cells(days, scope))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export default function Accuracy() {
  const { data, error, retry } = useApi('/api/accuracy')
  if (error) return <Failed what="The test results" error={error} retry={retry} />
  if (!data) return <div className="skeleton" aria-label="Loading the test results" />

  return (
    <>
      <section className="top">
        <div>
          <h1>How far to trust these numbers</h1>
          <p>
            Every view was scored by a model that never trained on that view. The views come from
            one wide camera and partly overlap.
          </p>
        </div>
      </section>
      <Tests rows={testRows(data)} />
      {data.alerts && (
        <section className="chance">
          <h2>How big must a change be before it shows?</h2>
          <p>
            Chance that the before and after page notices a real rise. Days differ by about{' '}
            {Math.round(data.alerts.day_to_day_swing.people)} points anyway, so a few days are
            rarely enough. Bold is 80% or better.
          </p>
          <Power rows={data.alerts.power} />
        </section>
      )}
      <div className="about">
        <section>
          <h2>Where it goes wrong</h2>
          <ul>
            <li>Smoke inside a thick steam cloud is often missed.</li>
            <li>Errors come in whole days: on one bad day every clip can be scored too low.</li>
            <li>Fog and darkness hide smoke. Such clips are left out, but light haze is not.</li>
            <li>
              The mark compares a view with itself, so about one day in ten gets one even at a
              steady plant.
            </li>
            <li>
              The test footage has only 28 days, spread over 15 months, so “normal” is known
              roughly.
            </li>
          </ul>
        </section>
        <section>
          <h2>What it cannot do</h2>
          <ul>
            <li>Give tons of CO₂ or any other amount.</li>
            <li>Name the gas. Many gases are invisible to a normal camera.</li>
            <li>Prove a breach of the law. That needs a certified observer or instrument.</li>
            <li>Work at night.</li>
          </ul>
        </section>
      </div>
    </>
  )
}
