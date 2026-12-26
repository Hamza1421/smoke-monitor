import React, { useEffect } from 'react'
import Accuracy from './Accuracy.jsx'
import Check from './Check.jsx'
import Compare from './Compare.jsx'
import Days from './Days.jsx'
import { Failed } from './Failed.jsx'
import { useApi, useQuery } from './util.js'

const TABS = {
  days: 'Days',
  compare: 'Before and after',
  check: 'Check a clip',
  accuracy: 'How accurate is it',
}
const DEFAULTS = { tab: 'days', view: '', day: '', normal: 'all', t: '' }

export default function App() {
  const [query, setQuery] = useQuery(DEFAULTS)
  const ledger = useApi('/api/ledger?normal_days=' + query.normal)
  const tab = query.tab in TABS ? query.tab : 'days'

  useEffect(() => {
    document.title = TABS[tab] + ', Smoke Monitor'
  }, [tab])

  function page() {
    if (ledger.error) {
      return <Failed what="The day table" error={ledger.error} retry={ledger.retry} />
    }
    if (!ledger.data) return <div className="skeleton" aria-label="Loading the day table" />
    if (tab === 'compare') return <Compare ledger={ledger.data} />
    if (tab === 'check') return <Check />
    if (tab === 'accuracy') return <Accuracy />
    return <Days ledger={ledger.data} query={query} setQuery={setQuery} />
  }

  const link = (event, patch) => {
    event.preventDefault()
    setQuery(patch)
  }

  return (
    <>
      <header className="bar">
        <div className="container bar-in">
          <a
            className="mark"
            href="/"
            onClick={(event) => link(event, { tab: 'days', view: '', day: '', t: '' })}
          >
            Smoke Monitor
          </a>
          <nav aria-label="Pages">
            {Object.entries(TABS).map(([key, name]) => (
              <a
                key={key}
                href={'?tab=' + key}
                aria-current={tab === key ? 'page' : undefined}
                onClick={(event) => link(event, { tab: key })}
              >
                {name}
              </a>
            ))}
          </nav>
        </div>
      </header>
      <main className="container">{page()}</main>
      <footer className="container foot">
        <p>
          Clips: Project RISE (CC0), one camera near Pittsburgh cut into 15 views, 28 scattered days
          from May 2018 to August 2019. The page shows how much of the time smoke is visible. It
          does not measure emissions in tons and cannot name the gas.
        </p>
      </footer>
    </>
  )
}
