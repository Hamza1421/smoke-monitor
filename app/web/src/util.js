import { useCallback, useEffect, useState } from 'react'

const PLANT_TIME_ZONE = 'America/New_York'
const plantTime = new Intl.DateTimeFormat('en-GB', {
  timeZone: PLANT_TIME_ZONE,
  hour: '2-digit',
  minute: '2-digit',
})

function formatDay(day, options) {
  const date = new Date(day + 'T12:00:00Z')
  return new Intl.DateTimeFormat('en-GB', { timeZone: 'UTC', ...options }).format(date)
}

export const viewName = (view) => 'View ' + view.split('-')[1]
export const longDay = (day) => formatDay(day, { day: 'numeric', month: 'long', year: 'numeric' })
export const shortDay = (day) => formatDay(day, { day: 'numeric', month: 'short', year: 'numeric' })
export const month = (day) => formatDay(day, { month: 'short' })
export const clock = (seconds) => plantTime.format(new Date(seconds * 1000))

/** Hour of the day at the plant, with minutes as a fraction. */
export function plantHour(seconds) {
  const [hours, minutes] = clock(seconds).split(':')
  return Number(hours) + Number(minutes) / 60
}

export function signed(value) {
  const sign = value > 0 ? '+' : value < 0 ? '\u2212' : ''
  return sign + Math.abs(value).toFixed(0)
}

/** Load JSON. The old data stays on screen until the next answer arrives. */
export function useApi(url) {
  const [state, setState] = useState({ data: null, error: null })
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    if (!url) return
    const controller = new AbortController()
    setState((old) => ({ ...old, error: null }))

    async function load() {
      try {
        const response = await fetch(url, { signal: controller.signal })
        const data = await response.json()
        if (!response.ok) {
          throw new Error(data.detail || 'The server answered ' + response.status)
        }
        setState({ data, error: null })
      } catch (error) {
        if (error.name !== 'AbortError') setState({ data: null, error: error.message })
      }
    }
    load()
    return () => controller.abort()
  }, [url, attempt])

  return { ...state, retry: () => setAttempt(attempt + 1) }
}

/** Page state kept in the address, so views can be bookmarked and the Back button works. */
export function useQuery(defaults) {
  const read = () => ({
    ...defaults,
    ...Object.fromEntries(new URLSearchParams(window.location.search)),
  })
  const [query, setState] = useState(read)

  useEffect(() => {
    const onBack = () => setState(read())
    window.addEventListener('popstate', onBack)
    return () => window.removeEventListener('popstate', onBack)
  }, [])

  const setQuery = useCallback((patch, addToHistory = true) => {
    setState((old) => {
      const next = { ...old, ...patch }
      const changed = Object.entries(next).filter(
        ([key, value]) => value && value !== defaults[key],
      )
      const search = changed.length ? '?' + new URLSearchParams(changed) : ''
      if (search !== window.location.search) {
        const method = addToHistory ? 'pushState' : 'replaceState'
        window.history[method](null, '', search || window.location.pathname)
      }
      return next
    })
  }, [])

  return [query, setQuery]
}
