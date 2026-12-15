'use client'

import { useEffect, useState } from 'react'
import { ChevronDown, Flag, RefreshCw } from 'lucide-react'
import { apiFetch } from '@/lib/api'
import type { DetectResponse } from '@/types/api'

type Decision = {
  id: string
  timestamp: string
  action: string
  mode: string
  verdict: string | null
  reason: string
  probability: number | null
  source: string
  false_positive: boolean
  error: string | null
  span?: { start: number; end: number; score_drop: number } | null
}
type Summary = { counts: Record<string, number | null>; events: Decision[] }
const labels: Record<string,string> = {
  total: 'Scanned', benign: 'Benign', malicious: 'Malicious', review: 'Review',
  blocked: 'Blocked', false_positives: 'Reported false positives', mean_latency_ms: 'Avg. latency (ms)',
}

export default function EventHistory({ latest }: { latest: DetectResponse | null }) {
  const [data, setData] = useState<Summary>()
  const [error, setError] = useState('')
  const [feedbackError, setFeedbackError] = useState('')
  const [filter, setFilter] = useState('All')
  const [revision, setRevision] = useState(0)
  const [expanded, setExpanded] = useState(false)

  useEffect(() => {
    let active = true
    async function refresh() {
      try {
        const summary = await apiFetch<Summary>('/api/v1/events')
        if (active) {
          setData(summary)
          setError('')
        }
      } catch {
        if (active) setError('Event journal unavailable. Retrying automatically.')
      }
    }
    void refresh()
    const timer = setInterval(refresh, 5000)
    return () => { active = false; clearInterval(timer) }
  }, [latest, revision])

  async function feedback(id: string) {
    setFeedbackError('')
    try {
      await apiFetch('/api/v1/events/' + id + '/false-positive', {method: 'POST'})
      setRevision(n => n + 1)
    } catch { setFeedbackError('Feedback could not be saved.') }
  }

  const events = data?.events.filter(e => filter === 'All' || e.action === filter) ?? []
  return <section className="journal">
    <div className="section-title"><h2>Security events</h2>
      <button className="clear" onClick={() => setRevision(n => n + 1)}><RefreshCw size={15}/> Refresh</button>
    </div>
    {error && <p role="alert">{error}</p>}
    {data && <>
      <div className="totals panel">
        {Object.entries(labels).map(([key,label]) => <div key={key}>
          <small>{label}</small>
          <strong>{data.counts[key]?.toLocaleString(undefined,{maximumFractionDigits:1}) ?? '—'}</strong>
        </div>)}
      </div>
      <div className="section-title"><h3>Recent decisions</h3>
        <select aria-label="Filter recent decisions by action" value={filter}
          onChange={e => { setFilter(e.target.value); setExpanded(false) }}>
          <option value="All">All actions</option><option>ALLOW</option><option>REVIEW</option><option>BLOCK</option>
        </select>
      </div>
      {feedbackError && <p role="alert">{feedbackError}</p>}
      {events.length === 0 && <p>No matching events in the latest {data.events.length} decisions.</p>}
      {events.slice(0, expanded ? 50 : 5).map(e => <details key={e.id}>
        <summary>
          <span className="action" data-action={e.action}>{e.action}</span>
          <strong>{e.source}</strong>
          <span>{e.verdict ?? 'Error'} · {e.probability?.toFixed(3) ?? '—'}</span>
          <time dateTime={e.timestamp}>{new Date(e.timestamp).toLocaleString()}</time>
          <ChevronDown size={17}/>
        </summary>
        <div className="event-info">
          <p>{e.reason}{e.error && ' · ' + e.error}</p>
          <small>{e.mode} mode · Event {e.id}</small>
          {e.span && <p>Removing characters {e.span.start}–{e.span.end} reduced the score by {e.span.score_drop.toFixed(3)}.</p>}
          {e.verdict === 'malicious' && <button className="secondary" disabled={e.false_positive} onClick={() => feedback(e.id)}>
            <Flag size={15}/>{e.false_positive ? 'Feedback recorded' : 'Report false positive'}
          </button>}
        </div>
      </details>)}
      {events.length > 5 && <button className="text-link" onClick={() => setExpanded(!expanded)}>
        {expanded ? 'Show fewer' : 'Show all ' + events.length + ' recent decisions'}
      </button>}
    </>}
  </section>
}
