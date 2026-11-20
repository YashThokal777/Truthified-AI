import { useState, useEffect } from 'react'
import { Icon, StatusIcon } from './icons.jsx'
import { asinQs } from '../routes.js'

// GET /api/product/{id}/summary -- "what people like / dislike", grounded in
// the same pros/cons the API returns (llm_summary.py's NFR11 boundary still
// applies: what reviewers said, never whether the product is good). Renders
// nothing for a refused product and a one-line note when unavailable.
export function AiSummary({ productId, title, refused }) {
  const [d, setD] = useState(null)

  useEffect(() => {
    if (refused) { setD(null); return }
    let ok = true
    setD(null)
    fetch(`/api/product/${productId}/summary?title=${encodeURIComponent(title)}${asinQs()}`)
      .then(r => r.json())
      .then(x => ok && setD(x))
      .catch(() => ok && setD({ available: false, reason: 'could not be loaded' }))
    return () => { ok = false }
  }, [productId, title, refused])

  if (refused) return null

  if (!d) {
    return (
      <div className="grid2" aria-busy="true">
        {['What people like', 'What people dislike'].map(h => (
          <div className="card" key={h}>
            <div className="cardtitle">{h}</div>
            <div className="skel" /><div className="skel" /><div className="skel short" />
          </div>
        ))}
      </div>
    )
  }

  if (!d.available) {
    return (
      <p className="smallnote">
        <Icon.info size={14} /> Review summary not available{d.reason ? `: ${d.reason}` : '.'}
      </p>
    )
  }

  return (
    <div className="grid2">
      <SummaryCard heading="What people like" items={d.pros || []} tone="ok" />
      <SummaryCard heading="What people dislike" items={d.cons || []} tone="warn" />
    </div>
  )
}

function SummaryCard({ heading, items, tone }) {
  const [all, setAll] = useState(false)
  const visible = all ? items : items.slice(0, 3)
  return (
    <div className="card">
      <div className="cardtitle">{heading}</div>
      {items.length === 0 ? (
        <p className="muted" style={{ fontSize: 15 }}>Nothing stood out.</p>
      ) : (
        <div className="bullets">
          {visible.map((t, i) => (
            <div className="bullet" key={i}><StatusIcon tone={tone} size={18} /><span>{t}</span></div>
          ))}
        </div>
      )}
      {items.length > 3 && (
        <button className="textlink" style={{ marginTop: 14 }} onClick={() => setAll(v => !v)}>
          {all ? 'Show less' : `Show ${items.length - 3} more`}
        </button>
      )}
    </div>
  )
}
