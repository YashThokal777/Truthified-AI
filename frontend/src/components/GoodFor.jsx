import { useState, useEffect } from 'react'
import { Icon, StatusIcon } from './icons.jsx'
import { asinQs } from '../routes.js'

// GET /api/product/{id}/good-for -- src/intelligence/good_for.py. Who the
// product suits and who should look elsewhere, each line backed by the
// credible reviews / spec rows it cites (tap a line to see them). Display
// only; renders nothing for a refused product.
const KIND = { review: 'Review', spec: 'Spec sheet' }
const SOURCE = { amazon: 'Amazon', reddit: 'Reddit', youtube: 'YouTube', youtube_transcript: 'YouTube creator', flipkart: 'Flipkart' }

export function GoodFor({ productId, title, refused }) {
  const [d, setD] = useState(null)

  useEffect(() => {
    if (refused) { setD(null); return }
    let ok = true
    setD(null)
    fetch(`/api/product/${productId}/good-for?title=${encodeURIComponent(title)}${asinQs()}`)
      .then(r => r.json())
      .then(x => ok && setD(x))
      .catch(() => ok && setD({ available: false }))
    return () => { ok = false }
  }, [productId, title, refused])

  if (refused || (d && !d.available)) return null

  return (
    <section className="card lg goodfor" aria-busy={!d}>
      <div className="goodfor-head">
        <h2>What it’s good for</h2>
        {d && <span className="faint">{d.method === 'ai'
          ? `From ${d.n_reviews} credible reviews${d.n_specs ? ' and the spec sheet' : ''}`
          : 'From feature scores and the listing'}</span>}
      </div>
      {!d ? (
        <div className="grid2"><div><div className="skel" /><div className="skel short" /></div>
          <div><div className="skel" /><div className="skel short" /></div></div>
      ) : (
        <div className="grid2">
          <UseList heading="Good for" items={d.good_for} tone="ok" empty="Nothing clear-cut." />
          <UseList heading="Not ideal for" items={d.not_ideal_for} tone="warn"
                   empty="No repeated complaint points to a group it doesn’t suit." />
        </div>
      )}
      {d?.method === 'ai' && (
        <p className="smallnote" style={{ marginTop: 14 }}>
          <Icon.info size={14} />
          <span>Written by a language model from the reviews and specs shown under each line; a line that
            couldn’t be backed by at least two of them was left out. Not part of either score.</span>
        </p>
      )}
    </section>
  )
}

function UseList({ heading, items, tone, empty }) {
  const [open, setOpen] = useState(null)
  return (
    <div>
      <div className="cardtitle">{heading}</div>
      {items.length === 0 ? <p className="muted" style={{ fontSize: 15 }}>{empty}</p> : (
        <div className="uses">
          {items.map((it, i) => (
            <div key={it.use} className="use">
              <button className="use-btn" aria-expanded={open === i} disabled={!it.evidence.length}
                      onClick={() => setOpen(v => (v === i ? null : i))}>
                <StatusIcon tone={tone} size={18} />
                <span><b>{it.use}</b><span className="use-why">{it.why}</span></span>
              </button>
              {open === i && (
                <ul className="cited">
                  {it.evidence.map((e, j) => (
                    <li key={j}>
                      <span className="cited-kind">{e.kind === 'spec' ? KIND.spec : `${SOURCE[e.source] || e.source} review`}</span>
                      <span>{e.text}</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
