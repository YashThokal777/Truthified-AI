import { useState, useEffect } from 'react'

// THE FRONTEND HOLDS NO SCORING LOGIC. Every number here is computed by
// src/trust and served by src/api/main.py. If a value needs deriving, it is
// derived on the server -- a second implementation in the view is what caused
// the demo/report divergence on 8 August.

const BANDS = {
  'Very trustworthy': 'good',
  'Reasonably trustworthy': 'good',
  Mixed: 'mid',
  'Low trust': 'bad',
}

function Search({ onPick }) {
  const [q, setQ] = useState('')
  const [state, setState] = useState({ loading: false })
  const [browse, setBrowse] = useState(null)

  // A 330-product catalogue is not guessable. Without this the first thing a
  // visitor types is something that is not in the corpus ("iphone"), and the
  // honest "not found" reads as a broken system rather than a small corpus.
  useEffect(() => {
    let alive = true
    fetch('/api/products?limit=24')
      .then((r) => r.json())
      .then((d) => alive && setBrowse(d.products || []))
      .catch(() => {})
    return () => { alive = false }
  }, [])

  async function go(e) {
    e.preventDefault()
    if (!q.trim()) return
    setState({ loading: true })
    try {
      const r = await fetch(`/api/search?q=${encodeURIComponent(q)}`)
      const data = await r.json()
      if (data.resolved) {
        onPick(data.product_id)
        setState({ loading: false })
      } else {
        setState({ loading: false, candidates: data.candidates || [] })
      }
    } catch (err) {
      setState({ loading: false, error: String(err) })
    }
  }

  return (
    <div className="card">
      <form onSubmit={go} className="searchbar">
        <input
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder='Product name, e.g. "boat rockerz 255 pro"'
          aria-label="Product name"
        />
        <button type="submit">Assess</button>
      </form>
      {state.loading && <p className="muted">Resolving…</p>}
      {state.error && <p className="bad">{state.error}</p>}
      {state.candidates && (
        <div>
          {/* Ambiguity is never resolved by guessing: showing a confident
              assessment of the wrong product is worse than showing none. */}
          <p className="muted">
            Could not resolve that to a single product. Closest matches:
          </p>
          {state.candidates.length === 0 && (
            <p className="muted">Nothing in the catalogue is close to that name.</p>
          )}
          <ul className="candidates">
            {state.candidates.map((c) => (
              <li key={c.product_id}>
                <button className="linky" onClick={() => onPick(c.product_id)}>
                  {c.title || c.product_id}
                </button>
                <span className="muted"> {c.score != null ? c.score.toFixed(2) : ''} [{c.method}]</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {browse && browse.length > 0 && (
        <div className="browse">
          <p className="muted">
            Or pick one of the {browse.length} products with the most evidence.
            The corpus is 330 products of consumer electronics — a product that
            is not in it cannot be assessed, and the system says so rather than
            guessing.
          </p>
          <ul className="candidates">
            {browse.map((p) => (
              <li key={p.product_id}>
                <button className="linky" onClick={() => onPick(p.product_id)}>
                  {p.title || p.product_id}
                </button>
                <span className="muted"> {p.n_units} units</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}

function Units({ productId, factor, onClose }) {
  const [data, setData] = useState(null)
  useEffect(() => {
    let alive = true
    fetch(`/api/product/${productId}/units?factor=${factor}&limit=40`)
      .then((r) => r.json())
      .then((d) => alive && setData(d))
    return () => { alive = false }
  }, [productId, factor])

  return (
    <div className="card">
      <div className="rowbetween">
        <h3>Evidence behind {factor}</h3>
        <button className="linky" onClick={onClose}>close</button>
      </div>
      {!data && <p className="muted">Loading…</p>}
      {data && (
        <>
          <p className="muted">
            Showing {data.n_returned} of {data.n_matching} units this factor reads.
          </p>
          {data.units.map((u, i) => (
            <div className="unit" key={i}>
              <div className="meta">
                {u.timestamp ? u.timestamp.slice(0, 10) : 'no date'} · {u.source}
                {u.rating ? ` · ${'★'.repeat(Math.round(u.rating))}` : ''}
                {u.verified_purchase === true ? ' · verified' : ''}
                {u.video_sponsored === true ? ' · SPONSORED VIDEO' : ''}
                {u.sentiment_label ? ` · ${u.sentiment_label}` : ''}
              </div>
              <div>{u.text}</div>
            </div>
          ))}
        </>
      )}
    </div>
  )
}

function Ask({ productId }) {
  const [q, setQ] = useState('')
  const [res, setRes] = useState(null)
  const [busy, setBusy] = useState(false)

  async function go(e) {
    e.preventDefault()
    if (!q.trim()) return
    setBusy(true)
    const r = await fetch(`/api/product/${productId}/ask?q=${encodeURIComponent(q)}`)
    setRes(await r.json())
    setBusy(false)
  }

  return (
    <div className="card">
      <h3>Ask about this evidence</h3>
      <form onSubmit={go} className="searchbar">
        <input value={q} onChange={(e) => setQ(e.target.value)}
               placeholder='e.g. "how is the battery life?"'
               aria-label="Question about this product's evidence" />
        <button type="submit">Ask</button>
      </form>
      {busy && <p className="muted">Searching the credible evidence…</p>}
      {res && (
        <>
          <p>{res.summary}</p>
          {/* Abstention is a valid answer, shown as one rather than as an error. */}
          {res.abstained && <p className="muted">No answer is offered rather than
            assembling one from units that do not address the question.</p>}
          {res.passages.map((p, i) => (
            <div className="unit" key={i}>
              <div className="meta">
                {p.timestamp ? p.timestamp.slice(0, 10) : 'no date'} · {p.source} ·
                similarity {p.similarity} · <a href={p.unit_id} target="_blank"
                  rel="noreferrer">source</a>
              </div>
              <div>{p.text}</div>
            </div>
          ))}
          <p className="muted">{res.note}</p>
        </>
      )}
    </div>
  )
}

function Assessment({ productId, onBack }) {
  const [p, setP] = useState(null)
  const [err, setErr] = useState(null)
  const [openFactor, setOpenFactor] = useState(null)

  useEffect(() => {
    let alive = true
    setP(null); setErr(null)
    fetch(`/api/product/${productId}`)
      .then(async (r) => {
        if (!r.ok) throw new Error((await r.json()).detail || r.statusText)
        return r.json()
      })
      .then((d) => alive && setP(d))
      .catch((e) => alive && setErr(String(e.message || e)))
    return () => { alive = false }
  }, [productId])

  if (err) return <div className="card"><p className="bad">{err}</p>
    <button className="linky" onClick={onBack}>back</button></div>
  if (!p) return <div className="card"><p className="muted">Scoring…</p></div>

  const available = p.factors.filter((f) => f.available)
    .sort((a, b) => b.contribution - a.contribution)
  const missing = p.factors.filter((f) => !f.available)

  return (
    <>
      <div className="card">
        <button className="linky" onClick={onBack}>← another product</button>
        <h2>{p.title || p.product_id}</h2>

        {/* A refusal is a first-class outcome, not an error state. */}
        {p.refused ? (
          <div className="refused">
            <div className="scorebig">Insufficient evidence</div>
            <p>{p.refusal_reason}</p>
            <p className="muted">
              The system declines to score rather than guessing. Human annotators
              rate these products lower too — that agreement is a validated
              result, not a fallback.
            </p>
          </div>
        ) : (
          <>
            <div className={`scorebig ${BANDS[p.band] || ''}`}>
              {p.display_number ? p.trust_score.toFixed(1) : '—'}
              <span className="band"> {p.band}</span>
            </div>
            {p.confidence_interval && (
              <p className="muted">
                95% CI {p.confidence_interval[0].toFixed(1)} –{' '}
                {p.confidence_interval[1].toFixed(1)}
                {p.single_source && ' · single-source: reduced evidence basis'}
              </p>
            )}
            <p className="muted">
              {p.n_credible}/{p.n_total} credible units · sources{' '}
              {Object.entries(p.per_source).map(([s, n]) => `${s}:${n}`).join(', ')}
            </p>
          </>
        )}
      </div>

      {!p.refused && (
        <div className="card">
          <h3>Factor breakdown</h3>
          <p className="muted">Contributions sum to the score. Click one to see its evidence.</p>
          <table>
            <thead>
              <tr><th>factor</th><th>value</th><th>weight</th><th>contribution</th><th></th></tr>
            </thead>
            <tbody>
              {available.map((f) => (
                <tr key={f.key}>
                  <td><strong>{f.key}</strong> {f.name}</td>
                  <td>{f.value.toFixed(4)}</td>
                  <td>{f.weight.toFixed(4)}</td>
                  <td>{f.contribution.toFixed(2)}</td>
                  <td>
                    <button className="linky" onClick={() => setOpenFactor(f.key)}>
                      evidence
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {missing.length > 0 && (
            <p className="muted">
              Unavailable for this product and dropped, weights renormalised:{' '}
              {missing.map((f) => f.key).join(', ')}
            </p>
          )}
        </div>
      )}

      {openFactor && (
        <Units productId={productId} factor={openFactor}
               onClose={() => setOpenFactor(null)} />
      )}

      {!p.refused && <Ask productId={productId} />}

      <div className="card">
        <h3>What each factor means, and its limits</h3>
        {/* Wording comes from the API so it exists in ONE place. A hand-written
            caveat block has gone stale twice in this project already. */}
        {p.factors.map((f) => (
          <p key={f.key} className="caveat">
            <strong>{f.key} {f.name}</strong>
            {f.status === 'closed' && <span className="tag">closed</span>}
            {!f.available && f.status !== 'closed' &&
              <span className="tag">not available here</span>}
            <br />{f.caveat}
          </p>
        ))}
        <p className="muted">
          This is an assessment of the EVIDENCE, not of the product. A low score
          means the reviews are hard to trust, not that the product is bad.
        </p>
      </div>
    </>
  )
}

export default function App() {
  const [productId, setProductId] = useState(null)
  return (
    <div className="wrap">
      <header>
        <h1>Truthified AI</h1>
        <p className="muted">
          Cross-platform review intelligence — how much can you trust what these
          reviews tell you?
        </p>
      </header>
      {productId
        ? <Assessment productId={productId} onBack={() => setProductId(null)} />
        : <Search onPick={setProductId} />}
    </div>
  )
}
