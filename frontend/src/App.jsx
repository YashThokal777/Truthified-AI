import { useState, useEffect, useRef } from 'react'
import Shader, { ShieldLogo } from './Shader.jsx'

// THE FRONTEND HOLDS NO SCORING LOGIC. Every number is computed by src/trust
// and served by src/api/main.py. A second implementation in the view is what
// caused the demo/report divergence on 8 August.

const BANDS = {
  'Very trustworthy': 'good',
  'Reasonably trustworthy': 'good',
  Mixed: 'mid',
  'Low trust': 'bad',
}

function Nav({ onHome }) {
  return (
    <div className="nav">
      <button className="brand" onClick={onHome}>
        <ShieldLogo size={26} />
        <span>Truthified AI</span>
      </button>
      <span className="muted">330 products · 66,689 opinion units</span>
    </div>
  )
}

function Landing({ onPick }) {
  const [q, setQ] = useState('')
  const [state, setState] = useState({})
  const [browse, setBrowse] = useState(null)

  // A 330-product catalogue is not guessable. Without a visible list the first
  // thing anyone types is something the corpus does not hold, and an honest
  // "not found" reads as a broken system rather than a small corpus.
  useEffect(() => {
    let ok = true
    fetch('/api/products?limit=12').then(r => r.json())
      .then(d => ok && setBrowse(d.products || [])).catch(() => {})
    return () => { ok = false }
  }, [])

  async function go(e) {
    e.preventDefault()
    if (!q.trim()) return
    setState({ loading: true })
    try {
      const d = await (await fetch(`/api/search?q=${encodeURIComponent(q)}`)).json()
      if (d.resolved) onPick(d.product_id)
      else setState({ candidates: d.candidates || [] })
    } catch (err) { setState({ error: String(err) }) }
  }

  return (
    <div className="fade">
      <div className="hero">
        <div className="pill"><b>Evidence</b> assessment, not product reviews</div>
        <h1>How much can you trust<br />what these reviews tell you?</h1>
        <p>
          We read every review and comment across Amazon, Flipkart and YouTube,
          then score the evidence — not the product.
        </p>

        <div className="searchwrap">
          <form className="searchbar" onSubmit={go}>
            <input value={q} onChange={e => setQ(e.target.value)}
                   placeholder="Try “boat rockerz 255 pro”…"
                   aria-label="Product name" />
            <button className="primary" type="submit" disabled={state.loading}>
              {state.loading ? 'Assessing…' : 'Assess'}
            </button>
          </form>
        </div>
      </div>

      {state.error && <div className="card"><p className="bad">{state.error}</p></div>}

      {state.candidates && (
        <div className="card fade">
          {/* Ambiguity is never resolved by guessing: a confident assessment of
              the WRONG product is worse than showing none. */}
          <h3>Not resolved to a single product</h3>
          {state.candidates.length === 0
            ? <p className="muted">Nothing in the catalogue matches that. The corpus is
                330 consumer-electronics products — anything outside it cannot be assessed.</p>
            : <>
                <p className="muted">These are the closest. Pick one, or refine the name.</p>
                <div className="grid" style={{ marginTop: 14 }}>
                  {state.candidates.map(c => (
                    <button className="tile" key={c.product_id}
                            onClick={() => onPick(c.product_id)}>
                      <div className="t">{c.title || c.product_id}</div>
                      <div className="n">{c.method}
                        {c.score != null && ` · ${c.score.toFixed(2)}`}</div>
                    </button>
                  ))}
                </div>
              </>}
        </div>
      )}

      {browse && browse.length > 0 && (
        <div className="card">
          <div className="rowbetween">
            <h3>Most evidence available</h3>
            <span className="muted">click to assess</span>
          </div>
          <div className="grid">
            {browse.map(p => (
              <button className="tile" key={p.product_id} onClick={() => onPick(p.product_id)}>
                <div className="t">{p.title || p.product_id}</div>
                <div className="n">{p.n_units.toLocaleString()} opinion units</div>
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

const SUGGESTIONS = [
  'How is the battery life?',
  'Were the reviews sudden or bursty?',
  'Is any of this sponsored?',
  'What do people complain about?',
]

function Chat({ productId }) {
  const [msgs, setMsgs] = useState([])
  const [q, setQ] = useState('')
  const [busy, setBusy] = useState(false)
  const end = useRef(null)

  useEffect(() => { end.current?.scrollIntoView({ behavior: 'smooth' }) }, [msgs, busy])

  async function send(text) {
    const question = (text ?? q).trim()
    if (!question || busy) return
    setMsgs(m => [...m, { me: true, text: question }])
    setQ(''); setBusy(true)
    try {
      const r = await fetch(
        `/api/product/${productId}/ask?q=${encodeURIComponent(question)}`)
      // Resolve BEFORE the updater: the callback passed to setMsgs is not
      // async, so awaiting inside it is a syntax error.
      const reply = await r.json()
      setMsgs(m => [...m, { me: false, ...reply }])
    } catch (err) {
      setMsgs(m => [...m, { me: false, summary: String(err), passages: [] }])
    }
    setBusy(false)
  }

  return (
    <div className="card">
      <h3>Ask about this evidence</h3>
      <p className="muted" style={{ marginTop: -6 }}>
        Answers are built from cited reviews that passed the authenticity filter.
        Nothing is generated — every sentence is a number from the scorer or a quote.
      </p>

      {msgs.length === 0 && (
        <div className="chips">
          {SUGGESTIONS.map(s => (
            <button className="chip" key={s} onClick={() => send(s)}>{s}</button>
          ))}
        </div>
      )}

      {msgs.length > 0 && (
        <div className="chat">
          {msgs.map((m, i) => (
            <div className={`msg ${m.me ? 'me' : 'ai'} fade`} key={i}>
              {m.me ? m.text : (
                <>
                  <div>{m.summary}</div>
                  {/* Abstention is an answer, shown as one rather than an error. */}
                  {m.abstained && (
                    <div className="muted" style={{ marginTop: 8 }}>
                      No answer is assembled from units that do not address the question.
                    </div>
                  )}
                  {m.passages?.length > 0 && (
                    <div className="cite">
                      {m.passages.map((p, j) => (
                        <div className="quote" key={j}>
                          <span className="m">
                            {p.timestamp ? p.timestamp.slice(0, 10) : 'no date'} · {p.source}
                            {' · similarity '}{p.similarity}
                            {p.unit_id?.startsWith('http') && <> · <a className="linky"
                              href={p.unit_id} target="_blank" rel="noreferrer">source</a></>}
                          </span>
                          {p.text}
                        </div>
                      ))}
                    </div>
                  )}
                </>
              )}
            </div>
          ))}
          {busy && <div className="msg ai typing"><span /><span /><span /></div>}
          <div ref={end} />
        </div>
      )}

      <form className="searchbar" style={{ marginTop: 14 }}
            onSubmit={e => { e.preventDefault(); send() }}>
        <input value={q} onChange={e => setQ(e.target.value)}
               placeholder="Ask something about these reviews…"
               aria-label="Question" />
        <button className="primary" type="submit" disabled={busy}>Ask</button>
      </form>
    </div>
  )
}

function Units({ productId, factor, onClose }) {
  const [d, setD] = useState(null)
  useEffect(() => {
    let ok = true
    fetch(`/api/product/${productId}/units?factor=${factor}&limit=40`)
      .then(r => r.json()).then(x => ok && setD(x))
    return () => { ok = false }
  }, [productId, factor])

  return (
    <div className="card fade">
      <div className="rowbetween">
        <h3>Evidence behind <span className="fkey">{factor}</span></h3>
        <button className="ghost" onClick={onClose}>close</button>
      </div>
      {!d ? <p className="muted">Loading…</p> : (
        <>
          <p className="muted">
            {d.n_returned} of {d.n_matching} units this factor reads.
          </p>
          {d.units.map((u, i) => (
            <div className="unit" key={i}>
              <div className="meta">
                <span>{u.timestamp ? u.timestamp.slice(0, 10) : 'no date'}</span>
                <span className="tag">{u.source}</span>
                {u.rating && <span>{'★'.repeat(Math.round(u.rating))}</span>}
                {u.verified_purchase === true && <span className="tag">verified</span>}
                {u.video_sponsored === true && <span className="tag warn">sponsored video</span>}
                {u.sentiment_label && <span className="tag off">{u.sentiment_label}</span>}
              </div>
              {u.text}
            </div>
          ))}
        </>
      )}
    </div>
  )
}

function Assessment({ productId, onBack }) {
  const [p, setP] = useState(null)
  const [err, setErr] = useState(null)
  const [open, setOpen] = useState(null)

  useEffect(() => {
    let ok = true
    setP(null); setErr(null)
    fetch(`/api/product/${productId}`)
      .then(async r => { if (!r.ok) throw new Error((await r.json()).detail || r.statusText)
                         return r.json() })
      .then(d => ok && setP(d)).catch(e => ok && setErr(String(e.message || e)))
    return () => { ok = false }
  }, [productId])

  if (err) return (
    <div className="card fade"><p className="bad">{err}</p>
      <button className="ghost" onClick={onBack}>← back</button></div>
  )
  if (!p) return <div className="card"><p className="muted">Scoring the evidence…</p></div>

  const shown = p.factors.filter(f => f.available)
    .sort((a, b) => b.contribution - a.contribution)
  const gone = p.factors.filter(f => !f.available)
  const maxc = Math.max(...shown.map(f => f.contribution), 1)

  return (
    <div className="fade">
      <div className="card">
        <button className="ghost" onClick={onBack} style={{ marginBottom: 14 }}>
          ← another product
        </button>
        <h2>{p.title || p.product_id}</h2>

        {p.refused ? (
          /* A refusal is a first-class outcome, not an error state. */
          <>
            <div className="scorerow">
              <div className="score" style={{ fontSize: 40 }}>Insufficient evidence</div>
            </div>
            <p style={{ marginTop: 14 }}>{p.refusal_reason}</p>
            <p className="muted">
              The system declines to score rather than guessing. Three independent
              annotators rated the refused products 3.37 against 4.68 for the scored
              ones — the gate agrees with human judgement, so this is validated
              behaviour, not a fallback.
            </p>
          </>
        ) : (
          <>
            <div className="scorerow">
              <div className={`score ${BANDS[p.band] || ''}`}>
                {p.display_number ? p.trust_score.toFixed(1) : '—'}
              </div>
              <div style={{ paddingBottom: 12 }}>
                <span className="bandtag">{p.band}</span>
                {p.confidence_interval && (
                  <div className="muted" style={{ marginTop: 8 }}>
                    95% CI {p.confidence_interval[0].toFixed(1)}–{p.confidence_interval[1].toFixed(1)}
                  </div>
                )}
              </div>
            </div>
            <div className="stack" style={{ marginTop: 16 }}>
              <span className="tag">{p.n_credible}/{p.n_total} credible units</span>
              {Object.entries(p.per_source).map(([s, n]) =>
                <span className="tag" key={s}>{s} {n}</span>)}
              {p.single_source && <span className="tag warn">single source · reduced basis</span>}
            </div>
          </>
        )}
      </div>

      {!p.refused && (
        <div className="card">
          <div className="rowbetween">
            <h3>Factor breakdown</h3>
            <span className="muted">contributions sum to the score</span>
          </div>
          {shown.map(f => (
            <div className="frow" key={f.key}>
              <div>
                <div className="fname">
                  <span className="fkey">{f.key}</span> {f.name}
                </div>
                <div className="fbar" style={{ marginTop: 8 }}>
                  <i style={{ width: `${(f.contribution / maxc) * 100}%` }} />
                </div>
              </div>
              <div className="num">{f.value.toFixed(3)} × {f.weight.toFixed(2)}</div>
              <div style={{ textAlign: 'right' }}>
                <div className="num" style={{ color: 'var(--fg)', fontWeight: 600 }}>
                  {f.contribution.toFixed(2)}
                </div>
                <button className="linky" style={{ fontSize: 12.5 }}
                        onClick={() => setOpen(f.key)}>evidence →</button>
              </div>
            </div>
          ))}
          {gone.length > 0 && (
            <p className="muted" style={{ marginTop: 14 }}>
              Dropped for this product, weights renormalised:{' '}
              {gone.map(f => <span className="tag off" key={f.key}
                                   style={{ marginRight: 6 }}>{f.key}</span>)}
            </p>
          )}
        </div>
      )}

      {open && <Units productId={productId} factor={open} onClose={() => setOpen(null)} />}
      {!p.refused && <Chat productId={productId} />}

      <div className="card">
        <h3>What each factor means — and its limits</h3>
        {/* Wording comes from the API so it lives in ONE place. Two hand-written
            caveat blocks have already gone stale in this project. */}
        {p.factors.map(f => (
          <p className="caveat" key={f.key}>
            <b>{f.key} {f.name}</b>
            {f.status === 'closed' && <span className="tag warn" style={{ marginLeft: 8 }}>closed</span>}
            {!f.available && f.status !== 'closed' &&
              <span className="tag off" style={{ marginLeft: 8 }}>not available here</span>}
            <br />{f.caveat}
          </p>
        ))}
        <p className="muted">
          This assesses the evidence, not the product. A low score means the
          reviews are hard to trust — not that the product is bad.
        </p>
      </div>
    </div>
  )
}

export default function App() {
  const [pid, setPid] = useState(null)
  return (
    <>
      <Shader />
      <div className="wrap">
        <Nav onHome={() => setPid(null)} />
        {pid
          ? <Assessment productId={pid} onBack={() => setPid(null)} />
          : <Landing onPick={setPid} />}
      </div>
    </>
  )
}
