import { useState, useEffect, useRef } from 'react'
import Shader, { ShieldLogo } from './Shader.jsx'
import Landing from './Landing.jsx'
import { motion, useReducedMotion } from './motion-kit.jsx'

// THE FRONTEND HOLDS NO SCORING LOGIC. Every number is computed by src/trust
// and served by src/api/main.py.
//
// It also shows NOTHING THE SYSTEM CANNOT PRODUCE. The Stitch mockups this
// design is drawn from included an "AI Confidence 91%" dial (no such
// quantity exists; there is a confidence INTERVAL, which means the
// opposite), an Alternatives tab (no recommender, FR33-34 descoped), and a
// per-feature score out of 10 ("Battery +7.2") that reads as a verdict on
// the PRODUCT rather than a description of the evidence -- NFR11 forbids
// exactly that. Those are omitted rather than faked. Two other mockup
// elements were rejected in an earlier pass and later built for real once
// the reason for rejecting them stopped applying: a Reddit source chip
// (rejected while Reddit carried zero data; built once src/collect/
// reddit_live.py made it real) and per-source progress during analysis
// (rejected while scoring was ~2s and animated bars would have been
// theatre; see AnalysisProgress below for what changed). For a project
// whose contribution is measurement honesty, a facade over absent
// capabilities is the most damaging thing this UI could do -- but so is
// refusing a real capability because a mockup once showed a fake version
// of it first.

const BANDS = {
  'Very trustworthy': 'good',
  'Reasonably trustworthy': 'good',
  Mixed: 'mid',
  'Low trust': 'bad',
}
const RING = { good: '#4edea3', mid: '#F59E0B', bad: '#EF4444' }

function Nav({ onHome }) {
  return (
    <div className="nav">
      <button className="brand" onClick={onHome}>
        <ShieldLogo size={26} /><span>Truthified AI</span>
      </button>
      <span className="muted">330 products · 66,689 opinion units</span>
    </div>
  )
}

// Three-segment bar (positive/neutral/negative), never a single number --
// collapsing to one figure is exactly what would turn "62% of mentions were
// positive" into something that reads as a 6.2/10 product score, which is
// the NFR11 line this section exists on the right side of.
function SentimentBar({ dist, small }) {
  const pos = Math.round((dist.positive ?? 0) * 100)
  const neu = Math.round((dist.neutral ?? 0) * 100)
  const neg = Math.max(0, 100 - pos - neu)
  return (
    <div className={`sentbar ${small ? 'sm' : ''}`}>
      <i className="pos" style={{ width: `${pos}%` }} title={`${pos}% positive`} />
      <i className="neu" style={{ width: `${neu}%` }} title={`${neu}% neutral`} />
      <i className="neg" style={{ width: `${neg}%` }} title={`${neg}% negative`} />
    </div>
  )
}

// FR22 / the aspects list absa.py's docstring measures a ceiling for: what
// the evidence says about specific product aspects, not a per-feature score.
// `p.aspects` is only ever the aspects that cleared a real evidence
// threshold (src/trust/factors.py's aspect_overall_distribution /
// per_aspect_divergence) -- an aspect nobody said enough about is omitted,
// not shown at zero, because zero would read as a negative finding rather
// than an absence of evidence.
function FeatureSentiment({ aspects, caveat }) {
  if (!aspects || aspects.length === 0) return null
  return (
    <div className="card">
      <div className="rowbetween">
        <h3>Sentiment by feature</h3>
        <span className="muted">what the evidence says, not a quality score</span>
      </div>
      {aspects.map(a => (
        <div className="aspectrow" key={a.aspect}>
          <div className="aspectname">{a.label}</div>
          {a.mode === 'aggregate' ? (
            <>
              <SentimentBar dist={a.distribution} />
              <div className="num" style={{ textAlign: 'right' }}>{a.n_units} mentions</div>
            </>
          ) : (
            <>
              <div className="aspectsources">
                {Object.entries(a.distributions).map(([src, dist]) => (
                  <div className="aspectsourcerow" key={src}>
                    <span className="tag off">{src}</span>
                    <SentimentBar dist={dist} small />
                  </div>
                ))}
              </div>
              <div className="num" style={{ textAlign: 'right' }}>
                {(a.agreement * 100).toFixed(0)}% agreement
              </div>
            </>
          )}
        </div>
      ))}
      <p className="muted" style={{ marginTop: 14, fontSize: 12.5 }}>{caveat}</p>
    </div>
  )
}

function ScoreRing({ value, band, size = 176 }) {
  const tone = RING[BANDS[band]] || '#9CA3AF'
  const r = size / 2 - 12
  const c = 2 * Math.PI * r
  const pct = Math.max(0, Math.min(100, value ?? 0)) / 100
  return (
    <div className="ring" style={{ width: size, height: size }}>
      <svg width={size} height={size}>
        <circle cx={size / 2} cy={size / 2} r={r} fill="none"
                stroke="rgba(255,255,255,.07)" strokeWidth="10" />
        <circle cx={size / 2} cy={size / 2} r={r} fill="none"
                stroke={tone} strokeWidth="10" strokeLinecap="round"
                strokeDasharray={`${c * pct} ${c}`}
                transform={`rotate(-90 ${size / 2} ${size / 2})`}
                style={{ transition: 'stroke-dasharray .9s cubic-bezier(.2,.7,.3,1)',
                         filter: `drop-shadow(0 0 12px ${tone}55)` }} />
      </svg>
      <div className="ringtext">
        <div className="score" style={{ color: tone, fontSize: 44 }}>
          {value == null ? '—' : value.toFixed(0)}
        </div>
        <div className="muted" style={{ fontSize: 12 }}>/ 100</div>
      </div>
    </div>
  )
}

const SUGGESTIONS = ['How is the battery life?', 'Were the reviews sudden or bursty?',
                     'Is any of this sponsored?', 'What do people complain about?']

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
      const r = await fetch(`/api/product/${productId}/ask?q=${encodeURIComponent(question)}`)
      const reply = await r.json()
      setMsgs(m => [...m, { me: false, ...reply }])
    } catch (err) {
      setMsgs(m => [...m, { me: false, summary: String(err), passages: [] }])
    }
    setBusy(false)
  }

  return (
    <>
      <p className="muted">
        Answers are assembled from cited reviews that passed the authenticity
        filter. Nothing is generated — every sentence is a number from the scorer
        or a direct quotation.
      </p>
      {msgs.length === 0 && (
        <div className="chips">
          {SUGGESTIONS.map(s => <button className="chip" key={s} onClick={() => send(s)}>{s}</button>)}
        </div>
      )}
      {msgs.length > 0 && (
        <div className="chat">
          {msgs.map((m, i) => (
            <div className={`msg ${m.me ? 'me' : 'ai'} fade`} key={i}>
              {m.me ? m.text : (
                <>
                  <div>{m.summary}</div>
                  {m.abstained && <div className="muted" style={{ marginTop: 8 }}>
                    No answer is assembled from units that do not address the question.
                  </div>}
                  {m.passages?.length > 0 && (
                    <div className="cite">
                      {m.passages.map((p, j) => (
                        <div className="quote" key={j}>
                          <span className="m">
                            {p.timestamp ? p.timestamp.slice(0, 10) : 'no date'} · {p.source}
                            {' · similarity '}{p.similarity}
                            {p.unit_id?.startsWith('http') && <> · <a className="linky"
                              href={p.unit_id} target="_blank" rel="noreferrer">source</a></>}
                          </span>{p.text}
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
               placeholder="Ask about these reviews…" aria-label="Question" />
        <button className="primary" type="submit" disabled={busy}>Ask</button>
      </form>
    </>
  )
}

function Units({ productId, factor }) {
  const [d, setD] = useState(null)
  useEffect(() => {
    let ok = true; setD(null)
    fetch(`/api/product/${productId}/units?factor=${factor || ''}&limit=40`)
      .then(r => r.json()).then(x => ok && setD(x))
    return () => { ok = false }
  }, [productId, factor])
  if (!d) return <p className="muted">Loading…</p>
  return (
    <>
      <p className="muted">
        {d.n_returned} of {d.n_matching} units
        {factor && <> that <span className="fkey">{factor}</span> reads</>}.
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
  )
}

const TABS = ['Overview', 'Evidence', 'Chat', 'Sources']

// Real per-stage progress from GET /api/product/{id}/assess-stream (Server-
// Sent Events) -- src/api/main.py's _assess_events docstring is the honesty
// argument for why this exists now where an earlier pass rejected the
// mockup's version of it. Every label/status pair below corresponds to an
// event the backend only sends when that state is actually true.
const STAGE_LIST = [
  { key: 'evidence', label: 'Existing evidence (Amazon · Flipkart · YouTube)' },
  { key: 'reddit', label: 'Reddit, live via Agent Reach' },
  { key: 'sentiment', label: 'Sentiment analysis' },
  { key: 'analysis', label: 'Credibility, fabrication & sponsorship checks' },
  { key: 'scoring', label: 'Computing Trust Score' },
]

function stageStatusText(key, s) {
  if (!s) return 'Queued'
  if (key === 'evidence' && s.status === 'done') {
    const parts = Object.entries(s.counts || {}).map(([src, n]) => `${src} ${n}`)
    return parts.length ? parts.join(' · ') : 'none yet'
  }
  if (key === 'reddit') {
    if (s.status === 'collecting') return 'Searching live — up to 90s on a first view…'
    if (s.status === 'cached') return 'Already cached from an earlier view'
    if (s.status === 'done') return `${s.n} new unit${s.n === 1 ? '' : 's'} found`
    if (s.status === 'unavailable') return 'Not reachable this time'
  }
  if (s.status === 'running') return 'Running…'
  if (s.status === 'done') return 'Complete'
  return 'Queued'
}

function AnalysisProgress({ stages }) {
  return (
    <div className="card fade">
      <h3>Assessing the evidence</h3>
      <p className="muted" style={{ marginBottom: 4 }}>
        Real progress, not a fixed wait. Most of this is near-instant; the
        exception is a first-time Reddit search, which is a throttled live
        browser session (Agent Reach/OpenCLI), not an API call.
      </p>
      {STAGE_LIST.map(({ key, label }) => {
        const s = stages[key]
        const status = s?.status || 'queued'
        const running = status === 'running' || status === 'collecting'
        const done = ['done', 'cached', 'unavailable'].includes(status)
        return (
          <div className="progressrow" key={key}>
            <div className="rowbetween">
              <span className="fname">{label}</span>
              <span className="muted">{stageStatusText(key, s)}</span>
            </div>
            <div className={`progbar ${running ? 'running' : ''} ${done ? 'done' : ''}`}>
              <i />
            </div>
          </div>
        )
      })}
    </div>
  )
}

function Assessment({ productId, onBack }) {
  const [p, setP] = useState(null)
  const [err, setErr] = useState(null)
  const [stages, setStages] = useState({})
  const [tab, setTab] = useState('Overview')
  const [factor, setFactor] = useState(null)
  const reducedMotion = useReducedMotion()

  useEffect(() => {
    setP(null); setErr(null); setStages({}); setTab('Overview')
    let done = false
    const es = new EventSource(`/api/product/${productId}/assess-stream`)
    es.onmessage = (e) => {
      let msg
      try { msg = JSON.parse(e.data) } catch { return }
      if (msg.stage === 'error') { done = true; setErr(msg.detail); es.close(); return }
      if (msg.stage === 'complete') { done = true; setP(msg.result); es.close(); return }
      setStages(s => ({ ...s, [msg.stage]: msg }))
    }
    es.onerror = () => {
      es.close()
      if (!done) setErr('Lost connection to the analysis stream.')
    }
    return () => { done = true; es.close() }
  }, [productId])

  if (err) return <div className="card fade"><p className="bad">{err}</p>
    <button className="ghost" onClick={onBack}>← back</button></div>
  if (!p) return <AnalysisProgress stages={stages} />

  const shown = p.factors.filter(f => f.available)
    .sort((a, b) => b.contribution - a.contribution)
  const gone = p.factors.filter(f => !f.available)
  const maxc = Math.max(...shown.map(f => f.contribution), 1)
  const ciw = p.confidence_interval
    ? p.confidence_interval[1] - p.confidence_interval[0] : null

  // Strengths and concerns are derived from THE FACTORS, not from product
  // aspects. The mockup's "Camera struggles in low light" is a claim about the
  // product; NFR11 forbids that, and per-aspect sentiment is only available for
  // 33 of 330 products at an accuracy of 0.506 on mixed sentences.
  const strengths = shown.filter(f => f.value >= 0.65)
  const concerns = shown.filter(f => f.value < 0.45)

  return (
    <div className="fade">
      <div className="prodhead">
        <button className="ghost" onClick={onBack}>←</button>
        <div>
          <div className="stack" style={{ marginBottom: 8 }}>
            {p.category && <span className="tag">{p.category}</span>}
            {p.brand && <span className="tag off">{p.brand}</span>}
          </div>
          <h1 style={{ fontSize: 30 }}>{p.title || p.product_id}</h1>
          <div className="stack" style={{ marginTop: 12, alignItems: 'center' }}>
            <span className="muted">Analysed across:</span>
            {Object.entries(p.per_source).map(([s, n]) => (
              <span className="tag" key={s}>{s} · {n}</span>
            ))}
            {p.single_source && <span className="tag warn">single source</span>}
          </div>
        </div>
      </div>

      <div className="tabs">
        {TABS.map(t => (
          <button key={t} className={`tab ${tab === t ? 'on' : ''}`}
                  onClick={() => { setTab(t); setFactor(null) }}>
            {t}
            {tab === t && (
              <motion.div className="tabline" layoutId="tabline"
                          transition={reducedMotion ? { duration: 0 }
                            : { type: 'spring', damping: 1, stiffness: 220, mass: 0.7 }} />
            )}
          </button>
        ))}
      </div>

      {tab === 'Overview' && (p.refused ? (
        <div className="card">
          <h2 style={{ color: 'var(--text-secondary)' }}>Insufficient evidence</h2>
          <p>{p.refusal_reason}</p>
          <p className="muted">
            The system declines to score rather than guessing. Three independent
            annotators rated refused products 3.37 against 4.68 for scored ones
            (95% CI +0.57 to +2.09) — the gate agrees with human judgement, so
            this is a validated behaviour, not a fallback.
          </p>
        </div>
      ) : (
        <>
          <div className="cards3">
            <div className="card" style={{ margin: 0, textAlign: 'center' }}>
              <div className="label">TRUTHIFIED TRUST SCORE</div>
              <div style={{ display: 'flex', justifyContent: 'center', margin: '14px 0' }}>
                <ScoreRing value={p.display_number ? p.trust_score : null} band={p.band} />
              </div>
              <div className="muted">{p.band} · {p.n_credible}/{p.n_total} credible units</div>
            </div>

            <div className="card" style={{ margin: 0 }}>
              <div className="label">PLATFORM STAR RATING</div>
              {p.platform_rating != null ? (
                <>
                  <div className="score" style={{ fontSize: 40, marginTop: 10 }}>
                    {p.platform_rating.toFixed(1)}<span className="muted"
                      style={{ fontSize: 18 }}> / 5</span>
                  </div>
                  <div className="muted" style={{ marginTop: 6 }}>
                    {p.platform_rating_count?.toLocaleString()} ratings
                  </div>
                </>
              ) : (
                <div className="muted" style={{ marginTop: 14 }}>
                  Not published for this product.
                </div>
              )}
              {/* E6: the star rating scored -0.208 against human trust judgement. */}
              <p className="muted" style={{ marginTop: 14, fontSize: 12.5 }}>
                The retailer’s own rating, shown for comparison — <b>not ours</b>.
                We measured it at ρ = −0.21 against human trustworthiness
                judgement, so it does not track what this score measures.
              </p>
            </div>

            <div className="card" style={{ margin: 0 }}>
              <div className="label">HOW CERTAIN IS THIS?</div>
              {ciw != null ? (
                <>
                  <div className="score" style={{ fontSize: 34, marginTop: 10 }}>
                    ±{(ciw / 2).toFixed(1)}
                  </div>
                  <div className="muted" style={{ marginTop: 6 }}>
                    95% CI {p.confidence_interval[0].toFixed(1)}–{p.confidence_interval[1].toFixed(1)}
                  </div>
                </>
              ) : <div className="muted" style={{ marginTop: 14 }}>Not computed.</div>}
              <p className="muted" style={{ marginTop: 14, fontSize: 12.5 }}>
                A bootstrap interval, not a confidence percentage. Wider means
                less certain — and width mostly reflects whether a second source
                exists, not how well anything was measured.
              </p>
            </div>
          </div>

          <div className="split">
            <div className="card" style={{ margin: 0 }}>
              <h3 style={{ color: 'var(--tertiary)' }}>Strongest factors</h3>
              {strengths.length === 0 && <p className="muted">No factor scores above 0.65.</p>}
              {strengths.map(f => (
                <div className="line" key={f.key}>
                  <span className="ok">✓</span>
                  <span><b>{f.name}</b> — {f.value.toFixed(2)}</span>
                </div>
              ))}
              <h3 style={{ color: 'var(--danger)', marginTop: 20 }}>Areas of concern</h3>
              {concerns.length === 0 && <p className="muted">No factor scores below 0.45.</p>}
              {concerns.map(f => (
                <div className="line" key={f.key}>
                  <span className="no">✕</span>
                  <span><b>{f.name}</b> — {f.value.toFixed(2)}</span>
                </div>
              ))}
              <p className="muted" style={{ marginTop: 16, fontSize: 12.5 }}>
                These describe the <b>evidence</b>, not the product’s features.
              </p>
            </div>

            <div className="card" style={{ margin: 0 }}>
              <div className="rowbetween">
                <h3>Factor breakdown</h3>
                <span className="muted">sums to the score</span>
              </div>
              {shown.map(f => (
                <div className="frow" key={f.key}>
                  <div>
                    <div className="fname"><span className="fkey">{f.key}</span> {f.name}</div>
                    <div className="fbar" style={{ marginTop: 8 }}>
                      <i style={{ width: `${(f.contribution / maxc) * 100}%` }} />
                    </div>
                  </div>
                  <div className="num">{f.value.toFixed(3)} × {f.weight.toFixed(2)}</div>
                  <div style={{ textAlign: 'right' }}>
                    <div className="num" style={{ color: 'var(--text-primary)', fontWeight: 600 }}>
                      {f.contribution.toFixed(2)}
                    </div>
                    <button className="linky" style={{ fontSize: 12.5 }}
                            onClick={() => { setFactor(f.key); setTab('Evidence') }}>
                      evidence →
                    </button>
                  </div>
                </div>
              ))}
              {gone.length > 0 && (
                <p className="muted" style={{ marginTop: 12 }}>
                  Dropped here, weights renormalised:{' '}
                  {gone.map(f => <span className="tag off" key={f.key}
                    style={{ marginRight: 6 }}>{f.key}</span>)}
                </p>
              )}
            </div>
          </div>

          <FeatureSentiment aspects={p.aspects} caveat={p.aspects_caveat} />
        </>
      ))}

      {tab === 'Evidence' && (
        <div className="card">
          <div className="rowbetween">
            <h3>Evidence{factor && <> behind <span className="fkey">{factor}</span></>}</h3>
            {factor && <button className="ghost" onClick={() => setFactor(null)}>show all</button>}
          </div>
          <Units productId={productId} factor={factor} />
        </div>
      )}

      {tab === 'Chat' && (
        <div className="card">
          <h3>Ask about this evidence</h3>
          {p.refused
            ? <p className="muted">No credible evidence base to answer from.</p>
            : <Chat productId={productId} />}
        </div>
      )}

      {tab === 'Sources' && (
        <div className="card">
          <h3>Where the evidence came from</h3>
          {Object.entries(p.per_source).map(([s, n]) => (
            <div className="frow" key={s}>
              <div className="fname">{s}</div>
              <div className="num">{n} credible units</div>
              <div className="num" style={{ textAlign: 'right' }}>
                {((n / p.n_credible) * 100).toFixed(0)}%
              </div>
            </div>
          ))}
          <p className="muted" style={{ marginTop: 14 }}>
            Reddit is collected live, through Agent Reach/OpenCLI rather than the
            sanctioned Data API — that API returned HTTP 403 to our research
            user-agent, and we did not work around an access control the platform
            chose to apply. The first time any product is viewed, a live Reddit
            search runs for it (15-90s, throttled real browser session) and the
            results are cached here from then on — which is why some products
            don't list Reddit above yet: not blocked, just not yet viewed.
          </p>
          <h3 style={{ marginTop: 22 }}>What each factor means — and its limits</h3>
          {p.factors.map(f => (
            <p className="caveat" key={f.key}>
              <b>{f.key} {f.name}</b>
              {f.status === 'closed' && <span className="tag warn" style={{ marginLeft: 8 }}>closed</span>}
              {!f.available && f.status !== 'closed' &&
                <span className="tag off" style={{ marginLeft: 8 }}>not available here</span>}
              <br />{f.caveat}
            </p>
          ))}
        </div>
      )}
    </div>
  )
}

export default function App() {
  const [pid, setPid] = useState(null)
  return (
    <>
      {/* The violet/blue shader is the dashboard's identity, not the landing
          page's -- Landing carries its own near-black, non-violet background
          (see .story in index.css), so it stays off until a product is
          picked. */}
      {pid && <Shader />}
      {pid ? (
        <div className="wrap">
          <Nav onHome={() => setPid(null)} />
          <Assessment productId={pid} onBack={() => setPid(null)} />
        </div>
      ) : (
        <>
          <div className="wrap"><Nav onHome={() => setPid(null)} /></div>
          <Landing onPick={setPid} />
        </>
      )}
    </>
  )
}
