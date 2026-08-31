import { useState, useEffect, useRef } from 'react'
import { ShieldLogo } from './Shader.jsx'
import Landing from './Landing.jsx'
import { motion, useReducedMotion } from './motion-kit.jsx'

// THE FRONTEND HOLDS NO SCORING LOGIC. Every number is computed by src/trust
// and served by src/api/main.py.
//
// It also shows NOTHING THE SYSTEM CANNOT PRODUCE -- and, as of the 2026-08-30
// pass, nothing the system can no longer STAND BEHIND. The previous human
// annotation dataset (E5/E6/E15/E16/E17: 60 products, 3 annotators) was
// withdrawn because its human provenance could not be independently
// established, so every number derived from it (rho = -0.11 against human
// trust judgement, rho = -0.2014 for the platform-star baseline,
// Krippendorff's alpha = 0.648) is gone from this file -- not softened, not
// re-labelled "preliminary". `p.validation` now reports a plain PENDING
// status; see src/api/main.py's VALIDATION for the single source of that copy.
//
// This pass also draws a harder line between the DASHBOARD (Overview,
// Evidence, Chat, Recommendations, Sources -- built for someone deciding
// whether to trust the evidence in front of them) and the RESEARCH page
// (Model Validation -- built for someone checking how that assessment was
// computed). Raw factor codes, weight*value arithmetic, rho, confidence-
// interval formulas and Kish effective-sample-size never appear outside
// Evidence/Model Validation; Overview and Recommendations state findings in
// plain language instead (see FACTOR_WHY_PHRASE / buildWhyPoints below).

// Keys must match src/trust/constants.py's SCORE_BANDS labels exactly.
const BANDS = {
  Strong: 'good',
  'Reasonably trustworthy': 'good',
  Mixed: 'mid',
  'Low - treat with caution': 'bad',
}
const RING = { good: 'var(--tertiary)', mid: 'var(--warning)', bad: 'var(--danger)' }

// Plain-language reading of the band, for the Trust Score card -- "68 /
// Evidence Trust / Reasonably strong evidence", never "68 = trustworthy
// product". Keys again match SCORE_BANDS exactly.
const BAND_EVIDENCE_PHRASE = {
  Strong: 'Strong evidence',
  'Reasonably trustworthy': 'Reasonably strong evidence',
  Mixed: 'Mixed evidence',
  'Low - treat with caution': 'Weak evidence',
}

// Adjective form for the "The available review evidence is ___" sentence --
// kept separate from BAND_EVIDENCE_PHRASE (a noun phrase, used on the
// Evidence Trust card) so that sentence never reads "is mixed evidence".
const BAND_ADJECTIVE = {
  Strong: 'strong',
  'Reasonably trustworthy': 'reasonably strong',
  Mixed: 'mixed',
  'Low - treat with caution': 'weak',
}

// Icon + CSS tone for the Recommendation card's three-tier verdict. The
// LABEL itself comes from src/api/main.py's _verdict_for_band.
const VERDICT_STYLE = {
  'Recommended': { icon: '✓', tone: 'ok' },
  'Recommended with caution': { icon: '⚠', tone: 'warn' },
  'Not recommended': { icon: '✕', tone: 'no' },
}

// Labels for the chat's per-answer confidence badge. The LEVEL comes from
// src/rag/retrieve.py's _confidence -- a computed reading of how many
// credible units matched the question, never a model guess.
const CONFIDENCE_LABEL = {
  strong: 'Strong evidence coverage',
  moderate: 'Moderate evidence coverage',
  limited: 'Limited evidence coverage',
  insufficient: 'Insufficient evidence',
}

// Plain-language reading of each factor, in both directions -- what
// Overview's "Why?" list and the Recommendation card's reasons actually
// show, instead of "f4 -- 0.82". Every phrase maps to a real factor this
// system computes (src/trust/constants.py FACTOR_MEANING); nothing here is
// invented per-product copy.
const FACTOR_WHY_PHRASE = {
  f1: { strong: 'No signs of fabricated reviews', weak: 'Some reviews show signs of fabrication' },
  f2: { strong: 'Reviewers appear credible', weak: 'Reviewer credibility is mixed' },
  f3: { strong: 'No signs of undisclosed sponsorship', weak: 'Some evidence may involve undisclosed sponsorship' },
  f4: { strong: 'Strong cross-platform agreement', weak: 'Platforms disagree on sentiment' },
  f5: { strong: 'Natural, unclustered review timing', weak: 'Some temporal concerns' },
  f6: { strong: 'Good evidence coverage', weak: 'Limited evidence volume' },
}

// Up to four plain-language reasons, strongest-first then weakest-first,
// with a fifth possible slot for a low-information-evidence note derived
// from the Evidence Quality numbers rather than a formal factor. Shared by
// Overview's hero card and the Recommendations tab so neither can ever say
// something the other doesn't.
function buildWhyPoints(strengths, concerns, eq) {
  const pts = []
  strengths.slice(0, 2).forEach(f => pts.push({
    icon: '✓', tone: 'ok',
    text: FACTOR_WHY_PHRASE[f.key]?.strong || `${f.name} looks solid`,
  }))
  concerns.slice(0, 2).forEach(f => pts.push({
    icon: '⚠', tone: 'warn',
    text: FACTOR_WHY_PHRASE[f.key]?.weak || `${f.name} is a concern`,
  }))
  if (eq && eq.n_relevant > 0 && pts.length < 4 &&
      (eq.n_low_information / eq.n_relevant) > 0.25) {
    pts.push({ icon: '⚠', tone: 'warn', text: 'Some evidence is low-information' })
  }
  return pts.slice(0, 4)
}

function Nav({ onHome }) {
  return (
    <div className="nav">
      <button className="brand" onClick={onHome}>
        <ShieldLogo size={26} /><span>Truthified AI</span>
      </button>
    </div>
  )
}

// Three-segment bar (positive/neutral/negative), never a single number --
// collapsing to one figure is exactly what would turn "62% of mentions were
// positive" into something that reads as a 6.2/10 product score.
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

// Bucket a pos/neu/neg distribution into one word -- Positive / Mixed /
// Negative -- for Overview's simplified aspect chips. The Evidence tab
// still shows the real bars/percentages for anyone who wants them; this is
// the one-glance version. Thresholds are a plain-language reading, not a
// new measurement: nothing here changes what the evidence actually says.
function bucketSentiment(dist) {
  if (!dist) return null
  const pos = dist.positive ?? 0, neg = dist.negative ?? 0
  if (pos >= 0.55 && neg < 0.20) return { label: 'Positive', cls: 'pos' }
  if (neg >= 0.40 && neg > pos) return { label: 'Negative', cls: 'neg' }
  return { label: 'Mixed', cls: 'mixed' }
}

function poolDistributions(distributions) {
  const vals = Object.values(distributions || {})
  if (!vals.length) return null
  const sum = vals.reduce((a, d) => ({
    positive: a.positive + (d.positive ?? 0),
    neutral: a.neutral + (d.neutral ?? 0),
    negative: a.negative + (d.negative ?? 0),
  }), { positive: 0, neutral: 0, negative: 0 })
  return { positive: sum.positive / vals.length, neutral: sum.neutral / vals.length,
           negative: sum.negative / vals.length }
}

// Overview's simplified per-aspect read: "Battery -- Mixed", "Performance --
// Positive". No bars, no per-source breakdown, no agreement percentage --
// those live on the Evidence tab's FeatureSentiment. An aspect the backend
// didn't send is simply absent here too (never zero-filled).
function AspectChips({ aspects }) {
  if (!aspects || aspects.length === 0) return null
  return (
    <div className="aspectchipgrid">
      {aspects.map(a => {
        const dist = a.mode === 'aggregate' ? a.distribution : poolDistributions(a.distributions)
        const bucket = bucketSentiment(dist)
        if (!bucket) return null
        return (
          <div className="aspectchip" key={a.aspect}>
            <span>{a.label}</span>
            <span className={`v ${bucket.cls}`}>{bucket.label}</span>
          </div>
        )
      })}
    </div>
  )
}

// The detailed, per-source version -- moved here from Overview so the
// consumer-facing tab stays a one-glance read. `p.aspects` is only ever
// aspects that cleared a real evidence threshold (src/trust/factors.py) --
// an aspect nobody said enough about is omitted, not shown at zero.
function FeatureSentiment({ aspects, caveat }) {
  if (!aspects || aspects.length === 0) return null
  const crossPlatform = aspects.filter(a => a.mode === 'cross_platform')
  const mostDisagreement = crossPlatform.length
    ? crossPlatform.reduce((a, b) => (a.agreement <= b.agreement ? a : b))
    : null
  return (
    <div className="card">
      <div className="rowbetween">
        <h3>Sentiment by feature</h3>
        <span className="muted">what the evidence says, not a quality score</span>
      </div>
      {mostDisagreement && (
        <p className="muted" style={{ fontSize: 12.5, marginBottom: 10 }}>
          Biggest cross-platform disagreement: <b>{mostDisagreement.label}</b> —
          sources agree only {(mostDisagreement.agreement * 100).toFixed(0)}% of the time.
        </p>
      )}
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

// GET /api/product/{id}/summary -- restructured into "what people like /
// what people dislike / common themes", grounded in the same pros/cons/
// summary fields the API already returns (llm_summary.py's NFR11 boundary
// still applies: what reviewers said, never whether the product is good).
// Renders nothing for a refused product, and an honest "not available" note
// when no API key is configured or the model call failed.
function AiSummary({ productId, title, refused }) {
  const [d, setD] = useState(null)
  useEffect(() => {
    if (refused) { setD(null); return }
    let ok = true; setD(null)
    fetch(`/api/product/${productId}/summary?title=${encodeURIComponent(title)}`)
      .then(r => r.json()).then(x => ok && setD(x))
    return () => { ok = false }
  }, [productId, title, refused])
  if (refused || !d) return null
  return (
    <div className="card">
      <div className="rowbetween">
        <h3>AI review summary</h3>
        <span className="muted">generated from the evidence on this page</span>
      </div>
      {!d.available ? (
        <p className="muted" style={{ marginTop: 8 }}>Not available: {d.reason}</p>
      ) : (
        <>
          <div className="split2" style={{ marginTop: 10 }}>
            <div>
              <div className="label" style={{ marginBottom: 6 }}>What people like</div>
              {d.pros.length === 0 && <p className="muted" style={{ fontSize: 12.5 }}>None stood out.</p>}
              {d.pros.map((p, i) => (
                <div className="line" key={i}><span className="ok">✓</span><span>{p}</span></div>
              ))}
            </div>
            <div>
              <div className="label" style={{ marginBottom: 6 }}>What people dislike</div>
              {d.cons.length === 0 && <p className="muted" style={{ fontSize: 12.5 }}>None stood out.</p>}
              {d.cons.map((c, i) => (
                <div className="line" key={i}><span className="warn">⚠</span><span>{c}</span></div>
              ))}
            </div>
          </div>
          <div style={{ marginTop: 16 }}>
            <div className="label" style={{ marginBottom: 6 }}>Common themes</div>
            <p>{d.summary}</p>
          </div>
          <p className="caveat" style={{ marginTop: 14 }}>
            Generated only from retained product-related evidence — see the
            Evidence tab for the underlying reviews this was built from.
          </p>
        </>
      )}
    </div>
  )
}

function ScoreRing({ value, band, size = 176 }) {
  const tone = RING[BANDS[band]] || 'var(--text-secondary)'
  const r = size / 2 - 12
  const c = 2 * Math.PI * r
  const pct = Math.max(0, Math.min(100, value ?? 0)) / 100
  return (
    <div className="ring" style={{ width: size, height: size }}>
      <svg width={size} height={size}>
        <circle cx={size / 2} cy={size / 2} r={r} fill="none"
                stroke="var(--surface-high)" strokeWidth="10" />
        <circle cx={size / 2} cy={size / 2} r={r} fill="none"
                stroke={tone} strokeWidth="10" strokeLinecap="butt"
                strokeDasharray={`${c * pct} ${c}`}
                transform={`rotate(-90 ${size / 2} ${size / 2})`}
                style={{ transition: 'stroke-dasharray .9s cubic-bezier(.2,.7,.3,1)' }} />
      </svg>
      <div className="ringtext">
        <div className="score" style={{ color: tone, fontSize: 48 }}>
          {value == null ? '—' : value.toFixed(0)}
        </div>
        <div className="muted" style={{ fontSize: 12 }}>/ 100</div>
      </div>
    </div>
  )
}

const SUGGESTIONS = ['How is the battery life?', 'Were the reviews sudden or bursty?',
                     'Is any of this sponsored?', 'What do people complain about?']

const BUBBLE_SPRING = { type: 'spring', damping: 1, stiffness: 260, mass: 0.6 }

function SendIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path d="M3 11L21 3L13 21L11 13L3 11Z" stroke="currentColor" strokeWidth="3"
            strokeLinejoin="miter" strokeLinecap="square" />
    </svg>
  )
}

// evidence_kind / source -> a plain platform name for the Chat's "Sources:"
// line -- distinct kinds (Amazon review, Flipkart review, Reddit
// discussion, viewer comment, creator review) collapse to their platform so
// "Reddit · Amazon · YouTube" reads as three sources, not five.
const SOURCE_DISPLAY = {
  amazon: 'Amazon', flipkart: 'Flipkart', reddit: 'Reddit',
  youtube: 'YouTube', youtube_transcript: 'YouTube',
}

function passageSources(passages) {
  const seen = new Set()
  const out = []
  for (const p of passages || []) {
    const label = SOURCE_DISPLAY[p.source] || p.source
    if (!seen.has(label)) { seen.add(label); out.push(label) }
  }
  return out
}

function Chat({ productId, title, onFactor, initialQuestion, onConsumedInitial }) {
  const [msgs, setMsgs] = useState([])
  const [q, setQ] = useState('')
  const [busy, setBusy] = useState(false)
  const [openEvidence, setOpenEvidence] = useState({})
  const end = useRef(null)
  const sentInitial = useRef(false)
  const reducedMotion = useReducedMotion()
  useEffect(() => { end.current?.scrollIntoView({ behavior: 'smooth' }) }, [msgs, busy])

  useEffect(() => {
    if (initialQuestion && !sentInitial.current) {
      sentInitial.current = true
      send(initialQuestion)
      onConsumedInitial?.()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  async function send(text) {
    const question = (text ?? q).trim()
    if (!question || busy) return
    setMsgs(m => [...m, { me: true, text: question }])
    setQ(''); setBusy(true)
    try {
      const r = await fetch(`/api/product/${productId}/ask` +
        `?title=${encodeURIComponent(title)}&q=${encodeURIComponent(question)}`)
      const reply = await r.json()
      setMsgs(m => [...m, { me: false, ...reply }])
    } catch (err) {
      setMsgs(m => [...m, { me: false, direct_answer: 'Not enough product-specific evidence was found to answer this reliably.', passages: [] }])
    }
    setBusy(false)
  }

  const rowInitial = reducedMotion ? { opacity: 0 } : { opacity: 0, y: 10 }
  const rowShow = { opacity: 1, y: 0 }
  const rowTransition = reducedMotion ? { duration: 0.2 } : BUBBLE_SPRING

  return (
    <>
      <p className="muted">
        Answers are grounded only in cited evidence that passed the
        authenticity filter — nothing here can cite a unit the filter
        excluded. If there isn't enough evidence, the assistant says so
        instead of guessing.
      </p>
      {msgs.length === 0 && (
        <div className="chips">
          {SUGGESTIONS.map(s => <button className="chip" key={s} onClick={() => send(s)}>{s}</button>)}
        </div>
      )}
      {msgs.length > 0 && (
        <div className="chat">
          {msgs.map((m, i) => {
            const sources = passageSources(m.passages)
            return (
            <motion.div className={`msgrow ${m.me ? 'me' : 'ai'}`} key={i}
                        initial={rowInitial} animate={rowShow} transition={rowTransition}>
              {!m.me && <div className="avatar"><ShieldLogo size={16} /></div>}
              <div className={`msg ${m.me ? 'me' : 'ai'}`}>
                {m.me ? m.text : (
                  <>
                    <div>{m.direct_answer}</div>

                    {m.confidence && (
                      <div className={`confbadge ${m.confidence}`} style={{ marginTop: 9 }}>
                        <span className="dot" />
                        {CONFIDENCE_LABEL[m.confidence] || m.confidence}
                      </div>
                    )}
                    {m.confidence_reason && (
                      <p className="muted" style={{ marginTop: 4, fontSize: 12.5 }}>
                        {m.confidence_reason}
                      </p>
                    )}

                    {m.key_findings?.length > 0 && (
                      <ul className="findings">
                        {m.key_findings.slice(0, 4).map((f, j) => <li key={j}>{f}</li>)}
                      </ul>
                    )}

                    {m.factor && onFactor && (
                      <button className="linky" style={{ marginTop: 8, fontSize: 12.5 }}
                              onClick={() => onFactor(m.factor)}>
                        evidence behind this →
                      </button>
                    )}

                    {(m.limitation || m.evidence_caveat) && (
                      <p className="caveat" style={{ marginTop: 9, marginBottom: 0 }}>
                        {[m.limitation, m.evidence_caveat].filter(Boolean).join(' ')}
                      </p>
                    )}

                    {sources.length > 0 && (
                      <p className="muted" style={{ marginTop: 10, fontSize: 12.5,
                                                      textTransform: 'uppercase', letterSpacing: '0.03em' }}>
                        Sources: {sources.join(' · ')}
                      </p>
                    )}

                    {m.passages?.length > 0 && (
                      <>
                        <button className="linky" style={{ marginTop: 6, fontSize: 12.5 }}
                                onClick={() => setOpenEvidence(o => ({ ...o, [i]: !o[i] }))}>
                          {openEvidence[i] ? 'Hide' : 'View'} supporting evidence ({m.passages.length}) →
                        </button>
                        {openEvidence[i] && (
                          <div className="cite">
                            {m.passages.map((p, j) => (
                              <div className="quote" key={j}>
                                <span className="m">
                                  {p.timestamp ? p.timestamp.slice(0, 10) : 'no date'} · {SOURCE_DISPLAY[p.source] || p.source}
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
                  </>
                )}
              </div>
            </motion.div>
          )})}
          {busy && (
            <div className="msgrow ai">
              <div className="avatar"><ShieldLogo size={16} /></div>
              <div className="msg ai typing"><span /><span /><span /></div>
            </div>
          )}
          <div ref={end} />
        </div>
      )}
      <form className="searchbar" style={{ marginTop: 14 }}
            onSubmit={e => { e.preventDefault(); send() }}>
        <input value={q} onChange={e => setQ(e.target.value)}
               placeholder="Ask about these reviews…" aria-label="Question" />
        <button className="primary sendbtn" type="submit" disabled={busy} aria-label="Send">
          <SendIcon />
        </button>
      </form>
    </>
  )
}

// Seconds -> a YouTube deep link, so a spoken claim can be CHECKED rather than
// taken on trust.
function ytAt(url, seconds) {
  if (!url || seconds == null) return url
  const sep = url.includes('?') ? '&' : '?'
  return `${url}${sep}t=${Math.max(0, Math.floor(seconds))}s`
}

// One piece of evidence. A creator's spoken review and a viewer's comment
// both arrive from YouTube and would otherwise render identically, so the
// KIND is labelled, and a transcript additionally carries its own audit
// trail: which passages were used, which were dropped and why, and the
// creator's own sponsorship disclosure with a link to the moment they said it.
function EvidenceUnit({ u }) {
  const [openTrail, setOpenTrail] = useState(false)
  const disc = u.sponsorship_disclosure
  const kept = u.transcript_passages || []
  const dropped = u.transcript_dropped || []
  const isTranscript = kept.length > 0 || dropped.length > 0

  const dropCounts = dropped.reduce((acc, p) => {
    acc[p.reason] = (acc[p.reason] || 0) + 1
    return acc
  }, {})
  const DROP_LABEL = {
    channel_plug: 'channel plug',
    no_product_content: 'not about the product',
    sponsor_read: 'sponsor read',
  }

  return (
    <div className="unit">
      <div className="meta">
        <span>{u.timestamp ? u.timestamp.slice(0, 10) : 'no date'}</span>
        <span className="tag">{u.evidence_kind || u.source}</span>
        {u.is_primary === false && <span className="tag off">community</span>}
        {u.rating && <span>{'★'.repeat(Math.round(u.rating))}</span>}
        {u.verified_purchase === true && <span className="tag">verified</span>}
        {u.video_sponsored === true && <span className="tag warn">sponsored video</span>}
        {u.sentiment_label && <span className="tag off">{u.sentiment_label}</span>}
      </div>

      {disc && (
        <div className="caveat" style={{ marginBottom: 8 }}>
          <b>The creator disclosed a commercial relationship</b>
          {' '}({disc.kind}). This review still counts, at a reduced weight —
          disclosed is not the same as fake.
          <div style={{ marginTop: 4, fontStyle: 'italic' }}>"{disc.quote}"</div>
          {u.source_url && (
            <a className="linky" href={ytAt(u.source_url, disc.start)}
               target="_blank" rel="noreferrer">
              Hear them say it →
            </a>
          )}
        </div>
      )}

      {u.text}

      {isTranscript && (
        <div style={{ marginTop: 10 }}>
          <button className="linky" style={{ fontSize: 12.5 }}
                  onClick={() => setOpenTrail(v => !v)}>
            {openTrail ? 'Hide' : 'Show'} what was used from this video
            {' '}({kept.length} passage{kept.length === 1 ? '' : 's'} used
            {dropped.length ? `, ${dropped.length} skipped` : ''})
          </button>
          {openTrail && (
            <div style={{ marginTop: 8 }}>
              {Object.keys(dropCounts).length > 0 && (
                <p className="muted" style={{ fontSize: 12.5 }}>
                  Skipped: {Object.entries(dropCounts)
                    .map(([r, n]) => `${n} ${DROP_LABEL[r] || r}`).join(' · ')}
                </p>
              )}
              {kept.slice(0, 8).map((p, j) => (
                <div className="line" key={`k${j}`} style={{ paddingBottom: 4 }}>
                  <span className="ok">✓</span>
                  <span>
                    {u.source_url
                      ? <a className="linky" href={ytAt(u.source_url, p.start)}
                           target="_blank" rel="noreferrer">{fmtTime(p.start)}</a>
                      : <b>{fmtTime(p.start)}</b>} — {p.text.slice(0, 160)}…
                  </span>
                </div>
              ))}
              {dropped.slice(0, 5).map((p, j) => (
                <div className="line" key={`d${j}`} style={{ paddingBottom: 4 }}>
                  <span className="no">✕</span>
                  <span className="muted">
                    <b>{fmtTime(p.start)}</b> ({DROP_LABEL[p.reason] || p.reason})
                    {' '}— {p.text.slice(0, 120)}…
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

function fmtTime(s) {
  if (s == null) return '—'
  const m = Math.floor(s / 60), sec = Math.floor(s % 60)
  return `${m}:${String(sec).padStart(2, '0')}`
}

// Not every piece of evidence counts equally. Mirrors constants.LAMBDA's own
// rubric table -- including that these are argued judgements, not
// measurements. Status: Descriptive.
const SOURCE_WEIGHTS = [
  { src: 'Reddit discussion', w: 1.000,
    why: 'Pseudonymous but heavily traceable; least commercial incentive.' },
  { src: 'Creator review — no sponsorship', w: 0.906,
    why: 'On camera, under their own name, with a public history of past reviews.' },
  { src: 'Creator review — sponsorship disclosed', w: 0.719,
    why: 'Same visibility, but the review is commercially compensated.' },
  { src: 'Viewer comment (YouTube)', w: 0.563,
    why: 'Real experience, but anonymous and rarely verifiable.' },
  { src: 'Amazon / Flipkart review', w: 0.500,
    why: 'Purchase-linked, but the strongest incentive to inflate.' },
]

function SourceWeightTable() {
  const [open, setOpen] = useState(false)
  return (
    <div style={{ marginTop: 18 }}>
      <button className="linky" style={{ fontSize: 12.5 }}
              onClick={() => setOpen(v => !v)}>
        {open ? 'Hide' : 'Show'} how much each kind of evidence counts →
      </button>
      {open && (
        <div style={{ marginTop: 10 }}>
          <p className="muted" style={{ fontSize: 12.5 }}>
            Evidence is weighted by how hard it is to fake and how much
            incentive there is to fake it. A named creator reviewing on camera,
            with years of public history, is harder to fabricate than an
            anonymous marketplace account — but if that video is sponsored,
            the advantage drops.
          </p>
          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse',
                            fontSize: 13 }}>
              <thead>
                <tr>
                  <th style={{ textAlign: 'left', padding: '6px 8px' }}>Evidence</th>
                  <th style={{ textAlign: 'right', padding: '6px 8px' }}>Weight</th>
                  <th style={{ textAlign: 'left', padding: '6px 8px' }}>Why</th>
                </tr>
              </thead>
              <tbody>
                {SOURCE_WEIGHTS.map(r => (
                  <tr key={r.src}>
                    <td style={{ padding: '6px 8px' }}>{r.src}</td>
                    <td style={{ padding: '6px 8px', textAlign: 'right',
                                 fontVariantNumeric: 'tabular-nums' }}>
                      {r.w.toFixed(3)}
                    </td>
                    <td style={{ padding: '6px 8px' }} className="muted">{r.why}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="caveat" style={{ marginTop: 10 }}>
            These weights are <b>reasoned judgements, not measurements.</b> They
            follow a documented rubric (incentive to manipulate, verification
            available, author traceability) applied consistently across sources,
            but no experiment in this project has validated the specific numbers.
          </p>
        </div>
      )}
    </div>
  )
}

// The central idea made concrete: not "500 reviews collected" but "500 raw
// items -> 350 retained -> 210 actually useful -> 5 of 8 aspects covered ->
// 3 independent platforms". None of these numbers feed the Trust Score
// (evidence_quality is descriptive, computed alongside the score, not part
// of it).
function EvidenceQualityCard({ p, onSeeEvidence }) {
  const eq = p.evidence_quality
  if (!eq) return null

  return (
    <div className="card">
      <h3>Evidence quality</h3>
      <div className="line" style={{ paddingBottom: 4 }}>
        <span>Useful evidence: <b>{eq.n_useful_evidence} / {eq.n_relevant}</b></span>
      </div>
      <div className="line" style={{ paddingBottom: 4 }}>
        <span>Aspect coverage: <b>{eq.aspect_coverage} / {eq.aspect_coverage_total}</b></span>
      </div>
      <div className="line" style={{ paddingBottom: 4 }}>
        <span>Sources: <b>{eq.n_platforms ?? '—'}</b></span>
      </div>
      <div className="line" style={{ paddingBottom: 4 }}>
        <span>Low-information content: <b>{eq.n_low_information}</b> unit{eq.n_low_information === 1 ? '' : 's'}</span>
      </div>
      <div className="line" style={{ paddingBottom: 4 }}>
        <span>Cross-source agreement: <b>{eq.cross_source_agreement}</b></span>
      </div>
      <p className="caveat" style={{ marginTop: 10 }}>
        Evidence Quality describes the strength of the available evidence,
        not the quality of the product itself. "Useful" means the evidence
        says something checkable ("battery lasts about 8 hours"), not just a
        bare rating ("Five Stars, excellent") — both are genuine, but only
        one tells you anything.
      </p>
      <button className="linky" style={{ marginTop: 4, fontSize: 12.5 }}
              onClick={onSeeEvidence}>
        See the underlying evidence →
      </button>
    </div>
  )
}

function Units({ productId, title, factor }) {
  const [d, setD] = useState(null)
  useEffect(() => {
    let ok = true; setD(null)
    fetch(`/api/product/${productId}/units` +
      `?title=${encodeURIComponent(title)}&factor=${factor || ''}&limit=40`)
      .then(r => r.json()).then(x => ok && setD(x))
    return () => { ok = false }
  }, [productId, title, factor])
  if (!d) return <p className="muted">Loading…</p>
  return (
    <>
      <p className="muted">
        {d.n_returned} of {d.n_matching} units
        {factor && <> that <span className="fkey">{factor}</span> reads</>}.
      </p>
      {d.units.map((u, i) => <EvidenceUnit u={u} key={i} />)}
    </>
  )
}

const TABS = ['Overview', 'Evidence', 'Chat', 'Recommendations', 'Sources', 'Model Validation']

const LIVE_STAGE_KEYS = ['reddit', 'amazon_in', 'youtube']

const STAGE_LIST = [
  { key: 'reddit', label: 'Reddit, live via Agent Reach' },
  { key: 'amazon_in', label: 'Amazon.in, live via Agent Reach' },
  { key: 'youtube', label: 'YouTube, live' },
  { key: 'sentiment', label: 'Sentiment analysis' },
  { key: 'analysis', label: 'Credibility, fabrication & sponsorship checks' },
  { key: 'scoring', label: 'Computing Trust Score' },
]

function stageStatusText(key, s) {
  if (!s) return 'Queued'
  if (LIVE_STAGE_KEYS.includes(key)) {
    if (s.status === 'collecting') return 'Searching live — up to 90s…'
    if (s.status === 'done') return `${s.n} unit${s.n === 1 ? '' : 's'} found`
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
        Real progress, not a fixed wait. Every assessment searches Reddit,
        Amazon.in and YouTube live -- nothing is cached, so this typically
        takes 30-90 seconds even for a product you just looked at.
      </p>
      {STAGE_LIST.map(({ key, label }) => {
        const s = stages[key]
        const status = s?.status || 'queued'
        const running = status === 'running' || status === 'collecting'
        const done = ['done', 'unavailable'].includes(status)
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

// Reads the numbers already computed above back out as one sentence -- the
// technical version, for the Evidence tab. Overview uses buildWhyPoints
// instead so it never has to carry factor codes or raw values.
function scoreSummary(p, shown, strengths, concerns) {
  const top = shown[0]
  if (!top) return null
  const worst = concerns.length
    ? concerns.reduce((a, b) => (a.value <= b.value ? a : b))
    : null
  const clauses = [
    `Driven mainly by ${top.name.toLowerCase()} (${top.value.toFixed(2)})`,
    worst
      ? `the main concern is ${worst.name.toLowerCase()} (${worst.value.toFixed(2)})`
      : (strengths.length
          ? `nothing fell into concern range`
          : `no factor stood out as strong or weak`),
    p.single_source
      ? `confidence is wider than it could be since only one source has enough volume yet`
      : `multiple independent sources back this`,
  ]
  return clauses.join('; ') + '.'
}

// GET /api/session/recent -- explicitly NOT a recommendation engine: there
// is no product catalogue to search or rank against, so this only ever
// lists what THIS user already looked up THIS session.
function CompareSection({ productId, onPick }) {
  const [products, setProducts] = useState(null)
  useEffect(() => {
    let ok = true; setProducts(null)
    fetch(`/api/session/recent?exclude=${encodeURIComponent(productId)}`)
      .then(r => r.json()).then(d => ok && setProducts(d.products))
    return () => { ok = false }
  }, [productId])

  return (
    <div className="card" style={{ marginTop: 20 }}>
      <h3>Compare with products you checked</h3>
      <p className="muted" style={{ fontSize: 12.5 }}>
        Only products you looked up in this session — not a search across the market.
      </p>
      {products === null ? (
        <p className="muted" style={{ marginTop: 10 }}>Loading…</p>
      ) : products.length === 0 ? (
        <p className="muted" style={{ marginTop: 10 }}>Nothing else assessed yet this session.</p>
      ) : products.map(item => (
        <button key={item.product_id} className="ghost comparerow"
                onClick={() => onPick(item.product_id, item.title)}>
          <div className="rowbetween">
            <span>
              <span className={VERDICT_STYLE[item.verdict]?.tone || 'no'} style={{ marginRight: 8 }}>
                {VERDICT_STYLE[item.verdict]?.icon || '✕'}
              </span>
              {item.title}
            </span>
            <span className="num">{Math.round(item.trust_score)}/100</span>
          </div>
          {item.main_concern && (
            <div className="muted" style={{ fontSize: 12, marginTop: 4 }}>
              Main concern: {item.main_concern}
            </div>
          )}
        </button>
      ))}
    </div>
  )
}

// ---------------------------------------------------------------- research
// Model Validation content. Hardcoded here the same way SOURCE_WEIGHTS
// already was -- fixed, non-product-specific research copy that mirrors
// real measurements on disk (data/eval/*.json), not per-assessment data.
// Every number below is either an external-benchmark result or a weak-
// label / dev-set result computed independently of the withdrawn 60-
// product/3-annotator annotation set -- see each entry's own note.
const COMPONENT_VALIDATION = [
  {
    name: 'Sentiment classifier', status: 'Validated',
    body: 'A pre-trained transformer (cardiffnlp/twitter-roberta-base-sentiment-latest), evaluated against weak labels drawn from Amazon star ratings (3-star discarded as ambiguous) on 17,466 units: 94.0% accuracy, 94.0% macro F1. This is a weak-label check, not a human-annotated one — star ratings are a real but imperfect proxy for sentiment.',
  },
  {
    name: 'Aspect-based sentiment (ABSA)', status: 'Validated',
    body: 'Clause-level polarity, scored against SemEval-2014 (an external, independently published benchmark): 50.6% accuracy on sentences with mixed positive/negative aspects — barely above the 33% chance rate for three-way classification. A fine-tuned variant reached 60.3% vs. this 53.9%-on-the-same-split baseline, but the improvement did not clear a pre-registered significance test (p = 0.227) and was not adopted.',
  },
  {
    name: 'Relevance filter', status: 'Experimental',
    body: 'Distinguishes on-topic opinions from off-topic comments (video meta-commentary, bare questions, giveaway requests). Development-set evaluation, 96 units, single-labeler: precision 1.000, recall 0.559. A more sophisticated combiner (Dawid-Skene) was tried and measured worse (recall 0.017) and was not adopted. This is a development-set result, not an independently validated one.',
  },
  {
    name: 'Informativeness classifier', status: 'Experimental',
    body: 'See "Evidence Informativeness" below for the full tier definitions and dev-set numbers.',
  },
  {
    name: 'Fabrication / suspicion detector', status: 'Validated',
    body: 'A supervised classifier trained to detect machine-generated text scored well in-domain (96% accuracy) but failed a cross-domain transfer test against an independent, external deception-detection benchmark (Ott et al., n = 1,600 hotel reviews): 50.1% accuracy, ROC-AUC ≈ 0.52 — indistinguishable from chance. This is a validated finding of failure, and it is why the live system uses label-free, rule-based suspicion signals (duplicate clustering, rating/sentiment mismatches, arrival bursts) instead of this classifier.',
  },
]

const SYSTEM_DESIGN_CHECKS = [
  {
    name: 'Refusal gates', status: 'Descriptive',
    body: 'The system declines to score below 20 credible units, below 10 units from any single source, or when fewer than 3 of the 6 factors are computable. Motivated by a real case: a product with 402 single-platform reviews and no other qualifying factor scored a perfect 100 with a zero-width confidence interval — a number that meant "there are a lot of reviews," not "the evidence is trustworthy."',
  },
  {
    name: 'Product matching', status: 'Descriptive',
    body: 'Two product names are matched using brand, model-tier ("Pro"/"Max"/"Ultra") and model-number rules, deliberately capping the score low when a model number disagrees ("Rockerz 450" vs. "Rockerz 510") even when everything else about the names matches — the failure mode this guards against is silently merging evidence for two different products.',
  },
  {
    name: 'Cross-platform calibration', status: 'Descriptive',
    body: 'The threshold for "platforms agree / disagree" is calibrated against real, measured baseline disagreement between platform pairs in the corpus (e.g. Amazon–YouTube baseline distance 0.094 of 84 eligible products), not an arbitrary cutoff. This is a corpus-derived calibration, not a validation against independently verified ground truth.',
  },
  {
    name: 'RAG evidence filtering', status: 'Descriptive',
    body: 'Evidence used to answer a chat question is held to a stricter authenticity threshold than evidence used to compute the score, because a fabricated quote in a generated answer is worse than one excluded from a percentage. A video-relevance filter also removed the majority of off-topic YouTube comments (roughly two-thirds, measured across the corpus) before they could be counted as evidence at all.',
  },
]

const FUTURE_VALIDATION_PLAN = [
  '3 independent human annotators',
  'The same evidence packets shown for every product, not a summary of them',
  'Annotators blinded to the Trust Score while rating',
  'Inter-rater agreement measured and reported before any AI-vs-human comparison is drawn',
  'AI Trust Score vs. human judgment compared only once agreement is established',
  'Error analysis on any large disagreements, published alongside the result either way',
]

const STATUS_TONE = { Validated: 'ok', Experimental: 'warn', Descriptive: 'off', 'Pending validation': 'pending' }

function StatusTag({ status }) {
  return <span className={`tag ${STATUS_TONE[status] || 'off'}`}>{status}</span>
}

// The new informativeness tiers, shown with their real dev-set numbers,
// explicitly labelled as a development-set evaluation -- not claimed as
// production-validated, because it hasn't been.
function InformativenessExplainer() {
  return (
    <div>
      <div className="tierdef">
        <div>
          <div className="k" style={{ color: 'var(--tertiary)' }}>High</div>
          <div className="muted" style={{ fontSize: 13.5 }}>Detailed, checkable product evidence.</div>
        </div>
        <div>
          <div className="k" style={{ color: 'var(--warning)' }}>Moderate</div>
          <div className="muted" style={{ fontSize: 13.5 }}>Useful but less specific evidence.</div>
        </div>
        <div>
          <div className="k" style={{ color: 'var(--danger)' }}>Low</div>
          <div className="muted" style={{ fontSize: 13.5 }}>Very short, generic, or low-information content.</div>
        </div>
      </div>
      <p className="muted" style={{ fontSize: 13.5 }}>
        Development-set evaluation (100 hand-labeled units, single labeler):
        precision 0.917, recall 0.600, F1 0.725 for the low-information tier.
      </p>
    </div>
  )
}

function Assessment({ productId, title, onBack, onPick }) {
  const [p, setP] = useState(null)
  const [err, setErr] = useState(null)
  const [stages, setStages] = useState({})
  const [tab, setTab] = useState('Overview')
  const [factor, setFactor] = useState(null)
  const [pendingQuestion, setPendingQuestion] = useState(null)
  const reducedMotion = useReducedMotion()

  useEffect(() => {
    setP(null); setErr(null); setStages({}); setTab('Overview')
    let done = false
    const es = new EventSource(
      `/api/product/${productId}/assess-stream?title=${encodeURIComponent(title)}`)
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
  }, [productId, title])

  if (err) return <div className="card fade"><p className="bad">{err}</p>
    <button className="ghost" onClick={onBack}>← back</button></div>
  if (!p) return <AnalysisProgress stages={stages} />

  const shown = p.factors.filter(f => f.available)
    .sort((a, b) => b.contribution - a.contribution)
  const gone = p.factors.filter(f => !f.available)
  const maxc = Math.max(...shown.map(f => f.contribution), 1)
  const ciw = p.confidence_interval
    ? p.confidence_interval[1] - p.confidence_interval[0] : null

  const strengths = shown.filter(f => f.value >= 0.65)
  const concerns = shown.filter(f => f.value < 0.45)
  const whyPoints = buildWhyPoints(strengths, concerns, p.evidence_quality)
  const nSources = p.evidence_quality?.n_platforms ?? Object.keys(p.per_source || {}).length

  return (
    <div className="fade">
      <div className="prodhead">
        <button className="ghost" onClick={onBack}>←</button>
        <div>
          <div className="stack" style={{ marginBottom: 8 }}>
            {p.category && <span className="tag">{p.category}</span>}
            {p.brand && <span className="tag off">{p.brand}</span>}
            {p.price != null && (
              <span className="tag">
                {p.price_currency === 'USD' ? '$' : ''}{p.price.toFixed(2)}
              </span>
            )}
          </div>
          <h1 style={{ fontSize: 30 }}>{p.title || p.product_id}</h1>
          <div className="stack" style={{ marginTop: 12, alignItems: 'center' }}>
            <span className="muted">Evidence collected:</span>
            <span className="tag">{p.n_total} raw units</span>
            <span className="tag">{p.n_credible} relevant units</span>
            <span className="tag">{nSources} sources</span>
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
            The system declines to score rather than guess when there is too
            little credible evidence to trust a number — a deliberate design
            choice, not a fallback for a broken pipeline.
          </p>
        </div>
      ) : (
        <>
          {/* EVIDENCE ASSESSMENT -- the plain-language read: a score, a
              band, ONE sentence about the evidence (never the product),
              then up to four reasons in plain English. No factor codes, no
              raw values, no rho. */}
          <div className="card">
            <div className="label">Evidence assessment</div>
            <div className="scorerow" style={{ marginTop: 10 }}>
              <span className={`score ${BANDS[p.band] || ''}`}>
                {p.display_number ? Math.round(p.trust_score) : '—'}
              </span>
              <span className="muted">/ 100</span>
            </div>
            <div className="bandtag" style={{ marginTop: 10, display: 'inline-block' }}>{p.band}</div>
            <p style={{ marginTop: 16 }}>
              The available review evidence is {BAND_ADJECTIVE[p.band] || 'of uncertain strength'}.
            </p>

            {whyPoints.length > 0 && (
              <>
                <h3 style={{ marginTop: 18 }}>Why?</h3>
                {whyPoints.map((w, i) => (
                  <div className="line" key={i} style={{ paddingBottom: 4 }}>
                    <span className={w.tone}>{w.icon}</span>
                    <span>{w.text}</span>
                  </div>
                ))}
                <button className="linky" style={{ marginTop: 8, fontSize: 12.5 }}
                        onClick={() => setTab('Evidence')}>
                  See the full evidence breakdown →
                </button>
              </>
            )}
          </div>

          <EvidenceQualityCard p={p} onSeeEvidence={() => setTab('Evidence')} />

          {/* TRUST SCORE / EVIDENCE TRUST -- kept as its own card (ring +
              certainty) since a reader comparing it to the star rating
              they already saw is legitimate; the jargon (rho, bootstrap)
              stays on Model Validation. */}
          <div className="cards3">
            <div className="card" style={{ margin: 0, textAlign: 'center' }}>
              <div className="label">Evidence trust</div>
              <div style={{ display: 'flex', justifyContent: 'center', margin: '14px 0' }}>
                <ScoreRing value={p.display_number ? p.trust_score : null} band={p.band} />
              </div>
              <div style={{ fontWeight: 700, textTransform: 'uppercase', fontSize: 15 }}>
                {BAND_EVIDENCE_PHRASE[p.band] || p.band}
              </div>
              <p className="caveat" style={{ marginTop: 12, textAlign: 'left' }}>
                This score summarizes the credibility, consistency and
                sufficiency of the available evidence. It does not predict
                product quality.
              </p>
              <div className="muted" style={{ marginTop: 4, fontSize: 12.5 }}>
                {p.n_credible}/{p.n_total} credible units
                {(p.n_excluded_fabrication || p.n_excluded_promotion || p.n_excluded_irrelevant) ? (
                  <> · {p.n_total - p.n_credible} excluded ({[
                      p.n_excluded_fabrication ? `${p.n_excluded_fabrication} likely fabricated` : null,
                      p.n_excluded_promotion ? `${p.n_excluded_promotion} likely promotional` : null,
                      p.n_excluded_irrelevant ? `${p.n_excluded_irrelevant} not about the product` : null,
                    ].filter(Boolean).join(', ')})</>
                ) : null}
              </div>
            </div>

            <div className="card" style={{ margin: 0 }}>
              <div className="label">Platform star rating</div>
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
              <button className="linky" style={{ marginTop: 14, fontSize: 12.5 }}
                      onClick={() => setTab('Model Validation')}>
                how this compares to our score →
              </button>
            </div>

            <div className="card" style={{ margin: 0 }}>
              <div className="label">How certain is this?</div>
              {ciw != null ? (
                <>
                  <div className="score" style={{ fontSize: 34, marginTop: 10 }}>
                    ±{(ciw / 2).toFixed(1)}
                  </div>
                  <div className="muted" style={{ marginTop: 6 }}>
                    Range: {p.confidence_interval[0].toFixed(1)}–{p.confidence_interval[1].toFixed(1)}
                  </div>
                </>
              ) : <div className="muted" style={{ marginTop: 14 }}>Not computed.</div>}
              <button className="linky" style={{ marginTop: 14, fontSize: 12.5 }}
                      onClick={() => setTab('Model Validation')}>
                what this range means →
              </button>
            </div>
          </div>

          <AiSummary productId={productId} title={title} refused={p.refused} />

          {/* SENTIMENT -- overall percentages, then a one-word-per-aspect
              read. Full bars and per-source breakdowns moved to Evidence. */}
          {(p.sentiment.positive + p.sentiment.neutral + p.sentiment.negative) > 0 && (
            <div className="card">
              <div className="rowbetween">
                <h3>Overall sentiment</h3>
                <span className="muted">not a quality score — see Evidence Trust for that</span>
              </div>
              <SentimentBar dist={p.sentiment} />
              <div className="muted" style={{ marginTop: 8, fontSize: 12.5 }}>
                {Math.round(p.sentiment.positive * 100)}% Positive ·{' '}
                {Math.round(p.sentiment.neutral * 100)}% Neutral ·{' '}
                {Math.round(p.sentiment.negative * 100)}% Negative
              </div>
              {p.aspects?.length > 0 && (
                <div style={{ marginTop: 18 }}>
                  <div className="label" style={{ marginBottom: 6 }}>By feature</div>
                  <AspectChips aspects={p.aspects} />
                </div>
              )}
            </div>
          )}

          <div className="card">
            <h3>Ask Truthified AI</h3>
            <p className="muted">
              Answers are grounded only in cited reviews that passed the authenticity filter.
            </p>
            <div className="chips" style={{ marginTop: 10 }}>
              {SUGGESTIONS.map(s => (
                <button className="chip" key={s}
                        onClick={() => { setPendingQuestion(s); setTab('Chat') }}>{s}</button>
              ))}
            </div>
            <form className="searchbar" style={{ marginTop: 14 }}
                  onSubmit={e => {
                    e.preventDefault()
                    const val = e.target.elements.q.value.trim()
                    if (!val) return
                    setPendingQuestion(val); setTab('Chat')
                  }}>
              <input name="q" placeholder="Ask about these reviews…" aria-label="Question" />
              <button className="primary sendbtn" type="submit" aria-label="Send"><SendIcon /></button>
            </form>
          </div>
        </>
      ))}

      {tab === 'Evidence' && (
        <>
          {shown.length > 0 && (
            <div className="card">
              <div className="label">Why this score</div>
              <p style={{ marginTop: 8 }}>{scoreSummary(p, shown, strengths, concerns)}</p>
            </div>
          )}

          <div className="split">
            <div className="card" style={{ margin: 0 }}>
              <h3 style={{ color: 'var(--tertiary)' }}>Strongest factors</h3>
              {strengths.length === 0 && <p className="muted">No factor scores above 0.65.</p>}
              {strengths.map(f => (
                <div key={f.key} style={{ marginBottom: 6 }}>
                  <div className="line" style={{ paddingBottom: 0 }}>
                    <span className="ok">✓</span>
                    <span><b>{f.name}</b> — {f.value.toFixed(2)}</span>
                  </div>
                  {f.meaning && <div className="muted" style={{ fontSize: 12.5, marginLeft: 24 }}>{f.meaning}</div>}
                </div>
              ))}
              <h3 style={{ color: 'var(--danger)', marginTop: 20 }}>Areas of concern</h3>
              {concerns.length === 0 && <p className="muted">No factor scores below 0.45.</p>}
              {concerns.map(f => (
                <div key={f.key} style={{ marginBottom: 6 }}>
                  <div className="line" style={{ paddingBottom: 0 }}>
                    <span className="no">✕</span>
                    <span><b>{f.name}</b> — {f.value.toFixed(2)}</span>
                  </div>
                  {f.meaning && <div className="muted" style={{ fontSize: 12.5, marginLeft: 24 }}>{f.meaning}</div>}
                </div>
              ))}
              <p className="muted" style={{ marginTop: 16, fontSize: 12.5 }}>
                These describe the <b>evidence</b>, not the product's features.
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
                    {f.meaning && <div className="muted" style={{ fontSize: 12, marginTop: 2 }}>{f.meaning}</div>}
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
                            onClick={() => setFactor(f.key)}>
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

          <FeatureSentiment aspects={p.aspects} caveat={p.aspects_caveat_short} />

          <div className="card">
            <div className="rowbetween">
              <h3>Evidence{factor && <> behind <span className="fkey">{factor}</span></>}</h3>
              {factor && <button className="ghost" onClick={() => setFactor(null)}>show all</button>}
            </div>
            <Units productId={productId} title={title} factor={factor} />
          </div>
        </>
      )}

      {tab === 'Chat' && (
        <div className="card">
          <h3>Ask about this evidence</h3>
          {p.refused
            ? <p className="muted">No credible evidence base to answer from.</p>
            : <Chat productId={productId} title={title}
                     onFactor={k => { setFactor(k); setTab('Evidence') }}
                     initialQuestion={pendingQuestion}
                     onConsumedInitial={() => setPendingQuestion(null)} />}
        </div>
      )}

      {tab === 'Recommendations' && (
        <div className="card">
          <h3>Recommendation</h3>
          <p className="muted" style={{ marginTop: -8, marginBottom: 14 }}>Based on the available evidence</p>
          {p.refused ? (
            <p className="muted">No verdict without enough credible evidence to score in the first place.</p>
          ) : (
            <>
              <div className="line">
                <span className={VERDICT_STYLE[p.verdict]?.tone || 'no'}>
                  {VERDICT_STYLE[p.verdict]?.icon || '✕'}
                </span>
                <span><b>{p.verdict}</b></span>
              </div>
              <p className="muted" style={{ marginTop: 10, fontSize: 12.5 }}>{p.verdict_note}</p>

              {whyPoints.length > 0 && (
                <>
                  <h3 style={{ marginTop: 22, fontSize: 15.5 }}>Main reasons</h3>
                  {whyPoints.map((w, i) => (
                    <div className="line" key={i} style={{ paddingBottom: 4 }}>
                      <span className={w.tone}>{w.icon}</span>
                      <span>{w.text}</span>
                    </div>
                  ))}
                </>
              )}
            </>
          )}
        </div>
      )}

      {tab === 'Recommendations' && (
        <CompareSection productId={productId} onPick={onPick} />
      )}

      {tab === 'Sources' && (
        <div className="card">
          <h3>Where the evidence came from</h3>
          {Object.keys({ ...p.per_source_raw, ...p.per_source }).map(s => {
            const raw = p.per_source_raw?.[s] ?? 0
            const retained = p.per_source?.[s] ?? 0
            const excluded = Math.max(0, raw - retained)
            return (
              <div className="frow" key={s}>
                <div className="fname">{s}</div>
                <div className="num">{raw} raw</div>
                <div style={{ textAlign: 'right' }}>
                  <div className="num">{retained} retained</div>
                  <div className="muted" style={{ fontSize: 12 }}>{excluded} excluded</div>
                </div>
              </div>
            )
          })}
          <p className="muted" style={{ marginTop: 14 }}>
            Reddit is collected live, through Agent Reach/OpenCLI rather than the
            sanctioned Data API — that API returned HTTP 403 to our research
            user-agent, and we did not work around an access control the
            platform chose to apply. Every assessment searches Reddit, Amazon.in
            and YouTube fresh, live, right now — nothing from a previous view of
            this or any other product is reused, so a source missing above means
            it had no discussion of this product this time, not that it was
            skipped.
          </p>
        </div>
      )}

      {tab === 'Model Validation' && (
        <div className="card">
          <h3>How this Trust Score has been validated</h3>
          <p className="muted" style={{ fontSize: 12.5 }}>
            The research-grade detail behind the plain-language assessment on
            Overview — moved here so understanding the methodology is
            optional, never required, to use the dashboard.
          </p>

          <h3 style={{ marginTop: 26 }}>1. Component validation</h3>
          {COMPONENT_VALIDATION.map(c => (
            <div className="valrow" key={c.name}>
              <div className="valhead">
                <b>{c.name}</b>
                <StatusTag status={c.status} />
              </div>
              {c.name === 'Informativeness classifier'
                ? <InformativenessExplainer />
                : <p className="muted" style={{ marginTop: 8, fontSize: 13.5 }}>{c.body}</p>}
            </div>
          ))}

          <h3 style={{ marginTop: 26 }}>2. System design checks</h3>
          {SYSTEM_DESIGN_CHECKS.map(c => (
            <div className="valrow" key={c.name}>
              <div className="valhead">
                <b>{c.name}</b>
                <StatusTag status={c.status} />
              </div>
              <p className="muted" style={{ marginTop: 8, fontSize: 13.5 }}>{c.body}</p>
            </div>
          ))}

          <SourceWeightTable />

          <h3 style={{ marginTop: 26 }}>3. Human validation</h3>
          {p.validation && (
            <div className="pendingblock">
              <div className="valhead">
                <StatusTag status="Pending validation" />
              </div>
              <p style={{ marginTop: 10 }}>{p.validation.note}</p>
            </div>
          )}

          <h3 style={{ marginTop: 26 }}>4. Future validation plan</h3>
          <div className="futurelist">
            {FUTURE_VALIDATION_PLAN.map((item, i) => (
              <div className="line" key={i}>
                <span className="muted">{i + 1}.</span>
                <span>{item}</span>
              </div>
            ))}
          </div>

          <p className="caveat" style={{ marginTop: 26 }}>
            <b>Platform star rating.</b> The retailer's own rating, shown for
            comparison only — it is not measured against this score.
            Comparing the two is left to the reader; no correlation figure is
            claimed here pending the fresh, independent validation study
            described above.
          </p>

          <p className="caveat" style={{ marginTop: 14 }}>
            <b>The ± range.</b> A statistical bootstrap interval, not a
            confidence percentage. Wider means less certain — and width
            mostly reflects whether a second source exists, not how well
            anything was measured.
          </p>

          <p className="caveat" style={{ marginTop: 14 }}>
            <b>Sentiment by feature.</b> {p.aspects_caveat}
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
  const [product, setProduct] = useState(null)
  return (
    <>
      {product ? (
        <div className="wrap dashboard">
          <Nav onHome={() => setProduct(null)} />
          <Assessment productId={product.id} title={product.title}
                      onBack={() => setProduct(null)}
                      onPick={(id, t) => setProduct({ id, title: t })} />
        </div>
      ) : (
        <>
          <div className="wrap"><Nav onHome={() => setProduct(null)} /></div>
          <Landing onPick={(id, title) => setProduct({ id, title })} />
        </>
      )}
    </>
  )
}
