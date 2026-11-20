import { useState, useEffect, useRef } from 'react'
import { Navigate, Link, useNavigate, useParams, useSearchParams, useLocation } from 'react-router-dom'
import { TABS, TAB_SLUG, SLUG_TAB, productPath, comparePath, useOpenProduct, asinQs, pickedAsin } from './routes.js'
import { usePageMeta } from './seo.js'
import { motion, useReducedMotion } from './motion-kit.jsx'
import { AiSummary } from './components/AiSummary.jsx'
import { GoodFor } from './components/GoodFor.jsx'
import { Insights } from './components/Insights.jsx'
import { GooeyInput } from './components/GooeyInput.jsx'
import { Icon, StatusIcon } from './components/icons.jsx'

// THE FRONTEND HOLDS NO SCORING LOGIC. Every number is computed by src/trust
// and served by src/api -- this file only decides what to show, and where.
//
// It also shows NOTHING THE SYSTEM CANNOT PRODUCE, and nothing it can no
// longer stand behind. The original human annotation dataset (60 products, 3
// annotators) was withdrawn on 2026-08-30 because its human provenance could
// not be independently established; every number derived from it was
// removed, not softened. `p.validation` (src/api/services.py VALIDATION) is
// the single source of the human-validation copy.
//
// LAYOUT, 2026-09-15: rebuilt as a minimal Apple-HIG layout (Figma file
// FgnVpdGnHOlycTFkgGraJr) after the previous dashboard put too much text on
// screen at once. Progressive disclosure replaces density: Overview answers
// "can I trust these reviews?" with one number, one sentence and up to three
// reasons; Ask, Specs and Evidence each do one job; the research-grade detail
// (pipeline, validation status, source weights, factor caveats) lives on a
// separate Methodology page. Every live data path is unchanged -- the same
// endpoints and fields, just fewer of them on any one screen.

// Keys must match src/trust/constants.py's SCORE_BANDS labels exactly.
const BAND_TONE = {
  Strong: 'green',
  'Reasonably trustworthy': 'green',
  Mixed: 'orange',
  'Low - treat with caution': 'red',
}

// "53 / Mixed evidence", never "53 = mixed product".
const BAND_EVIDENCE_PHRASE = {
  Strong: 'Strong evidence',
  'Reasonably trustworthy': 'Reasonably strong evidence',
  Mixed: 'Mixed evidence',
  'Low - treat with caution': 'Weak evidence',
}

// Labels come from src/api/services.py's _verdict_for_band.
const VERDICT_TONE = {
  'Recommended': 'green',
  'Recommended with caution': 'orange',
  'Not recommended': 'red',
}
const TONE_ICON = { green: 'ok', orange: 'warn', red: 'no', gray: 'off' }

// Plain-language reading of each factor, both directions. Every phrase maps
// to a real factor (src/trust/constants.py FACTOR_MEANING).
const FACTOR_WHY_PHRASE = {
  f1: { strong: 'No signs of fabricated reviews', weak: 'Some reviews show signs of fabrication' },
  f2: { strong: 'Reviewers appear credible', weak: 'Reviewer credibility is mixed' },
  f3: { strong: 'No signs of undisclosed sponsorship', weak: 'Some evidence may involve undisclosed sponsorship' },
  f4: { strong: 'Platforms agree with each other', weak: 'Platforms disagree on sentiment' },
  f5: { strong: 'Reviews arrived naturally over time', weak: 'Many reviews arrived in short bursts' },
  f6: { strong: 'Plenty of evidence to go on', weak: 'Limited evidence volume' },
}

// Strongest-first then weakest-first, with a possible low-information note
// derived from the evidence-quality numbers rather than a formal factor.
function buildWhyPoints(strengths, concerns, eq) {
  const pts = []
  strengths.slice(0, 2).forEach(f => pts.push({
    tone: 'ok', text: FACTOR_WHY_PHRASE[f.key]?.strong || `${f.name} looks solid`,
  }))
  concerns.slice(0, 2).forEach(f => pts.push({
    tone: 'warn', text: FACTOR_WHY_PHRASE[f.key]?.weak || `${f.name} is a concern`,
  }))
  if (eq && eq.n_relevant > 0 && pts.length < 4 &&
      (eq.n_low_information / eq.n_relevant) > 0.25) {
    pts.push({ tone: 'warn', text: 'Some evidence is low-information' })
  }
  return pts
}

const SUGGESTIONS = ['What are the key specs?', 'What do people complain about?',
                     'How is the battery life?', 'Is it good value for money?']

const BUBBLE_SPRING = { type: 'spring', damping: 1, stiffness: 260, mass: 0.6 }

// source -> platform, so "Reddit · Amazon · YouTube" reads as three sources,
// not five (a creator review and a viewer comment are both YouTube).
const SOURCE_DISPLAY = {
  amazon: 'Amazon', flipkart: 'Flipkart', reddit: 'Reddit',
  youtube: 'YouTube', youtube_transcript: 'YouTube',
}
const SOURCE_ROW_NAME = {
  amazon: 'Amazon reviews', flipkart: 'Flipkart reviews', reddit: 'Reddit discussions',
  youtube: 'YouTube comments', youtube_transcript: 'YouTube creator reviews',
}

// Short platform names for the per-source sentiment rows, where the creator
// review and the viewer comments on the same video are shown separately.
const SOURCE_SHORT = {
  amazon: 'Amazon', flipkart: 'Flipkart', reddit: 'Reddit',
  youtube: 'YouTube', youtube_transcript: 'Creators',
}

// Aspects (src.intelligence.aspect_taxonomy) are CATEGORY-SPECIFIC as of
// 2026-09-16 -- a phone's taxonomy names Camera/Charging, earbuds name
// ANC/Call Quality/Controls, and so on (that module's own docstring has
// the full per-category list). There is deliberately no fixed name list
// here any more: which aspects apply, and how many, depends on the
// product's own detected category, so the frontend never guesses at names
// the backend didn't send -- it just renders `p.aspects` (already sorted
// most-discussed first by services._aspect_breakdown) and reads the total
// taxonomy size off `evidence_quality.aspect_coverage_total`.

function platformNames(counts) {
  const out = []
  for (const k of Object.keys(counts || {})) {
    const label = SOURCE_DISPLAY[k] || k
    if (!out.includes(label)) out.push(label)
  }
  return out
}

function sentence(s) {
  const t = (s || '').trim()
  if (!t) return ''
  const cap = t[0].toUpperCase() + t.slice(1)
  return /[.!?]$/.test(cap) ? cap : `${cap}.`
}

// Amazon.in listing titles run to 200 characters of keywords ("Airdopes 141
// Gen 2, 4 Mics ENx Tech, 48 Hrs Playback, ..."). Headlines show only the
// part before the first separator; the full title stays one hover away.
function shortTitle(t) {
  const s = (t || '').trim()
  const cut = s.split(/\s*[,|]\s*|\s+[-–—]\s+/)[0]
  return cut.length >= 6 && cut.length < s.length ? cut : s
}

function availableFactors(p) {
  return p.factors.filter(f => f.available).sort((a, b) => b.contribution - a.contribution)
}

function plural(n, word) {
  return `${n} ${word}${n === 1 ? '' : 's'}`
}

function fmtTime(s) {
  if (s == null) return '–'
  const m = Math.floor(s / 60), sec = Math.floor(s % 60)
  return `${m}:${String(sec).padStart(2, '0')}`
}

// Seconds -> a YouTube deep link, so a spoken claim can be checked.
function ytAt(url, seconds) {
  if (!url || seconds == null) return url
  const sep = url.includes('?') ? '&' : '?'
  return `${url}${sep}t=${Math.max(0, Math.floor(seconds))}s`
}

// ------------------------------------------------------------------ chrome

function TopBar({ left, center, right, withSeg }) {
  return (
    <header className={`topbar ${withSeg ? 'withseg' : ''}`}>
      <div className="left">{left}</div>
      {center || <div />}
      <div className="right">{right}</div>
    </header>
  )
}

function BackLink({ label, onClick }) {
  return (
    <button className="backlink" onClick={onClick}>
      <Icon.chevronLeft size={20} />{label}
    </button>
  )
}

// ---------------------------------------------------------------- checking

// Five rows, not six: sentiment and the credibility/fabrication/sponsorship
// pass are one thing from the reader's side ("reading the reviews"). Every
// state comes from the real SSE `stages` (GET .../assess-stream) -- a row is
// never shown as done or running before the stream says so.
// Six rows, not five -- 'sentiment' and 'analysis' are two SEPARATE real SSE
// stages this pipeline already emits (see services._assess_events); an
// earlier version of this screen merged them into one "Reading the
// reviews" row for brevity, but a richer view earns showing them as the
// two distinct steps they actually are. `blurb` is a real, static
// description of what that stage does (mirrors the Methodology page's own
// PIPELINE_STAGES facts) -- shown as the row's detail line throughout,
// since the backend doesn't stream a finer-grained number for these three
// than "running"/"done".
// In the order the backend runs them (services._assess_events): Reddit,
// then Amazon.in -- both drive the same browser, so Amazon.in waits for
// Reddit -- with YouTube searched alongside both, then the creators' own
// spoken reviews once the videos are known.
const CHECK_ROWS = [
  { keys: ['reddit'], label: 'Reddit', source: true },
  { keys: ['amazon_in'], label: 'Amazon.in', source: true, waits: 'Starts after Reddit' },
  { keys: ['youtube'], label: 'YouTube comments', source: true },
  { keys: ['transcripts'], label: 'YouTube creator reviews', source: true, waits: 'Starts once the videos are found',
    running: 'Reading what the creators say' },
  { keys: ['sentiment'], label: 'Reading the tone',
    blurb: 'Scoring positive, neutral and negative tone in every collected review.' },
  { keys: ['analysis'], label: 'Spotting fakes and paid reviews',
    blurb: 'Checking for duplicate text, rating mismatches, undisclosed sponsorship and unnatural review timing.' },
  { keys: ['scoring'], label: 'Working out the scores',
    blurb: 'Combining the six checks into the Review Trust, with its likely range.' },
]

function rowState(row, stages) {
  if (row.source) {
    const s = stages[row.keys[0]]
    if (!s) return { state: 'queued', text: row.waits || 'Waiting' }
    if (s.status === 'done') {
      return s.n ? { state: 'done', text: `${plural(s.n, 'review')} collected` }
                 : { state: 'skip', text: 'None found this time' }
    }
    // The stream says 'unavailable' both when a source failed and when it had
    // nothing about this product (e.g. every Reddit thread was off-topic).
    if (s.status === 'unavailable') return { state: 'skip', text: 'Nothing usable found this time' }
    return { state: 'running', text: row.running || 'Searching live…' }
  }
  const last = stages[row.keys[row.keys.length - 1]]
  if (last?.status === 'done') return { state: 'done', text: row.blurb }
  if (row.keys.some(k => stages[k])) return { state: 'running', text: row.blurb }
  return { state: 'queued', text: row.blurb }
}

const SOURCE_STAGE_LABEL = { amazon_in: 'Amazon.in', reddit: 'Reddit', youtube: 'YouTube' }

// One real log line per SSE event, or null for an event that doesn't earn
// one (a repeat/no-op). REQUESTED DIRECTLY as a terminal-style "telemetry"
// view, with a reference screenshot whose OWN log content was invented for
// effect ("Cross-referencing Amazon ASIN ... with bureau SKU catalog",
// "cryptographic ledger proofs", a made-up "89% of positive mentions
// exceed 1.5 years account age") -- this project tore out exactly that
// kind of fabricated per-stage detail once already (see AnalysisProgress's
// own history: a scripted fake terminal log injected on a timer). What's
// adopted here is the LOOK (timestamped lines, a telemetry-style title
// bar) -- every line below is built from a real SSE field this pipeline
// actually sends (source name, real unit count, real status), nothing
// invented to sound more technical.
function logLineFor(msg) {
  const src = SOURCE_STAGE_LABEL[msg.stage]
  if (src) {
    if (msg.status === 'collecting') return { text: `Connecting to ${src}…`, tone: 'run' }
    if (msg.status === 'done') return { text: `${src}: ${plural(msg.n, 'review')} collected`, tone: 'ok' }
    if (msg.status === 'unavailable') return { text: `${src}: nothing usable found this time`, tone: 'dim' }
    return null
  }
  if (msg.stage === 'transcripts') {
    if (msg.status === 'running') return { text: 'Reading YouTube creator reviews…', tone: 'run' }
    if (msg.status === 'done') return { text: `YouTube creators: ${plural(msg.n, 'review')} read`, tone: msg.n ? 'ok' : 'dim' }
  }
  if (msg.stage === 'sentiment') {
    if (msg.status === 'running') return { text: 'Reading reviews for sentiment…', tone: 'run' }
    if (msg.status === 'done') return { text: 'Sentiment read complete', tone: 'ok' }
  }
  if (msg.stage === 'analysis') {
    if (msg.status === 'running') return { text: 'Checking authenticity, credibility and sponsorship signals…', tone: 'run' }
    if (msg.status === 'done') return { text: 'Evidence checks complete', tone: 'ok' }
  }
  if (msg.stage === 'scoring' && msg.status === 'running') {
    return { text: 'Computing the trust score…', tone: 'run' }
  }
  return null
}

function fmtClock(d) {
  const p = n => String(n).padStart(2, '0')
  return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`
}

function TermLogLine({ time, text, tone }) {
  return (
    <div className="term-line">
      <span className="term-time">[{fmtClock(time)}]</span>
      <span className={`term-msg term-${tone}`}>{text}</span>
    </div>
  )
}

function useElapsedSeconds() {
  const startRef = useRef(Date.now())
  const [secs, setSecs] = useState(0)
  useEffect(() => {
    const id = setInterval(() => setSecs(Math.round((Date.now() - startRef.current) / 1000)), 1000)
    return () => clearInterval(id)
  }, [])
  return secs
}

// A live pipeline view, requested directly with a reference mockup: a
// structured stage-by-stage "verification pipeline" above a scrolling
// telemetry-style terminal below, with a real elapsed clock and a guarantee
// callout. The REFERENCE's own content was fabricated for effect
// ("2,140 verified buyer reviews", "cryptographic ledger proofs", a made-up
// "89% of positive mentions exceed 1.5 years account age", fake node-
// latency/throughput numbers) -- this project already tore out exactly
// that kind of invented per-stage detail once (see AnalysisProgress's own
// history: a scripted fake terminal log injected on a timer). What's
// adopted here is the LOOK; every number, label and log line below is
// real -- the real SSE stages (CHECK_ROWS), the real elapsed time
// (a plain client-side clock since the check started), the real product
// id as the "session" badge, and logLineFor's real per-event log lines.
// Short by construction: seven stages, ~8-10 log lines total -- structured
// enough to feel like real infrastructure without being exhausting to
// watch, never a dense wall of manufactured chatter.
const PIPE_PILL = { done: 'Done', running: 'Running', skip: 'Skipped', queued: 'Waiting' }

// Every row shows its own real state -- several run at once (YouTube
// alongside Reddit), so there is no single "current" step to highlight.
function PipeRow({ r }) {
  return (
    <div className={`pipe-row pipe-${r.state}`}>
      <span className="pipe-icon">
        {r.state === 'done' ? <Icon.check size={15} />
          : r.state === 'running' ? <span className="pipe-spin" />
          : r.state === 'skip' ? <Icon.minus size={14} />
          : <span className="qdot" />}
      </span>
      <div className="pipe-main">
        <div className="pipe-label">{r.label}</div>
        {r.text && <div className="pipe-detail">{r.text}</div>}
      </div>
      <span className={`pipe-pill pipe-pill-${r.state}`}>{PIPE_PILL[r.state]}</span>
    </div>
  )
}

// What the check has found so far, from the real progress events: reviews
// collected per source, one short quote from each, the tone split once
// sentiment finishes and the credible count once the fake/paid checks do.
// Turns the wait into something to read instead of a spinner.
function SoFar({ stages }) {
  const sources = ['amazon_in', 'reddit', 'youtube']
    .map(k => ({ k, label: SOURCE_STAGE_LABEL[k], s: stages[k] }))
    .filter(x => x.s?.status === 'done' && x.s.n)
  const total = sources.reduce((n, x) => n + x.s.n, 0) + (stages.transcripts?.n || 0)
  if (!total) return null
  const split = stages.sentiment?.split
  const an = stages.analysis?.status === 'done' ? stages.analysis : null
  const quotes = sources.filter(x => x.s.sample)
  return (
    <section className="sofar fadein" aria-live="polite">
      <div className="pipe-head"><span>So far</span></div>
      <div className="sofar-body">
        <p className="sofar-num"><b>{total}</b> {total === 1 ? 'review' : 'reviews'} collected
          {sources.length > 0 && <> from {sources.map(x => x.label).join(', ')}</>}</p>
        {split && (
          <div className="sofar-split">
            <SentimentBar dist={split} small />
            <span>{pct(split.positive / Math.max(1, split.positive + split.neutral + split.negative))}% positive in tone</span>
          </div>
        )}
        {an?.n_total > 0 && (
          <p className="sofar-cred">{an.n_credible} of {an.n_total} look credible. The rest are set aside before scoring.</p>
        )}
        {quotes.length > 0 && (
          <div className="sofar-quotes">
            {quotes.map(x => (
              <blockquote key={x.k}>“{x.s.sample}”<cite>{x.label}</cite></blockquote>
            ))}
          </div>
        )}
      </div>
    </section>
  )
}

// The tab title follows the check, so it can run in a background tab:
// "(3/7) Checking …" while it works. Assessment sets it back (or to
// "Ready: …" if it finished unseen) once the result arrives.
function useTitleProgress(done, total, title) {
  const name = shortTitle(title) || title
  useEffect(() => { document.title = `(${done}/${total}) Checking ${name}` }, [done, total, name])
}

function Checking({ stages, log, title }) {
  const bodyRef = useRef(null)
  const rows = CHECK_ROWS.map(r => ({ ...r, ...rowState(r, stages) }))
  const done = rows.filter(r => r.state === 'done' || r.state === 'skip').length
  const [copied, setCopied] = useState(false)
  const elapsed = useElapsedSeconds()
  useTitleProgress(done, rows.length, title)

  useEffect(() => {
    bodyRef.current?.scrollTo({ top: bodyRef.current.scrollHeight, behavior: 'smooth' })
  }, [log.length])

  function copyLog() {
    const text = log.map(l => `[${fmtClock(l.time)}] ${l.text}`).join('\n')
    navigator.clipboard?.writeText(text).then(() => {
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    }).catch(() => {})
  }

  return (
    <div className="checking fadein">
      <div className="checking-eyebrow">
        <span className="pipe-spin" />
        <span>Live assessment</span>
        <span className="checking-sep">·</span>
        <span>Elapsed {elapsed}s</span>
      </div>
      <h1 title={title}>Checking the reviews…</h1>
      <p className="sub">
        Checking <b>{shortTitle(title) || title}</b>
      </p>
      <p className="sub" style={{ marginTop: 4 }}>
        A first check reads every source live and usually takes 2 to 5
        minutes. Checks of the same product within a day are faster.
      </p>
      <div className="progress" role="progressbar" aria-label="Progress"
           aria-valuemin={0} aria-valuemax={rows.length} aria-valuenow={done}>
        <i style={{ width: `${Math.max(3, (done / rows.length) * 100)}%` }} />
      </div>

      <SoFar stages={stages} />

      <div className="pipe-card">
        <div className="pipe-head">
          <span>Progress</span>
          <span className="pipe-stage">{done} of {rows.length} done</span>
        </div>
        {rows.map(r => <PipeRow key={r.label} r={r} />)}
      </div>

      {/* The raw log is for the curious, not the default view: closed
          until someone asks for it. */}
      <details className="term-details">
        <summary>Live log</summary>
      <div className="term-window">
        <div className="term-bar">
          <span className="term-dot term-dot-red" />
          <span className="term-dot term-dot-yellow" />
          <span className="term-dot term-dot-green" />
          <span className="term-title">Live log</span>
          <span className="term-live"><span className="term-live-dot" />LIVE</span>
          {log.length > 0 && (
            <button className="term-copy" onClick={copyLog} type="button">
              {copied ? 'Copied' : 'Copy'}
            </button>
          )}
        </div>
        <div className="term-body" aria-live="polite" ref={bodyRef}>
          {log.length === 0 && <div className="term-line"><span className="term-msg term-dim">waiting for the first response…</span></div>}
          {log.map((l, i) => <TermLogLine key={i} {...l} />)}
          <div className="term-line"><span className="term-cursor" /></div>
        </div>
      </div>
      </details>

      <div className="term-note">
        <StatusIcon tone="ok" size={22} />
        <div>
          <div className="term-note-title">Real progress, not a script</div>
          <p>
            Every step and count shown is this exact check, happening
            now. Open the live log to see each one as it arrives. If there
            isn't enough credible evidence when it finishes, the result
            says so instead of guessing.
          </p>
        </div>
      </div>
    </div>
  )
}

// ---------------------------------------------------------------- overview

function ProductHeader({ p }) {
  const names = platformNames(p.per_source_raw)
  return (
    <header className="prodhead">
      <div className="prodmeta">
        {names.join(' · ')}{names.length > 0 && ', '}
        {plural(p.n_total, 'review')} found{p.n_credible != null && `, ${p.n_credible} used`}
      </div>
      <h1 className="prodtitle" title={p.title}>{shortTitle(p.title) || p.product_id}</h1>
    </header>
  )
}

// The Overview's side column, laid out like a flash.co item page: category
// path, photo gallery, rank, title, "Best for". GET /profile is instant
// (reuses the assessment); GET /images may open the Amazon.in listing live
// on first view, so the photo the search already showed (`seed`) stands in
// until the gallery arrives. Nothing here is part of the score -- see
// src/api/product_profile.py.
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

// "2025-09-19" / "2025-09" / "2025" -> "Sep 2025" / "Sep 2025" / "2025".
function fmtReleased(when) {
  if (!when) return null
  const [y, m] = when.split('-')
  return m ? `${MONTHS[+m - 1]} ${y}` : y
}

function ProductHero({ p, ps, productId, title, asin, seed }) {
  const [profile, setProfile] = useState(null)
  const [gallery, setGallery] = useState(null)
  const [facts, setFacts] = useState(null)
  const [openTag, setOpenTag] = useState(null)

  useEffect(() => {
    let ok = true
    setProfile(null); setGallery(null); setFacts(null); setOpenTag(null)
    const qs = `title=${encodeURIComponent(title)}` + (asin ? `&asin=${encodeURIComponent(asin)}` : '')
    fetch(`/api/product/${productId}/profile?${qs}`)
      .then(r => r.json()).then(d => ok && setProfile(d)).catch(() => ok && setProfile({}))
    fetch(`/api/product/${productId}/images?${qs}`)
      .then(r => r.json()).then(d => ok && setGallery(d)).catch(() => ok && setGallery({ images: [] }))
    // Wikipedia / Wikidata over plain HTTP -- independent of everything else.
    fetch(`/api/product/${productId}/facts?title=${encodeURIComponent(title)}`)
      .then(r => r.json()).then(d => ok && setFacts(d)).catch(() => ok && setFacts({}))
    return () => { ok = false }
  }, [productId, title, asin])

  const images = gallery?.images?.length ? gallery.images : (seed?.image ? [seed.image] : [])
  const names = platformNames(p.per_source_raw)
  const tags = profile?.best_for || []
  const rank = profile?.rank

  return (
    <aside className="herocol fadein" aria-label="Product">
      {profile?.category?.length > 0 && (
        <nav className="crumbs" aria-label="Category">
          {profile.category.map((c, i) => (
            <span key={c}>{i > 0 && <span className="crumbsep">/</span>}{c}</span>
          ))}
        </nav>
      )}

      <Gallery images={images} loading={gallery === null} title={shortTitle(title)} />

      {rank && (
        <div className="herorank">
          Rank {rank.rank} of {rank.of} <span>· {rank.group.toLowerCase()} you checked, by product score</span>
        </div>
      )}
      <h1 className="herotitle" title={p.title}>{shortTitle(p.title) || p.product_id}</h1>
      {(ps?.available || facts?.available) && (
        <div className="herochips">
          {ps?.available && !scoring(ps) && (
            <span className={`pill ${ps.reliable ? 'blue' : ''}`} title="Experimental Product Score">
              Product {ps.score} · {ps.band}
            </span>
          )}
          {facts?.available && facts.released && (
            <span className="pill">
              Launched {fmtReleased(facts.released)}{facts.series_page ? ' (series)' : ''}
            </span>
          )}
          {facts?.available && facts.maker && <span className="pill">by {facts.maker}</span>}
        </div>
      )}
      {tags.length > 0 && (
        <div className="bestfor">
          <span className="bestfor-label">Best for</span>
          {tags.map(t => (
            <button key={t.tag} className={`bftag ${openTag === t.tag ? 'on' : ''}`} title={t.reason}
                    aria-expanded={openTag === t.tag} onClick={() => setOpenTag(v => (v === t.tag ? null : t.tag))}>
              {t.tag}
            </button>
          ))}
          <p className="bestfor-why">
            {openTag
              ? tags.find(t => t.tag === openTag)?.reason
              : 'From features reviewers rate well, or from the listing specs. Tap a tag to see why.'}
          </p>
        </div>
      )}
      {facts?.successor?.is_out && (
        <p className="heronotice">
          <Icon.info size={14} />
          <span>A newer model is out: <b>{facts.successor.name}</b>
            {facts.successor.released ? ` (${fmtReleased(facts.successor.released)})` : ''}.</span>
        </p>
      )}
      <div className="heromet">
        {names.join(' · ')}{names.length > 0 && ', '}
        {plural(p.n_total, 'review')} found{p.n_credible != null && `, ${p.n_credible} used`}
      </div>
      {(seed?.price || gallery?.source_url) && (
        <div className="heroprice">
          {seed?.price && <b>{seed.price}</b>}
          {gallery?.source_url && (
            <a className="textlink sm" href={gallery.source_url} target="_blank" rel="noreferrer">
              View on Amazon.in <Icon.external size={12} />
            </a>
          )}
        </div>
      )}

      <ShareButton title={shortTitle(p.title) || title} />

      {facts?.available && (
        <p className="herosource">
          {facts.predecessor?.name && <>Previous model: {facts.predecessor.name} · </>}
          Facts from <a href={facts.wikidata_url} target="_blank" rel="noreferrer">Wikidata</a>
          {facts.wikipedia_url && <> via <a href={facts.wikipedia_url} target="_blank" rel="noreferrer">Wikipedia</a></>}
        </p>
      )}

    </aside>
  )
}

// The phone's own share sheet where there is one, else copy the link. The
// URL already carries the title (and picked listing), so it reopens the
// same product, and the server gives it a preview card with its scores.
function ShareButton({ title }) {
  const [copied, setCopied] = useState(false)
  async function share() {
    const url = window.location.href
    const text = `Can you trust the reviews for ${title}? Here's what Truthified found.`
    if (navigator.share) {
      try { await navigator.share({ title: `${title} | Truthified`, text, url }); return }
      catch (e) { if (e?.name === 'AbortError') return }
    }
    try {
      await navigator.clipboard.writeText(url)
      setCopied(true)
      setTimeout(() => setCopied(false), 2000)
    } catch { window.prompt('Copy this link', url) }
  }
  return (
    <button className="btn btn-gray sm sharebtn" onClick={share} aria-live="polite">
      <Icon.share size={16} />{copied ? 'Link copied' : 'Share'}
    </button>
  )
}

function Gallery({ images, loading, title }) {
  const [i, setI] = useState(0)
  useEffect(() => { setI(0) }, [images.length, images[0]])
  if (!images.length) {
    return loading
      ? <div className="gallery"><div className="gmain skelbox" /></div>
      : null
  }
  const cur = Math.min(i, images.length - 1)
  return (
    <div className={`gallery ${images.length > 1 ? '' : 'single'}`}>
      {images.length > 1 && (
        <div className="gthumbs" role="tablist" aria-label="Photos">
          {images.map((src, k) => (
            <button key={src} role="tab" aria-selected={k === cur} aria-label={`Photo ${k + 1} of ${images.length}`}
                    className={`gthumb ${k === cur ? 'on' : ''}`} onClick={() => setI(k)} onMouseEnter={() => setI(k)}>
              <img src={src} alt="" loading="lazy" />
            </button>
          ))}
        </div>
      )}
      <div className="gmain">
        <img src={images[cur]} alt={`${title}, photo ${cur + 1}`} />
        {loading && <span className="gloading"><span className="spin" /> Loading photos…</span>}
      </div>
    </div>
  )
}

// ---------------------------------------------------------------- two scores
// Review Trust (the Trust Score, src/trust) answers "can I believe these
// reviews?"; the EXPERIMENTAL Product Score (src/intelligence/verdict.py, with
// the src/intelligence/product_score.py formula as its fallback) answers "how good do the believable ones say it is?". Shown side by side,
// never merged. The Product Score arrives with the assessment and is fetched
// again while the background expert-rating lookup is still running, so it
// updates in place once the reviewers' own ratings are in.

const PS_POLL_MS = 6000
const PS_POLL_MAX = 40  // expert lookup, then the verdict's scoring agent
const VERDICT_RUNNING = ['pending', 'waiting_for_experts']
// True while the flash-style verdict is still being worked out.
const scoring = ps => !!ps && ps.method !== 'verdict'
  && (ps.expert_status === 'pending' || VERDICT_RUNNING.includes(ps.verdict_status))

function useProductScore(productId, title, initial, enabled) {
  const [ps, setPs] = useState(initial || null)
  useEffect(() => {
    if (!enabled) return undefined
    let ok = true
    let tries = 0
    let timer
    setPs(initial || null)
    const load = () => fetch(`/api/product/${productId}/product-score?title=${encodeURIComponent(title)}${asinQs()}`)
      .then(r => { if (!r.ok) throw new Error(); return r.json() })
      .then(d => {
        if (!ok) return
        setPs(d)
        // 'failed' keeps polling too: a timed-out verdict is retried server-side after a minute.
        const running = d.expert_status === 'pending' || VERDICT_RUNNING.includes(d.verdict_status)
          || d.verdict_status === 'failed'
        if (running && ++tries < PS_POLL_MAX) timer = setTimeout(load, PS_POLL_MS)
      })
      .catch(() => {})
    load()
    return () => { ok = false; clearTimeout(timer) }
  }, [productId, title, enabled])  // eslint-disable-line react-hooks/exhaustive-deps
  return ps
}

// Blue when good, grey when middling, orange when poor -- and grey whenever
// the reviews behind it can't be relied on. Never green/red: those are the
// Review Trust's colours, and the two must not read as the same thing.
// The cut-offs come with the score (`levels`, set next to each method's own
// bands in src/intelligence/verdict.py and product_score.py), so the colour,
// the band label and the rubric can never disagree. The fallback is the
// formula's, for a payload from before `levels` existed.
const FORMULA_LEVELS = { good: 65, weak: 50 }
const levelsOf = ps => ps?.levels || FORMULA_LEVELS

function productTone(ps) {
  if (!ps?.available || !ps.reliable) return 'gray'
  const lv = levelsOf(ps)
  return ps.score >= lv.good ? 'blue' : ps.score >= lv.weak ? 'gray' : 'orange'
}

function trustLevel(band) {
  const b = (band || '').toLowerCase()
  if (b.startsWith('strong') || b.startsWith('reasonably')) return 'high'
  if (b.startsWith('mixed')) return 'mid'
  return 'low'
}

const COMBINED = {
  'high.high': 'Well reviewed, and the reviews hold up. You can take the praise at face value.',
  'high.mid': 'Well reviewed, but the evidence has weak spots; read the caveats before relying on the praise.',
  'high.low': 'Looks good on paper, but the praise may be inflated; the reviews behind it aren’t trustworthy.',
  'mid.high': 'Trusted reviewers are mixed on it; an honest picture of an average product.',
  'mid.mid': 'Opinions are mixed, and the evidence itself is uneven.',
  'mid.low': 'Opinions are mixed, and the reviews can’t be relied on either way.',
  'low.high': 'Reviewers are genuinely unimpressed; the complaints are worth believing.',
  'low.mid': 'Reviewers aren’t impressed, though the evidence has weak spots.',
  'low.low': 'There isn’t enough reliable information to judge this product.',
}

function combinedMessage(ps, p) {
  if (!ps?.available) {
    return 'Only the Review Trust is available. There are too few clear opinions to rate the product itself.'
  }
  const lv = levelsOf(ps)
  const product = ps.score >= lv.good ? 'high' : ps.score >= lv.weak ? 'mid' : 'low'
  const trust = ps.reliable ? trustLevel(p.band) : 'low'
  return COMBINED[`${product}.${trust}`]
}

// One score card, flash.co-style: a big "NN / 100", then one row per part
// with a bar, the number and a one-line reason. A toggle switches between
// the two scores; they are never shown merged into one number.
const SCORE_VIEW_KEY = 'truthified.scoreView'
const WEAK_BELOW = 45  // Review Trust factor rows: same line meterColor / highlightBarColor use for orange

function loadScoreView() {
  try { return localStorage.getItem(SCORE_VIEW_KEY) } catch { return null }
}

// Product-side rows never use green: green/red belong to the Review Trust.
function productRowColor(score, lv = FORMULA_LEVELS) {
  if (score >= lv.good) return 'var(--blue)'
  if (score < lv.weak) return 'var(--orange)'
  return 'var(--label-3)'
}

function ScoreRow({ label, value, color, sub, weak, na }) {
  return (
    <div className={`srow ${na ? 'na' : ''}`}>
      <div className="srow-top">
        <span>{label}</span>
        {weak && <span className="weaktag"><Icon.info size={12} />Weak</span>}
        <span className="v">{na ? 'n/a' : value}</span>
      </div>
      <div className="meter"><i style={{ width: `${na ? 0 : value}%`, background: color }} /></div>
      {sub && <p className="srow-sub">{sub}</p>}
    </div>
  )
}

function ScorePair({ p, ps, why, onEvidence }) {
  const rated = ps?.available
  const [view, setView] = useState(() => loadScoreView() || 'product')
  const shown = view === 'product' && !rated && ps != null ? 'trust' : view
  const pick = v => {
    setView(v)
    try { localStorage.setItem(SCORE_VIEW_KEY, v) } catch { /* remembered for this visit only */ }
  }

  const tone = BAND_TONE[p.band] || 'gray'
  const isVerdict = ps?.method === 'verdict'
  // While the verdict runs, the formula score is NOT shown: it used to show
  // first and then jump (58 Average -> 81 Excellent, seen live 2026-09-26).
  const pendingScore = scoring(ps)
  const features = isVerdict || pendingScore ? [] : (p.aspects || []).filter(a => a.score != null)
  const factors = p.factors || []

  return (
    <section className="card lg fadein scorepair">
      <div className="scorehead">
        <h2>{shown === 'product' ? 'Product score' : 'Review trust'}</h2>
        <div className="seg" role="group" aria-label="Which score">
          <button className={shown === 'product' ? 'on' : ''} aria-pressed={shown === 'product'}
                  onClick={() => pick('product')}>Product score</button>
          <button className={shown === 'trust' ? 'on' : ''} aria-pressed={shown === 'trust'}
                  onClick={() => pick('trust')}>Review trust</button>
        </div>
      </div>

      {shown === 'product' ? (
        <>
          <div className="bignum">
            <b className={pendingScore ? 'pending' : ''}>{rated && !pendingScore ? ps.score : '--'}</b><span className="of">/ 100</span>
            <span className="bignum-band">{pendingScore ? 'Scoring' : rated ? ps.band : ps ? 'Not rated' : 'Loading'}</span>
            <span className="badge">Experimental</span>
          </div>
          <p className="bignum-sub">
            How good trusted reviewers{ps?.n_expert_ratings ? ' and experts' : ''} say it is.
            {!rated && ps && ' Too few clear opinions to rate the product itself.'}
          </p>

          {rated && !pendingScore && !ps.reliable && (
            <p className="psnote warn"><Icon.info size={14} /><span>{ps.reliability_note}</span></p>
          )}
          {!pendingScore && ps?.disagreement && (
            <p className="psnote warn">
              <Icon.info size={14} />
              <span>{ps.disagreement.text} Experts {ps.disagreement.experts}, buyers {ps.disagreement.buyers}.</span>
            </p>
          )}
          {!isVerdict && !pendingScore && ps?.verdict_status === 'unavailable' && rated && (
            <p className="psnote"><Icon.info size={14} />
              <span>This is the quick formula score; the detailed verdict is switched off on this server.</span></p>
          )}
          {!isVerdict && !pendingScore && ps?.verdict_status === 'failed' && (
            <p className="psnote"><Icon.info size={14} />
              <span>The detailed verdict could not be worked out just now, so this is the quick formula score.
                It will try again shortly.</span></p>
          )}
          {pendingScore && (
            <p className="psnote" role="status"><span className="spin" />
              <span>Reading expert, YouTube and buyer reviews, then fact-checking them. The score appears
                here in about a minute; the Review Trust is ready now.</span></p>
          )}

          {isVerdict && ps.basis && <BasisNote basis={ps.basis} />}
          {isVerdict && <VerdictRows ps={ps} />}

          {features.length > 0 && (
            <div className="srows">
              {features.map(a => (
                <ScoreRow key={a.aspect} label={a.label} value={a.score}
                          color={productRowColor(a.score, levelsOf(ps))}
                          weak={a.score < levelsOf(ps).weak}
                          sub={`${a.score}% of ${plural(a.n_units, 'trusted mention')} were positive`
                               + (a.mode === 'cross_platform' ? ', checked across platforms.' : '.')} />
              ))}
              <p className="srows-note">
                Feature rows show the share of positive mentions, not a lab rating. Together they are
                one of four parts of the Product Score, listed below.
              </p>
            </div>
          )}
        </>
      ) : (
        <>
          <div className="bignum">
            <b>{p.display_number ? Math.round(p.trust_score) : '--'}</b><span className="of">/ 100</span>
            <span className="bignum-band"><span className={`dot tone-${tone}`} />{BAND_EVIDENCE_PHRASE[p.band] || p.band}</span>
          </div>
          <p className="bignum-sub">How far you can rely on these reviews. It says nothing about whether the product is good.</p>

          {factors.length > 0 && (
            <div className="srows">
              {factors.map(f => (
                <ScoreRow key={f.key} label={f.name} value={f.available ? Math.round(f.value * 100) : 0}
                          color={meterColor(f)} na={!f.available}
                          weak={f.available && f.value * 100 < WEAK_BELOW}
                          sub={f.available ? f.meaning : 'Not enough data to work this out here.'} />
              ))}
            </div>
          )}

          <button className="textlink" style={{ marginTop: 18 }} onClick={onEvidence}>
            How the Review Trust was worked out <Icon.chevronRight size={14} />
          </button>
        </>
      )}

      {!pendingScore && <p className="combined">{combinedMessage(ps, p)}</p>}

      {shown === 'trust' && why.length > 0 && (
        <div className="checks">
          <div className="hlgrouphead">Why this Review Trust</div>
          {why.map((w, i) => (
            <div className="check" key={i}><StatusIcon tone={w.tone} /><span>{w.text}</span></div>
          ))}
        </div>
      )}

      <div className="scoredetails">
        {shown === 'product' && !isVerdict && !pendingScore && <ProductScoreBreakdown ps={ps} />}
        <ScoreMeaning />
      </div>
    </section>
  )
}

// ------------------------------------------------------------------ verdict
// The flash.co-style Product Score (src/intelligence/verdict.py): category
// sub-scores with a one-line reason, averaged. Every row, strength and
// weakness cites the fact-checked findings it rests on; tapping it shows them.
const KIND_LABEL = { expert: 'Expert review', youtube: 'YouTube review', buyers: 'Trusted buyers', spec: 'Spec sheet' }

function CitedClaims({ ids, claims }) {
  const rows = (ids || []).map(i => claims?.[i]).filter(Boolean)
  if (!rows.length) return null
  return (
    <ul className="cited">
      {rows.map((c, i) => (
        <li key={i}>
          <span className="cited-kind">{KIND_LABEL[c.kind] || c.kind}{c.kind === 'expert' ? `, ${c.source}` : ''}</span>
          <span>{c.text}</span>
          {c.url && <a className="textlink sm" href={c.url} target="_blank" rel="noreferrer">Source <Icon.external size={11} /></a>}
        </li>
      ))}
    </ul>
  )
}

function VerdictRows({ ps }) {
  const [open, setOpen] = useState(null)
  return (
    <div className="srows">
      {ps.categories.map(c => (
        <div key={c.name}>
          <button className="srow-btn" aria-expanded={open === c.name}
                  onClick={() => setOpen(v => (v === c.name ? null : c.name))}>
            {/* "Weak" below the rubric's "good" line: 45-59 is "a notable weakness". */}
            <ScoreRow label={c.name} value={c.score} color={productRowColor(c.score, levelsOf(ps))}
                      weak={c.score < levelsOf(ps).good} sub={c.reason} />
          </button>
          {open === c.name && <CitedClaims ids={c.claim_ids} claims={ps.claims} />}
        </div>
      ))}
      <p className="srows-note">
        Average of {ps.categories.length} category scores. Tap a row to see the findings behind it.
      </p>
    </div>
  )
}

function fmtResearched(ts) {
  if (!ts) return null
  return new Date(ts * 1000).toLocaleDateString('en-IN', { day: 'numeric', month: 'short' }).toUpperCase()
}

function FindingList({ title, items, mark, tone, claims }) {
  const [open, setOpen] = useState(null)
  if (!items?.length) return null
  return (
    <div className="vfindings">
      <h3>{title}<span className="count">{items.length}</span></h3>
      {items.map((f, i) => (
        <div key={i}>
          <button className="finding" aria-expanded={open === i} onClick={() => setOpen(v => (v === i ? null : i))}>
            <span className={`fmark ${tone}`}>{mark}</span><span>{f.text}</span>
          </button>
          {open === i && <CitedClaims ids={f.claim_ids} claims={claims} />}
        </div>
      ))}
    </div>
  )
}

function WhatRan({ ps }) {
  const pl = ps.pipeline || {}
  const k = pl.by_kind || {}
  const rows = [
    ['Expert agent', 'Read editorial reviews: their pros, cons and verdicts', `${k.expert || 0} findings kept`],
    ['YouTube agent', 'Read creator-review transcripts, where the video has one',
      k.youtube ? `${k.youtube} findings kept` : 'No transcripts for this product'],
    ['Buyer agent', 'Read the trusted buyer reviews that passed the fake and paid filters', `${k.buyers || 0} findings kept`],
    ['Spec agent', 'Read the listing’s spec sheet', `${pl.spec_rows || 0} spec rows`],
    ['Fact-check agent', 'Dropped any finding that two independent sources did not both report',
      `${pl.tested || 0} tested, ${pl.killed || 0} dropped, ${pl.kept || 0} kept`],
    ['Scoring agent', 'Scored each category from the kept findings only, then averaged',
      `${pl.categories_scored || 0} sub-scores averaged to ${ps.score}`],
  ]
  return (
    <div className="whatran fadein">
      <div className="whatran-stats">
        <div><b>{pl.sources || 0}</b><span>sources read</span></div>
        <div><b>{pl.tested || 0}</b><span>findings tested</span></div>
        <div><b>{pl.kept || 0}</b><span>kept</span></div>
      </div>
      {rows.map(([name, task, result]) => (
        <div className="agentrow" key={name}>
          <div className="agentname">{name}</div>
          <div className="agenttask">{task}</div>
          <div className="agentres">{result}</div>
        </div>
      ))}
    </div>
  )
}

// What the verdict rests on (verdict.evidence_basis): expert-led, mixed, or
// buyer-led -- so a score built from buyer reviews is never read as an
// expert consensus.
const BASIS_TAG = { experts: 'Expert-led', mixed: 'Experts + buyers', buyers: 'Buyer-led' }
function BasisNote({ basis }) {
  return (
    <p className={`basisnote ${basis.lead}`}>
      <span className="basistag">{BASIS_TAG[basis.lead] || basis.lead}</span>
      <span>{basis.text}</span>
    </p>
  )
}

function VerdictPanel({ ps }) {
  const [showRan, setShowRan] = useState(false)
  const running = ps?.expert_status === 'pending' || VERDICT_RUNNING.includes(ps?.verdict_status)

  if (ps?.method !== 'verdict') {
    return (
      <section className="card lg fadein verdictpanel">
        <h2>Verdict</h2>
        {running ? (
          <p className="psnote" role="status"><span className="spin" />
            <span>Reading expert reviews, YouTube reviews, buyer reviews and the spec sheet, then fact-checking
              and scoring. This takes up to a minute the first time.</span></p>
        ) : (
          <p className="muted" style={{ marginTop: 12 }}>
            {ps?.verdict_status === 'failed'
              // The raw reason is a stack of provider errors; never show that to a shopper.
              ? 'The scoring service is slow to respond right now. This page will try again in about a minute.'
              : ps?.verdict_status === 'unavailable'
              ? 'The detailed verdict is switched off on this server, so the Product Score uses the quick formula.'
              : `No verdict for this product yet. ${ps?.verdict_reason || 'There is not enough fact-checked evidence to score it by category.'}`}
          </p>
        )}
      </section>
    )
  }

  return (
    <section className="card lg fadein verdictpanel">
      {ps.verdict && <blockquote className="verdictquote">{ps.verdict}</blockquote>}
      {ps.basis && <BasisNote basis={ps.basis} />}
      <div className="verdictmeta">
        {ps.generated_at && <span className="researched">Researched {fmtResearched(ps.generated_at)}</span>}
        <button className="textlink" aria-expanded={showRan} onClick={() => setShowRan(v => !v)}>
          {showRan ? 'Hide what ran' : 'See what ran'} <Icon.chevronRight size={14} />
        </button>
      </div>
      {showRan && <WhatRan ps={ps} />}

      <div className="verdictscore">
        <h2>Product score</h2>
        <div className="bignum">
          <b>{ps.score}</b><span className="of">/ 100</span>
          <span className="bignum-band">{ps.band}</span>
          <span className="badge">Experimental</span>
        </div>
        {!ps.reliable && <p className="psnote warn"><Icon.info size={14} /><span>{ps.reliability_note}</span></p>}
        <VerdictRows ps={ps} />
      </div>

      <FindingList title="What we found" items={ps.found} mark="+" tone="ok" claims={ps.claims} />
      <FindingList title="Watch out for" items={ps.watch_out} mark="!" tone="warn" claims={ps.claims} />
      <p className="smallnote" style={{ marginTop: 18 }}><Icon.info size={14} /><span>{ps.note}</span></p>
    </section>
  )
}

function ProductScoreBreakdown({ ps }) {
  if (!ps?.available) return null
  const experts = ps.components.find(c => c.key === 'experts')?.detail?.ratings || []
  return (
    <details className="scoredisc">
      <summary><span className="grow">What the Product Score is made of</span><Icon.chevronRight size={14} className="chev" /></summary>
      <div className="body">
        <div className="psrows">
          {ps.components.map(c => (
            <div className="psrow" key={c.key}>
              <div className="psrow-top">
                <span>{c.label}</span>
                <span className="psrow-val">{c.value}<span className="faint"> · {Math.round(c.weight * 100)}% of the score</span></span>
              </div>
              <div className="meter"><i style={{ width: `${c.value}%`, background: 'var(--blue)' }} /></div>
              <div className="psrow-sub">
                {c.key === 'experts' ? plural(c.n, 'published rating')
                  : c.key === 'stars' ? `${c.detail?.mean_stars}★ average from ${plural(c.n, 'trusted Amazon.in review')}`
                  : c.key === 'aspects' ? `${plural(c.detail?.features, 'feature')}, ${plural(c.n, 'mention')}`
                  : `${plural(c.n, 'trusted opinion')}, each platform counted equally`}
              </div>
            </div>
          ))}
        </div>
        {experts.length > 0 && (
          <div className="psexperts">
            {experts.map(r => (
              <span className="badge" key={r.outlet}>{r.outlet} {+r.value.toFixed(1)}/{+r.best.toFixed(0)}</span>
            ))}
          </div>
        )}
        {ps.missing?.length > 0 && <p className="psmissing">Not available for this product: {ps.missing.join(', ')}. The rest share its weight.</p>}
        <p className="psmissing">{ps.note} Small samples are pulled toward 50 so a handful of reviews can’t give an extreme score.</p>
      </div>
    </details>
  )
}

const TRUST_LEVELS = [
  ['80–100', 'Strong', 'The reviews look genuine and agree across sites, so go by what they say.'],
  ['60–79', 'Reasonably trustworthy', 'Mostly reliable; read the caveats.'],
  ['40–59', 'Mixed', 'Real warning signs, such as review bursts or sites disagreeing. Don’t rely on the star rating alone.'],
  ['0–39', 'Low', 'The reviews can’t be trusted; check elsewhere before buying.'],
  ['–', 'No score', 'Too few reviews to judge, so we decline rather than guess.'],
]
const PRODUCT_LEVELS = [
  ['80–100', 'Excellent'], ['65–79', 'Good'], ['50–64', 'Average'], ['35–49', 'Below average'], ['0–34', 'Poor'],
]

function ScoreMeaning() {
  return (
    <details className="scoredisc">
      <summary><span className="grow">What do these two scores mean?</span><Icon.chevronRight size={14} className="chev" /></summary>
      <div className="body meaning">
        <div className="meaninggrid">
          <div>
            <h3>Review Trust: can you believe the reviews?</h3>
            <p>How far the reviews themselves can be relied on. It says nothing about whether the product is good.</p>
            <table className="leveltable">
              <tbody>
                {TRUST_LEVELS.map(([range, name, text]) => (
                  <tr key={name}><td>{range}</td><td><b>{name}</b>: {text}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
          <div>
            <h3>Product Score: how good is it?</h3>
            <p>How good the product is, scored by category from findings that two independent sources agree on.
              Buyer reviews count only after the fake, paid and off-topic filters. Experimental.</p>
            <table className="leveltable">
              <tbody>
                {PRODUCT_LEVELS.map(([range, name]) => <tr key={name}><td>{range}</td><td><b>{name}</b></td></tr>)}
              </tbody>
            </table>
            <p className="faint">Four category scores from fact-checked findings (experts, YouTube, trusted buyers, spec sheet), averaged. See the Verdict tab.</p>
          </div>
        </div>
        <h3>Reading them together</h3>
        <ul className="meaninglist">
          <li><b>4.8★ but low Review Trust:</b> the rating is probably inflated, for example by a burst of reviews in one week. Be careful.</li>
          <li><b>3.9★ with high Review Trust:</b> the rating is honest, so the flaws people mention are real.</li>
          <li><b>High Product Score, high Review Trust:</b> well reviewed, and the reviews hold up.</li>
        </ul>
        <h3>What neither score tells you</h3>
        <ul className="meaninglist">
          <li>Whether it suits you. See “What it’s good for” and the feature scores.</li>
          <li>Whether it’s good value for money.</li>
          <li>That every single review is genuine. Both are overall readings.</li>
        </ul>
      </div>
    </details>
  )
}

function Overview({ p, ps, productId, title, onAsk, onEvidence, onPick }) {
  const [q, setQ] = useState('')
  const shown = availableFactors(p)
  const strengths = shown.filter(f => f.value >= 0.65)
  const concerns = shown.filter(f => f.value < 0.45)
  const why = buildWhyPoints(strengths, concerns, p.evidence_quality).slice(0, 3)

  return (
    <div className="vstack">
      <Freshness f={p.freshness} />

      {/* Answer first, detail after: the scores, what reviewers say and
          the recommendation, then the question box while it's still in
          view; the feature-by-feature breakdowns follow for anyone who
          wants to dig in. */}
      <ScorePair p={p} ps={ps} why={why} onEvidence={onEvidence} />

      <AiSummary productId={productId} title={title} refused={p.refused} />

      <div className="grid2">
        <VerdictCard p={p} />
        <SentimentCard p={p} />
      </div>

      <form className="askfield"
            onSubmit={e => {
              e.preventDefault()
              const v = q.trim()
              if (!v) return
              setQ('')
              onAsk(v)
            }}>
        <input value={q} onChange={e => setQ(e.target.value)}
               placeholder="Ask anything about these reviews…" aria-label="Ask a question" />
        <button className="sendbtn" type="submit" disabled={!q.trim()} aria-label="Ask">
          <Icon.arrowUp size={16} strokeWidth={2.5} />
        </button>
      </form>

      <AtAGlance p={p} />

      <GoodFor productId={productId} title={title} refused={p.refused} />

      <AspectHighlights aspects={p.aspects} />

      <AspectSection aspects={p.aspects} caveat={p.aspects_caveat_short}
                    coverageTotal={p.evidence_quality?.aspect_coverage_total} />

      <Contradictions aspects={p.aspects} onAsk={onAsk} />

      <Insights productId={productId} title={title} refused={p.refused} onPick={onPick} />

      <RecentlyChecked productId={productId} onPick={onPick} />
    </div>
  )
}

// GET /api/session/recent -- explicitly NOT a recommendation engine: it only
// lists what THIS user already looked up THIS session, and renders nothing
// until there is something to list.
function RecentlyChecked({ productId, onPick }) {
  const navigate = useNavigate()
  const [items, setItems] = useState(null)
  useEffect(() => {
    let ok = true
    fetch(`/api/session/recent?exclude=${encodeURIComponent(productId)}`)
      .then(r => r.json()).then(d => ok && setItems(d.products || []))
      .catch(() => ok && setItems([]))
    return () => { ok = false }
  }, [productId])

  if (!items?.length) return null
  return (
    <section>
      <div className="sechead"><h2>Recently checked</h2><span className="aside">This session only</span></div>
      <div className="list">
        {items.map(it => (
          <div className="rowpair" key={it.product_id}>
            <button className="row" onClick={() => onPick(it.product_id, it.title, it.asin)}>
              <span className={`scorechip ${VERDICT_TONE[it.verdict] || 'gray'}`}>
                {it.trust_score != null ? Math.round(it.trust_score) : '–'}
              </span>
              <span className="grow">
                <span className="rowtitle clamp1">{it.title}</span>
                {it.main_concern && <span className="rowsub">Main concern: {it.main_concern}</span>}
              </span>
              <Icon.chevronRight size={16} className="faint" />
            </button>
            <button className="rowaction" onClick={() => navigate(comparePath(productId, it.product_id))}>
              Compare
            </button>
          </div>
        ))}
      </div>
    </section>
  )
}

// A standalone "Browse" page -- the flash.co-style ranked grid the panel
// asked for, adapted to what this app actually has: THIS SESSION'S own
// checked products, ranked by trust score, never a pre-built catalogue.
// Reuses GET /api/session/recent verbatim (same endpoint RecentlyChecked
// already renders as a row list inside a product page) -- no new backend,
// no fabricated "Top 256" claim this app cannot back up with a real,
// continuously re-scraped catalogue (see that endpoint's own docstring on
// why: "NOT a recommendation engine").
// "Best product" ranks by the Product Score -- reliable ones first, so a
// product whose reviews can't be trusted never tops the list on inflated
// praise; "Most trustworthy reviews" ranks by the Trust Score.
const BROWSE_EXAMPLES = ['boAt Airdopes 141', 'Noise Buds VS104', 'OnePlus 13s']

const BROWSE_SORTS = [
  ['product', 'Best product'],
  ['trust', 'Most trustworthy reviews'],
]

function sortForBrowse(items, by) {
  const scored = items.filter(it => it.trust_score != null)
  if (by === 'trust') return scored.sort((a, b) => b.trust_score - a.trust_score)
  // Reliable first, then verdict scores above formula ones (different scales,
  // never interleaved -- same rule as the backend's session rank), then score.
  const key = it => (it.product_score?.reliable ? 1000 : 0)
    + (it.product_score?.method === 'verdict' ? 500 : 0) + (it.product_score?.score ?? -1)
  return scored.sort((a, b) => key(b) - key(a) || b.trust_score - a.trust_score)
}

function Browse({ onBack, onPick }) {
  const [items, setItems] = useState(null)
  const [err, setErr] = useState(null)
  const [sortBy, setSortBy] = useState('product')
  const [picking, setPicking] = useState(false)
  const [picked, setPicked] = useState([])
  const navigate = useNavigate()

  // In compare mode a card picks instead of opening; the second pick
  // goes straight to the comparison.
  function pick(it) {
    if (picked.includes(it.product_id)) { setPicked(picked.filter(id => id !== it.product_id)); return }
    const next = [...picked, it.product_id]
    if (next.length === 2) navigate(comparePath(next[0], next[1]))
    else setPicked(next)
  }

  useEffect(() => {
    let ok = true
    fetch('/api/session/recent')
      .then(r => r.json()).then(d => ok && setItems(d.products || []))
      .catch(() => ok && setErr('Could not load your checked products.'))
    return () => { ok = false }
  }, [])

  const ranked = sortForBrowse([...(items || [])], sortBy)

  return (
    <div>
      <TopBar left={<BackLink label="Home" onClick={onBack} />} />
      <main className="page">
        <div className="sectionhead2">
          <h1>Products you've checked</h1>
          <p className="sub">
            Only what you looked up this session, never a pre-built catalogue.
          </p>
        </div>

        {ranked.length > 1 && (
          <div className="chips" role="group" aria-label="Sort by" style={{ justifyContent: 'center', marginTop: 20 }}>
            {BROWSE_SORTS.map(([key, label]) => (
              <button key={key} className={`chip ${sortBy === key ? 'on' : ''}`} aria-pressed={sortBy === key}
                      onClick={() => setSortBy(key)}>{label}</button>
            ))}
            <button className={`chip ${picking ? 'on' : ''}`} aria-pressed={picking}
                    onClick={() => { setPicking(v => !v); setPicked([]) }}>
              {picking ? 'Cancel compare' : 'Compare two'}
            </button>
          </div>
        )}
        {picking && (
          <p className="smallnote center" role="status" style={{ marginTop: 12 }}>
            {picked.length === 0 ? 'Pick two products to compare.' : 'Pick one more.'}
          </p>
        )}

        {items === null && (
          <div className="searching" role="status"><span className="spin" /> Loading…</div>
        )}
        {err && <p className="inlineerror" role="alert">{err}</p>}

        {items !== null && ranked.length === 0 && (
          <div className="card emptystate">
            <h2>Nothing checked yet</h2>
            <p className="muted">
              Every product you check appears here, ranked, so you can compare them. Start with one of
              these or search for your own.
            </p>
            <div className="chips" style={{ justifyContent: 'center', marginTop: 18 }}>
              {BROWSE_EXAMPLES.map(x => (
                <Link key={x} className="chip" to={`/?q=${encodeURIComponent(x)}`}>{x}</Link>
              ))}
            </div>
            <button className="btn btn-primary" onClick={onBack} style={{ marginTop: 18 }}>
              Search for a product
            </button>
          </div>
        )}

        {ranked.length > 0 && (
          <div className="browsegrid">
            {ranked.map((it, i) => (
              <button key={it.product_id}
                      className={`browsecard ${picking ? 'picking' : ''} ${picked.includes(it.product_id) ? 'picked' : ''}`}
                      aria-pressed={picking ? picked.includes(it.product_id) : undefined}
                      onClick={() => (picking ? pick(it) : onPick(it.product_id, it.title, it.asin))}>
                <div className="browserank">#{String(i + 1).padStart(2, '0')}</div>
                <div className="browsetitle clamp1">{it.title}</div>
                {it.main_concern && (
                  <div className="browseconcern">Main concern: {it.main_concern}</div>
                )}
                <div className="browsefoot">
                  <span className="browsescore" title="Experimental Product Score">
                    <span className={`scorechip ${it.product_score?.reliable ? 'blue' : 'gray'}`}>
                      {it.product_score ? it.product_score.score : '–'}
                    </span>
                    <span>{it.product_score ? it.product_score.band : 'Not rated'}</span>
                  </span>
                  <span className="browsescore" title="Review Trust">
                    <span className={`scorechip ${VERDICT_TONE[it.verdict] || 'gray'}`}>
                      {Math.round(it.trust_score)}
                    </span>
                    <span>trust</span>
                  </span>
                </div>
              </button>
            ))}
          </div>
        )}
      </main>
    </div>
  )
}

function pct(x) {
  return Math.round((x ?? 0) * 100)
}

// Three segments, never one number -- collapsing "62% of mentions were
// positive" into a single figure is exactly what would make it read as a
// 6.2/10 product rating.
function SentimentBar({ dist, small }) {
  const total = (dist?.positive ?? 0) + (dist?.neutral ?? 0) + (dist?.negative ?? 0)
  const cls = `sentbar ${small ? 'sm' : ''}`
  if (!total) return <div className={cls} />
  const pos = pct(dist.positive / total)
  const neu = pct(dist.neutral / total)
  const neg = Math.max(0, 100 - pos - neu)
  return (
    <div className={cls} role="img" aria-label={`${pos}% positive, ${neu}% neutral, ${neg}% negative`}>
      {pos > 0 && <i className="pos" style={{ width: `${pos}%` }} />}
      {neu > 0 && <i className="neu" style={{ width: `${neu}%` }} />}
      {neg > 0 && <i className="neg" style={{ width: `${neg}%` }} />}
    </div>
  )
}

// Four real counts straight off the payload (evidence_quality is
// services._evidence_quality_summary). None of them feed the score.
function AtAGlance({ p }) {
  const eq = p.evidence_quality || {}
  const nPlatforms = eq.n_platforms ?? platformNames(p.per_source).length
  const tiles = [
    { v: p.n_total, l: 'Reviews found' },
    { v: p.n_credible ?? '–', l: 'Used for the score' },
    { v: nPlatforms, l: nPlatforms === 1 ? 'Platform' : 'Platforms' },
    { v: <>{eq.aspect_coverage ?? 0}{' '}<small>of {eq.aspect_coverage_total ?? '–'}</small></>,
      l: 'Features discussed' },
  ]
  return (
    <div className="stats">
      {tiles.map((t, i) => (
        <div className="stattile" key={i}><div className="v">{t.v}</div><div className="l">{t.l}</div></div>
      ))}
    </div>
  )
}

// The most useful few, then more on request -- matches AiSummary's own
// "Show N more" pattern. `aspects` arrives pre-sorted, most-discussed
// first (services._aspect_breakdown), so this is a plain slice, never a
// second ranking invented here.
const ASPECTS_SHOWN_DEFAULT = 6

// Colour tiers for a highlight bar's own score -- SAME thresholds
// meterColor() already uses for factor bars (0.65/0.45), just read against
// a 0-100 score instead of a 0-1 factor value, so a bar reads the same
// "good/mixed/needs attention" way everywhere else in this dashboard does.
function highlightBarColor(score) {
  if (score >= 65) return 'var(--green)'
  if (score < 45) return 'var(--orange)'
  return 'var(--blue)'
}

// Product highlights -- a SEPARATE section from AspectSection below, not a
// replacement for it (kept explicitly side by side, per direct feedback:
// ABSA's own per-source sentiment breakdown stays exactly as it is). This
// reads the SAME `aspects` array (services._aspect_breakdown), using the
// `score` field it now also carries -- see that function's own docstring
// for what the number means and does not mean: "% of credible mentions
// that were positive", never "this camera rates 92/100". The bucket a
// bullet lands in (What stood out / Watch out for) reuses bucketSentiment
// on the SAME distribution AspectSection itself buckets from, so the two
// sections can never quietly disagree about whether an aspect reads
// positive or negative.
function AspectHighlights({ aspects }) {
  const scored = (aspects || []).filter(a => a.score != null)
  if (scored.length === 0) return null

  const withBucket = scored.map(a => ({
    ...a,
    bucket: bucketSentiment(a.mode === 'cross_platform' ? poolDistributions(a.distributions) : a.distribution),
  }))
  const bars = [...withBucket].sort((a, b) => b.score - a.score)
  const positives = withBucket.filter(a => a.bucket?.tone === 'ok').sort((a, b) => b.score - a.score)
  const negatives = withBucket.filter(a => a.bucket?.tone === 'no').sort((a, b) => a.score - b.score)

  return (
    <section className="card fadein">
      <div className="sechead">
        <h2>Product highlights</h2>
        <span className="aside">% of mentions that were positive</span>
      </div>

      <div className="hlbars">
        {bars.map(a => (
          <div className="hlbar" key={a.aspect}>
            <div className="hlbar-top">
              <span>{a.label}</span>
              <span className="hlbar-score">{a.score}</span>
            </div>
            <div className="meter">
              <i style={{ width: `${a.score}%`, background: highlightBarColor(a.score) }} />
            </div>
          </div>
        ))}
      </div>

      {positives.length > 0 && (
        <div className="checks" style={{ marginTop: 22 }}>
          <div className="hlgrouphead">What stood out</div>
          {positives.map(a => (
            <div className="check" key={a.aspect}>
              <StatusIcon tone="ok" size={18} />
              <span>{a.label}: {a.score}% of {plural(a.n_units, 'mention')} were positive</span>
            </div>
          ))}
        </div>
      )}

      {negatives.length > 0 && (
        <div className="checks" style={{ marginTop: 18 }}>
          <div className="hlgrouphead">Watch out for</div>
          {negatives.map(a => (
            <div className="check" key={a.aspect}>
              <StatusIcon tone="warn" size={18} />
              <span>{a.label}: only {a.score}% of {plural(a.n_units, 'mention')} were positive</span>
            </div>
          ))}
        </div>
      )}

      <p className="smallnote" style={{ marginTop: 16 }}>
        <Icon.info size={14} />
        <span>
          Built from the same mentions as "What reviewers say about each feature" below:
          a share of positive mentions, not a rating of the product itself.
        </span>
      </p>
    </section>
  )
}

// Aspect-based sentiment (src/intelligence/aspect_taxonomy.py, scored via
// src/intelligence/absa.py, through services._aspect_breakdown). An aspect
// two platforms each talked about enough is `cross_platform` and expands
// into one bar per source -- the disagreement between a high-incentive and
// a low-incentive source is the signal this system is built on. Otherwise
// it's one pooled distribution. The TAXONOMY itself is category-specific
// (a phone and a pair of earbuds are read through different aspect lists)
// -- see that module's own docstring; nothing here needs to know which
// category this product is, only how to render whatever it got back.
function AspectSection({ aspects, caveat, coverageTotal }) {
  const [open, setOpen] = useState(null)
  const [showAll, setShowAll] = useState(false)
  const covered = (aspects || []).filter(a =>
    a.mode === 'aggregate' ? a.distribution : a.distributions)
  const shown = showAll ? covered : covered.slice(0, ASPECTS_SHOWN_DEFAULT)
  const nMissing = Math.max(0, (coverageTotal ?? covered.length) - covered.length)

  return (
    <section>
      <div className="sechead">
        <h2>What reviewers say about each feature</h2>
        <span className="aside">Aspect-based sentiment</span>
      </div>
      <div className="list">
        {covered.length === 0 && (
          <div className="row muted" style={{ fontSize: 15 }}>
            No feature was mentioned often enough to summarise.
          </div>
        )}
        {shown.map(a => {
          const cross = a.mode === 'cross_platform'
          const dist = cross ? poolDistributions(a.distributions) : a.distribution
          const b = bucketSentiment(dist)
          const isOpen = open === a.aspect
          const inner = (
            <>
              <div>
                <div className="an">{a.label}</div>
                <div className="am">
                  {cross
                    ? `${pct(a.agreement)}% agreement across ${Object.keys(a.distributions).length} sources`
                    : plural(a.n_units, 'mention')}
                </div>
              </div>
              <div className="sentwrap"><SentimentBar dist={dist} /></div>
              <div className="ab">
                {b && <span className={`badge ${b.tone}`}>{b.label}</span>}
                {cross && (
                  <Icon.chevronRight size={14} className="faint"
                                     style={{ transform: isOpen ? 'rotate(90deg)' : 'none', transition: 'transform .2s' }} />
                )}
              </div>
            </>
          )
          return (
            <div key={a.aspect}>
              {cross ? (
                <button className="aspectrow" aria-expanded={isOpen}
                        onClick={() => setOpen(isOpen ? null : a.aspect)}>{inner}</button>
              ) : (
                <div className="aspectrow">{inner}</div>
              )}
              {cross && isOpen && (
                <div className="aspectdetail">
                  {Object.entries(a.distributions).map(([src, d]) => (
                    <div className="srcsent" key={src}>
                      <span>{SOURCE_SHORT[src] || src}</span>
                      <SentimentBar dist={d} small />
                      <span className="pct">{bucketSentiment(d)?.label}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )
        })}
        {covered.length > ASPECTS_SHOWN_DEFAULT && (
          <button className="more" onClick={() => setShowAll(v => !v)}>
            {showAll ? 'Show fewer' : `Show ${covered.length - ASPECTS_SHOWN_DEFAULT} more`}
          </button>
        )}
      </div>
      <p className="smallnote" style={{ marginTop: 12 }}>
        <Icon.info size={14} />
        <span>
          {nMissing > 0 && `${plural(nMissing, 'other feature')} didn't have enough mentions to summarise. `}
          {caveat}
        </span>
      </p>
    </section>
  )
}

// The three-tier verdict (services._verdict_for_band) plus the evidence
// numbers a reader would ask about next -- all real payload fields.
function VerdictCard({ p }) {
  if (!p.verdict) return null
  const tone = VERDICT_TONE[p.verdict] || 'gray'
  const eq = p.evidence_quality
  const ci = p.confidence_interval
  return (
    <div className="card">
      <div className="cardtitle">Recommendation</div>
      <div className="check" style={{ fontWeight: 600 }}>
        <StatusIcon tone={TONE_ICON[tone]} /><span>{p.verdict}</span>
      </div>
      {p.verdict_note && <p className="muted" style={{ fontSize: 15, marginTop: 8 }}>{p.verdict_note}</p>}
      <div className="minirows">
        {eq?.cross_source_agreement && (
          <div><span>Platforms agree</span><b>{eq.cross_source_agreement}</b></div>
        )}
        {eq?.n_relevant > 0 && (
          <div><span>Detailed, checkable reviews</span><b>{eq.n_useful_evidence} of {eq.n_relevant}</b></div>
        )}
        {ci && <div><span>Likely score range</span><b>{ci[0].toFixed(0)}–{ci[1].toFixed(0)}</b></div>}
      </div>
    </div>
  )
}

// Overall pos/neu/neg, then the same split per source -- "Amazon skews more
// positive than Reddit" is often the most telling line on the page.
function SentimentCard({ p }) {
  const s = p.sentiment
  const total = s ? s.positive + s.neutral + s.negative : 0
  if (!total) return null
  const bySrc = Object.entries(p.sentiment_by_source || {})
  return (
    <div className="card">
      <div className="cardtitle">Overall sentiment</div>
      <SentimentBar dist={s} />
      <div className="legend">
        <span><span className="dot pos" /><b>{pct(s.positive)}%</b> positive</span>
        <span><span className="dot neu" /><b>{pct(s.neutral)}%</b> neutral</span>
        <span><span className="dot neg" /><b>{pct(s.negative)}%</b> negative</span>
      </div>
      {bySrc.length > 1 && (
        <div style={{ marginTop: 20 }}>
          <div className="rowsub" style={{ marginBottom: 10 }}>Positive share by source</div>
          {bySrc.map(([src, d]) => (
            <div className="srcsent" key={src}>
              <span>{SOURCE_SHORT[src] || src}</span>
              <SentimentBar dist={d} small />
              <span className="pct">{pct(d.positive)}%</span>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

// No score: say why, then what the reader can still do. The scored products
// listed are only ones this browser already checked (GET /api/session/recent
// leaves refused ones out), never "similar products" this app can't find.
function Refused({ p, onTab, onPick }) {
  const navigate = useNavigate()
  const [scored, setScored] = useState(null)
  useEffect(() => {
    let ok = true
    fetch(`/api/session/recent?exclude=${encodeURIComponent(p.product_id)}`)
      .then(r => r.json()).then(d => ok && setScored(d.products || []))
      .catch(() => ok && setScored([]))
    return () => { ok = false }
  }, [p.product_id])
  const names = platformNames(p.per_source_raw)
  const next = [
    ['Specs', 'See the product specs', 'From the listing and spec sites, not from reviews.'],
    ['Research', 'Read expert and YouTube reviews', 'What reviewers who tested it said, even with few buyer reviews.'],
    ['Ask', 'Ask a question', 'Answers from the reviews that were found and the spec sheet.'],
  ]
  return (
    <div className="vstack">
      <section className="card lg fadein">
        <div className="verdict"><span className="dot tone-gray" />Not enough reviews to score</div>
        {p.refusal_reason && <p className="blurb">{sentence(p.refusal_reason)}</p>}
        {p.n_total > 0 && (
          <p className="muted" style={{ marginTop: 8, fontSize: 15 }}>
            Found {plural(p.n_total, 'review')}{names.length > 0 && ` on ${names.join(', ')}`}
            {p.n_credible != null && `, ${p.n_credible} credible`}.
          </p>
        )}
        <p className="smallnote" style={{ marginTop: 16 }}>
          <Icon.info size={14} />
          Truthified declines to score rather than guess when there's too little
          credible evidence. That's deliberate, not an error.
        </p>
      </section>

      <section>
        <div className="sechead"><h2>What you can still do</h2></div>
        <div className="list">
          {next.map(([tab, label, sub]) => (
            <button className="row" key={tab} onClick={() => onTab(tab)}>
              <span className="grow">
                <span className="rowtitle">{label}</span>
                <span className="rowsub">{sub}</span>
              </span>
              <Icon.chevronRight size={16} className="faint" />
            </button>
          ))}
          <button className="row" onClick={() => navigate('/')}>
            <span className="grow">
              <span className="rowtitle">Try the exact model</span>
              <span className="rowsub">A full model name or the product's own link often finds more reviews.</span>
            </span>
            <Icon.chevronRight size={16} className="faint" />
          </button>
        </div>
      </section>

      {scored?.length > 0 && (
        <section>
          <div className="sechead"><h2>Scored products you've checked</h2><span className="aside">This session only</span></div>
          <div className="list">
            {scored.slice(0, 5).map(it => (
              <button className="row" key={it.product_id} onClick={() => onPick(it.product_id, it.title, it.asin)}>
                <span className={`scorechip ${VERDICT_TONE[it.verdict] || 'gray'}`}>{Math.round(it.trust_score)}</span>
                <span className="grow"><span className="rowtitle clamp1">{it.title}</span></span>
                <Icon.chevronRight size={16} className="faint" />
              </button>
            ))}
          </div>
        </section>
      )}
    </div>
  )
}

// --------------------------------------------------------------------- ask

// The RAG chat. Answers are grounded in cited evidence that passed the
// authenticity filter; when that abstains, routers/chat.py adds the matched
// Amazon.in listing's own spec line (amazon_spec_answer) and a clearly
// labelled general-knowledge estimate (spec_answer), and those become the
// answer -- with the reason said once, quietly, underneath.
function Ask({ productId, title, pendingQuestion, onConsumed }) {
  const [msgs, setMsgs] = useState([])
  const [q, setQ] = useState('')
  const [busy, setBusy] = useState(false)
  const end = useRef(null)
  const lastPending = useRef(null)
  const reduced = useReducedMotion()

  useEffect(() => {
    if (msgs.length) end.current?.scrollIntoView({ behavior: reduced ? 'auto' : 'smooth', block: 'end' })
  }, [msgs, busy, reduced])

  // A question typed on Overview. The ref guard stops StrictMode's
  // double-run from sending it twice.
  useEffect(() => {
    if (!pendingQuestion) { lastPending.current = null; return }
    if (lastPending.current === pendingQuestion) return
    lastPending.current = pendingQuestion
    send(pendingQuestion)
    onConsumed?.()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pendingQuestion])

  async function send(text) {
    const question = (text ?? q).trim()
    if (!question || busy) return
    // The conversation so far, oldest first, WITHOUT the new message --
    // src/rag/chat.py uses it for follow-ups ("what about the battery?")
    // and caps it again server-side.
    const history = msgs.filter(m => !m.failed)
      .map(m => ({ role: m.me ? 'user' : 'assistant', text: m.me ? m.text : (m.answer || '') }))
      .filter(h => h.text)
      .slice(-12)
    setMsgs(m => [...m, { me: true, text: question }])
    setQ(''); setBusy(true)
    try {
      const r = await fetch(`/api/product/${productId}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title, message: question, history, asin: pickedAsin() }),
      })
      if (!r.ok) throw new Error(`HTTP ${r.status}`)
      const reply = await r.json()
      setMsgs(m => [...m, { me: false, ...reply }])
    } catch {
      setMsgs(m => [...m, { me: false, failed: true }])
    }
    setBusy(false)
  }

  const initial = reduced ? { opacity: 0 } : { opacity: 0, y: 8 }

  return (
    <div className="narrowcol">
      {msgs.length === 0 && (
        <div className="askempty">
          <h2>Ask anything about this product</h2>
          <p>
            Specs come from the Amazon.in listing, or GSMArena and a web
            search when Amazon has none. Experiences come from reviews that
            passed our checks. If none of these cover it, the answer says
            it's using general knowledge.
          </p>
          <div className="chips">
            {SUGGESTIONS.map(s => <button className="chip" key={s} onClick={() => send(s)}>{s}</button>)}
          </div>
        </div>
      )}

      <div className="chat" aria-live="polite">
        {msgs.map((m, i) => (
          <motion.div key={i} className={`bubble ${m.me ? 'me' : 'ai'}`}
                      initial={initial} animate={{ opacity: 1, y: 0 }}
                      transition={reduced ? { duration: 0.2 } : BUBBLE_SPRING}>
            {m.me ? m.text : (
              <ChatAnswer m={m} isLast={i === msgs.length - 1 && !busy} onFollowUp={send} />
            )}
          </motion.div>
        ))}
        {busy && <div className="bubble ai typing" aria-label="Thinking"><span /><span /><span /></div>}
        <div ref={end} />
      </div>

      <form className="composer" onSubmit={e => { e.preventDefault(); send() }}>
        <div className="askfield">
          <input value={q} onChange={e => setQ(e.target.value)}
                 placeholder="Ask about these reviews…" aria-label="Question" />
          <button className="sendbtn" type="submit" disabled={busy || !q.trim()} aria-label="Send">
            <Icon.arrowUp size={16} strokeWidth={2.5} />
          </button>
        </div>
        <p className="smallnote center" style={{ marginTop: 10 }}>
          Specs are the listing's own claims; experiences are what reviewers said.
        </p>
      </form>
    </div>
  )
}

// "[S3]" / "[R1]" citation tags in the reply, as small pills -- S for a line
// of the Amazon.in listing, R for a review. The numbers match the `ref` on
// each source listed under the answer.
function CitedText({ text }) {
  const parts = (text || '').split(/(\[[SR]\d+\])/g)
  return (
    <>
      {parts.map((part, i) => {
        const c = /^\[([SR])(\d+)\]$/.exec(part)
        if (!c) return <span key={i}>{part}</span>
        return <span key={i} className={`cite ${c[1] === 'S' ? 'spec' : 'rev'}`}>{c[1]}{c[2]}</span>
      })}
    </>
  )
}

// One chatbot reply (POST .../chat, src/rag/chat.py): prose with inline
// citations, optional points, the listing lines and review excerpts it
// cited, a flag whenever any of it is general knowledge rather than this
// product's listing or reviews, and follow-up suggestions on the latest reply.
function ChatAnswer({ m, isLast, onFollowUp }) {
  const [showSrc, setShowSrc] = useState(false)
  if (m.failed) {
    return <span className="muted">Couldn't reach the assistant. Check the connection and try again.</span>
  }
  const specs = m.specs || []
  const passages = m.passages || []

  return (
    <>
      <div><CitedText text={m.answer} /></div>
      {m.points?.length > 0 && (
        <ul className="findings">{m.points.map((pt, j) => <li key={j}><CitedText text={pt} /></li>)}</ul>
      )}
      {m.general_knowledge && (
        <p className="gkflag">
          <Icon.info size={13} />
          Partly general knowledge, not this listing or its reviews. Confirm before relying on it.
        </p>
      )}
      {(specs.length > 0 || passages.length > 0) && (
        <div className="meta">
          {specs.length > 0 && <span className="srcchip spec">{m.spec_label || 'Amazon.in listing'}</span>}
          {passages.length > 0 && (
            <span className="srcchip rev" title={m.coverage_reason || undefined}>
              {plural(passages.length, 'review')}
            </span>
          )}
          <button className="textlink sm" onClick={() => setShowSrc(v => !v)}>
            {showSrc ? 'Hide sources' : 'Show sources'}
          </button>
        </div>
      )}
      {showSrc && (
        <div className="passages">
          {specs.map(s => (
            <div className="passage" key={`s${s.ref}`}>
              <div className="pm">
                <span><span className="cite spec">S{s.ref}</span> {s.source ? `${s.source} · ` : ''}{s.group}</span>
              </div>
              {s.label && <strong>{s.label}: </strong>}{s.value}
            </div>
          ))}
          {passages.map(ps => (
            <div className="passage" key={`r${ps.ref}`}>
              <div className="pm">
                <span>
                  <span className="cite rev">R{ps.ref}</span> {SOURCE_DISPLAY[ps.source] || ps.source}
                  {ps.timestamp ? ` · ${ps.timestamp.slice(0, 10)}` : ''}
                </span>
                {ps.unit_id?.startsWith('http') && (
                  <a className="textlink sm" href={ps.unit_id} target="_blank" rel="noreferrer">Open</a>
                )}
              </div>
              {ps.text}
            </div>
          ))}
        </div>
      )}
      {isLast && m.follow_ups?.length > 0 && (
        <div className="followups">
          {m.follow_ups.map(f => <button className="chip" key={f} onClick={() => onFollowUp(f)}>{f}</button>)}
        </div>
      )}
    </>
  )
}

// ------------------------------------------------------------------- specs

// Full product specs, independent of Ask's evidence-only contract: live
// from the matched Amazon.in listing's own spec table (routers/details.py ->
// services._product_specs) when one exists, a clearly labelled
// general-knowledge sheet otherwise. First three sections, then "Show all".
function Specs({ productId, title }) {
  const [d, setD] = useState(null)
  const [err, setErr] = useState(null)
  const [all, setAll] = useState(false)
  const [allAbout, setAllAbout] = useState(false)

  useEffect(() => {
    let cancelled = false
    setD(null); setErr(null)
    fetch(`/api/product/${productId}/details?title=${encodeURIComponent(title)}${asinQs()}`)
      .then(r => r.json())
      .then(data => { if (!cancelled) setD(data) })
      .catch(() => { if (!cancelled) setErr("Couldn't load the specs. Try again in a moment.") })
    return () => { cancelled = true }
  }, [productId, title])

  if (err) return <div className="card narrowcol"><p className="muted" style={{ fontSize: 15 }}>{err}</p></div>
  if (!d) {
    return (
      <div className="narrowcol">
        <div className="list">
          <div className="row"><span className="spin" /><span className="grow" style={{ fontSize: 15 }}>Looking up specs…</span></div>
        </div>
        <p className="smallnote" style={{ marginTop: 12 }}>The first look at a product can take up to a minute.</p>
      </div>
    )
  }
  if (!d.available) {
    return (
      <div className="card narrowcol">
        <p className="muted" style={{ fontSize: 15 }}>
          No specs available for this product{d.reason ? `: ${d.reason}` : '.'}
        </p>
      </div>
    )
  }

  const live = d.source === 'amazon_live'
  // src/collect/web_specs.py: GSMArena's key specs for a phone, and/or the
  // best spec page a web search found -- only when Amazon.in had no table.
  const fromWeb = d.source === 'gsmarena' || d.source === 'web_search'
  const webSources = fromWeb ? (d.sources || []) : []
  const groups = all ? d.groups : d.groups.slice(0, 3)
  const about = d.about || []

  return (
    <div className="narrowcol">
      <span className={`pill ${live ? 'green' : fromWeb ? 'blue' : 'orange'}`}>
        <span className="dot" />
        {live ? 'From the Amazon.in listing'
          : fromWeb ? `Found by web search · ${webSources.map(s => s.name).join(' · ')}`
          : 'AI estimate, not from a live listing'}
      </span>

      {about.length > 0 && (
        <>
          <div className="groupname">About this item</div>
          <div className="list">
            {(allAbout ? about : about.slice(0, 3)).map((b, i) => <div className="aboutrow" key={i}>{b}</div>)}
            {about.length > 3 && (
              <button className="more" onClick={() => setAllAbout(v => !v)}>
                {allAbout ? 'Show less' : `Show ${about.length - 3} more`}
              </button>
            )}
          </div>
        </>
      )}

      {groups.map((g, i) => (
        <div key={`${g.name}-${i}`}>
          <div className="groupname">
            {g.name}
            {g.source?.url && (
              <a className="groupsrc" href={g.source.url} target="_blank" rel="noreferrer">{g.source.name}</a>
            )}
          </div>
          <div className="list">
            {g.items.map((it, j) => (
              <div className="kv" key={j}>
                {it.label
                  ? <><div className="k">{it.label}</div><div className="v">{it.value}</div></>
                  : <div className="v" style={{ gridColumn: '1 / -1' }}>{it.value}</div>}
              </div>
            ))}
          </div>
        </div>
      ))}

      {d.groups.length > 3 && (
        <div className="btnrow" style={{ marginTop: 20 }}>
          <button className="btn btn-gray sm" onClick={() => setAll(v => !v)}>
            {all ? 'Show fewer' : `Show all ${d.groups.length} sections`}
          </button>
        </div>
      )}

      {fromWeb && (
        <p className="smallnote" style={{ marginTop: 16 }}>
          <Icon.info size={14} />
          <span>
            Amazon.in had no spec table for this product, so these come from public web pages
            {webSources.some(s => s.name === 'GSMArena') ? ', GSMArena through its search listing, plus the best spec page found' : ''}.
            Details can differ by region or variant.
          </span>
        </p>
      )}
      {!live && !fromWeb && (
        <p className="smallnote" style={{ marginTop: 16 }}>
          <Icon.info size={14} /> Not verified against a live listing or the manufacturer. Confirm before relying on it.
        </p>
      )}
    </div>
  )
}

// ---------------------------------------------------------------- evidence

function meterColor(f) {
  if (!f.available) return 'var(--label-3)'
  if (f.value >= 0.65) return 'var(--green)'
  if (f.value < 0.45) return 'var(--orange)'
  return 'var(--blue)'
}

function FactorRow({ f, sel, onClick }) {
  const v = f.available ? f.value : 0
  return (
    <button className={`factor ${sel ? 'sel' : ''}`} onClick={onClick} disabled={!f.available}
            aria-pressed={f.available ? !!sel : undefined}>
      <div>
        <div className="fn">{f.name}</div>
        <div className="fm">{f.available ? f.meaning : 'Not enough data to work this out here'}</div>
      </div>
      <div className="meter"><i style={{ width: `${v * 100}%`, background: meterColor(f) }} /></div>
      <div className="fv">{f.available ? Math.round(v * 100) : 'n/a'}</div>
    </button>
  )
}

// pos/neu/neg -> one word. Collapsing to a number is exactly what would turn
// "62% of mentions were positive" into something that reads as a rating.
function bucketSentiment(dist) {
  if (!dist) return null
  const pos = dist.positive ?? 0, neg = dist.negative ?? 0
  if (pos >= 0.55 && neg < 0.20) return { label: 'Positive', tone: 'ok' }
  if (neg >= 0.40 && neg > pos) return { label: 'Negative', tone: 'no' }
  return { label: 'Mixed', tone: 'warn' }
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

// ---------------------------------------------------------------- freshness
// Reads services._collection_freshness, which fails soft to available:false
// when the collection-status table is unreachable. Rendering nothing in that
// case is the point: a dashboard that printed "collected just now" because it
// could not reach the table would be inventing the one fact this line exists
// to report.
function fmtAge(s) {
  if (s < 90) return 'just now'
  const m = Math.round(s / 60)
  if (m < 90) return `${m}m ago`
  const h = Math.round(m / 60)
  return h < 36 ? `${h}h ago` : `${Math.round(h / 24)}d ago`
}

function Freshness({ f }) {
  const [open, setOpen] = useState(false)
  if (!f?.available || !f.sources?.length) return null
  const newest = Math.min(...f.sources.map(s => s.age_s))
  return (
    <div className="fresh">
      <button className="freshline" onClick={() => setOpen(v => !v)} aria-expanded={open}>
        <span className="freshdot" />
        Evidence collected {fmtAge(newest)}
        <Icon.chevronRight size={13} className="faint"
                           style={{ transform: open ? 'rotate(90deg)' : 'none', transition: 'transform .2s' }} />
      </button>
      {open && (
        <div className="freshdetail">
          {f.sources.map(s => (
            <div key={s.source}>
              <span>{SOURCE_ROW_NAME[s.source] || s.source}</span>
              <span className="trail">{fmtAge(s.age_s)}</span>
            </div>
          ))}
          <p className="smallnote" style={{ marginTop: 8 }}>
            <Icon.info size={13} />
            <span>Re-collected when older than {Math.round(f.ttl_s / 3600)}h.</span>
          </p>
        </div>
      )}
    </div>
  )
}

// ------------------------------------------------------------ contradictions
// Sources that disagree about ONE aspect -- the cross-platform comparison
// per_aspect_divergence already computes and ships, currently rendered only
// as a collapsed bar.
//
// RANKED BY THE FACTOR'S OWN `agreement`, NOT BY A SPREAD INVENTED HERE.
// That number comes out of the same exp(-d_JS/D0) decay f4 itself uses, so
// "strong disagreement" on this panel means the same distance the factor was
// calibrated against (constants.D0). A max-minus-min spread computed on this
// side would be a second, uncalibrated disagreement metric that could rank
// aspects differently from the factor reporting on the same evidence.
const CONTRADICTION_MAX_AGREEMENT = 0.66  // f4's own "mild disagreement" edge

function Contradictions({ aspects, onAsk }) {
  const rows = (aspects || [])
    .filter(a => a.mode === 'cross_platform' && a.agreement != null
                 && a.agreement < CONTRADICTION_MAX_AGREEMENT)
    .sort((a, b) => a.agreement - b.agreement)
    .slice(0, 3)
  if (!rows.length) return null

  return (
    <section>
      <div className="sechead">
        <h2>Where the sources disagree</h2>
        <span className="aside">Same feature, different platforms</span>
      </div>
      <div className="list">
        {rows.map(a => {
          const srcs = Object.entries(a.distributions)
          return (
            <div className="conrow" key={a.aspect}>
              <div className="conhead">
                <span className="grow rowtitle">{a.label}</span>
                <span className="badge warn">{pct(a.agreement)}% agreement</span>
              </div>
              <div className="consrcs">
                {srcs.map(([src, d]) => (
                  <div className="consrc" key={src}>
                    <span className="consrcname">{SOURCE_SHORT[src] || src}</span>
                    <SentimentBar dist={d} small />
                    <span className="pct">{pct(d.positive)}% positive</span>
                  </div>
                ))}
              </div>
              {onAsk && (
                <button className="textlink" style={{ marginTop: 10 }}
                        onClick={() => onAsk(`Why do reviews disagree about ${a.label.toLowerCase()}?`)}>
                  Why might these differ? <Icon.chevronRight size={13} />
                </button>
              )}
            </div>
          )
        })}
      </div>
      <p className="smallnote" style={{ marginTop: 12 }}>
        <Icon.info size={14} />
        <span>
          Ranked by the same agreement measure the Cross-Platform Agreement
          factor uses. A disagreement is a fact about the evidence, not proof
          either side is wrong.
        </span>
      </p>
    </section>
  )
}

// -------------------------------------------------------------- conflict map
function ConflictMap({ p }) {
  const byTotal = p.sentiment_by_source || {}
  const srcs = Object.keys(byTotal)
  if (srcs.length < 2) return null
  const f4 = p.factors?.find(f => f.key === 'f4')
  // Only a real agreement LEVEL becomes a label. _agreement_label returns
  // the string "Not available" when f4 abstained, and pasting that into
  // "<label> agreement" produced "Not available agreement" -- the caveat
  // below already says it properly, in a sentence.
  const label = f4?.available ? p.evidence_quality?.cross_source_agreement : null

  return (
    <section>
      <div className="sechead">
        <h2>How the platforms compare</h2>
        {label && <span className="aside">{label} agreement</span>}
      </div>
      <div className="list">
        {srcs.map(s => {
          const d = byTotal[s]
          return (
            <div className="row" key={s}>
              <span className="rowtitle" style={{ minWidth: 92 }}>{SOURCE_SHORT[s] || s}</span>
              <span className="sentwrap grow"><SentimentBar dist={d} /></span>
              <span className="trail">{pct(d.positive)}% positive</span>
            </div>
          )
        })}
      </div>
      <p className="smallnote" style={{ marginTop: 12 }}>
        <Icon.info size={14} />
        <span>
          {f4?.available
            ? `Cross-Platform Agreement scored ${f4.value.toFixed(2)}. `
            : 'Cross-Platform Agreement could not be worked out here. '}
          Each platform is measured on its own units; a marketplace and an open
          forum select for different reviewers, which is what this compares.
        </span>
      </p>
    </section>
  )
}

// ------------------------------------------------------------------ timeline
// SMALL MULTIPLES, ONE ROW PER SOURCE -- never one pooled series, and that
// is a correctness decision rather than a layout preference. f5 is computed
// per source precisely because pooling manufactures the burst it exists to
// detect: diagnose_f5 measured pooled burstiness at 0.581 against 0.319
// (Amazon alone) and 0.396 (YouTube alone). A stacked total here would hand
// a reader the same artefact visually, one layer above where it was removed.
//
// One hue, not a categorical palette: each row IS one series and its own
// label names it, so colour carries no identity and there is no adjacent-pair
// legibility risk to validate.
function Timeline({ t }) {
  const [hover, setHover] = useState(null)
  if (!t?.available || !t.buckets?.length) return null

  const sources = [...new Set(t.buckets.flatMap(b => Object.keys(b.per_source)))].sort()
  const peak = Math.max(...t.buckets.flatMap(
    b => sources.map(s => b.per_source[s] || 0)))
  const shown = hover != null ? t.buckets[hover] : null

  return (
    <section>
      <div className="sechead">
        <h2>When the evidence arrived</h2>
        <span className="aside">{t.bucket === 'quarter' ? 'By quarter' : t.bucket === 'month' ? 'By month' : 'By week'}</span>
      </div>

      <div className="card tlcard">
        <div className="tlcaption">
          {shown ? (
            <>
              <b>{shown.start}</b> · {plural(shown.total, 'review')}
              {sources.map(s => shown.per_source[s]
                ? <span key={s} className="tlchip">{SOURCE_SHORT[s] || s} {shown.per_source[s]}</span>
                : null)}
            </>
          ) : (
            <span className="faint">Hover a bar for the exact counts.</span>
          )}
        </div>

        {sources.map(s => (
          <div className="tlrow" key={s}>
            <span className="tlname">{SOURCE_SHORT[s] || s}</span>
            <div className="tlbars" role="img"
                 aria-label={`${SOURCE_SHORT[s] || s} review arrival over ${plural(t.buckets.length, 'period')}`}>
              {t.buckets.map((b, i) => {
                const n = b.per_source[s] || 0
                return (
                  <i key={i}
                     className={hover === i ? 'on' : undefined}
                     style={{ height: n ? `${Math.max(8, (n / peak) * 100)}%` : '2px',
                              opacity: n ? 1 : 0.25 }}
                     onMouseEnter={() => setHover(i)}
                     onMouseLeave={() => setHover(null)} />
                )
              })}
            </div>
          </div>
        ))}

        <div className="tlaxis">
          <span>{t.buckets[0].start}</span>
          <span>{t.buckets[t.buckets.length - 1].start}</span>
        </div>
      </div>

      <p className="smallnote" style={{ marginTop: 12 }}>
        <Icon.info size={14} />
        <span>
          Each platform is drawn on its own row rather than stacked into one
          curve: they don’t cover the same window, and combining them makes a
          gap in the middle look like a burst.
        </span>
      </p>
    </section>
  )
}

// --------------------------------------------------------------------- burst
// The two statistics f5 is built from, per source. Every number is computed
// by factors.py and passed through -- see services._burst_breakdown on why
// none of this arithmetic is restated on either side.
function BurstPanel({ b }) {
  const rows = (b?.per_source || []).filter(r => r.n > 0)
  if (!rows.length) return null
  const measured = rows.filter(r => r.measured)
  if (!measured.length) return null

  return (
    <section>
      <div className="sechead">
        <h2>Did reviews arrive in bursts?</h2>
        <span className="aside">Busiest {b.window_days}-day window</span>
      </div>
      <div className="list">
        {rows.map(r => (
          <div className="row" key={r.source}>
            <span className="grow rowtitle">{SOURCE_SHORT[r.source] || r.source}</span>
            {r.measured ? (
              <span className="trail">
                {r.spike_excess != null
                  ? `${r.spike_excess.toFixed(1)}× a uniform week`
                  : 'span shorter than the window'}
              </span>
            ) : (
              <span className="trail faint">
                under {b.min_units} reviews, not measured
              </span>
            )}
          </div>
        ))}
      </div>
      <p className="smallnote" style={{ marginTop: 12 }}>
        <Icon.info size={14} />
        <span>
          1.0× is exactly as concentrated as chance predicts. Concentrated
          arrival is not proof of a campaign: launches and sales are real,
          and bunch reviews on their own.
        </span>
      </p>
    </section>
  )
}

// Sponsorship transparency -- the TWO signals f3 collapses into one share,
// kept apart (src/api/services._sponsorship_transparency). `declared` is
// YouTube's creator-ticked paid-promotion flag; `spoken` is what the creator
// actually said, carried with a quote and a timestamp so every claim here
// deep-links to the second it was said.
//
// Rates arrive already gated by the backend at f3's own F3_SRC_MIN, and
// `matrix` is null below it. Nothing is re-derived here: a share computed on
// this side could report a number the factor itself declined to make.
const SPON_KIND = {
  declared_only: { label: 'Never said out loud', tone: 'warn' },
  spoken_only: { label: "YouTube's flag missed this", tone: 'blue' },
  both: { label: 'Disclosed both ways', tone: 'ok' },
}

function SponsorshipItem({ it }) {
  const kind = SPON_KIND[it.kind] || {}
  return (
    <div className="sponrow">
      <div className="sponhead">
        <span className="grow rowtitle">{it.title || 'Untitled video'}</span>
        <span className={`badge ${kind.tone || ''}`}>{kind.label}</span>
      </div>
      {it.channel && <div className="sponmeta">{it.channel}</div>}
      {it.spoken?.quote && (
        <blockquote className="sponquote">
          “{it.spoken.quote}”
          {it.quote_url && (
            <a href={it.quote_url} target="_blank" rel="noreferrer">
              {fmtStart(it.spoken.start)} <Icon.external size={12} />
            </a>
          )}
        </blockquote>
      )}
      {it.kind === 'declared_only' && (
        <div className="sponmeta">
          Ticked YouTube’s paid-promotion box. Nothing is said in the video.
        </div>
      )}
      <a className="sponlink" href={it.url} target="_blank" rel="noreferrer">
        Open video <Icon.external size={12} />
      </a>
    </div>
  )
}

function fmtStart(s) {
  if (s == null) return ''
  const m = Math.floor(s / 60), sec = Math.floor(s % 60)
  return `${m}:${String(sec).padStart(2, '0')}`
}

function SponsorshipSection({ s }) {
  if (!s || s.status === 'no_youtube') return null
  const gated = s.status === 'ok'
  const items = s.items || []
  // Below the gate with nothing individually checkable to show, there is no
  // honest claim left to make -- not even "none found".
  if (!gated && items.length === 0) return null

  const m = s.matrix
  const none = gated && !s.videos_declared && !s.videos_spoken

  return (
    <section>
      <div className="sechead">
        <h2>Who paid for these reviews</h2>
        <span className="aside">YouTube’s flag vs. what creators said</span>
      </div>

      {none ? (
        <div className="list">
          <div className="row">
            <StatusIcon tone="ok" />
            <span className="grow">
              No declared sponsorship across {plural(s.videos_total, 'video')}.
            </span>
          </div>
        </div>
      ) : (
        <>
          {gated && (
            <p className="sponlede">
              <b>{s.videos_declared} of {plural(s.videos_total, 'YouTube review')}</b>
              {' '}{s.videos_declared === 1 ? 'was a paid placement' : 'were paid placements'}.
              {m.declared_only > 0 && (
                <> {m.declared_only === 1 ? 'One' : m.declared_only} never
                {' '}{m.declared_only === 1 ? 'says' : 'say'} so out loud.</>
              )}
              {m.spoken_only > 0 && (
                <> {m.spoken_only === 1 ? 'One' : m.spoken_only} disclosed on camera
                {' '}without ticking the box. YouTube’s own flag misses
                {' '}{m.spoken_only === 1 ? 'it' : 'them'}.</>
              )}
            </p>
          )}
          <div className="list">
            {items.map(it => <SponsorshipItem key={it.video_id} it={it} />)}
          </div>
          {gated && s.comments_under_sponsored > 0 && (
            <p className="smallnote" style={{ marginTop: 12 }}>
              <Icon.info size={14} />
              <span>
                {s.comments_under_sponsored} of the {s.comments_total} YouTube
                {' '}comments we read sit under a sponsored video.
              </span>
            </p>
          )}
        </>
      )}

      <p className="smallnote" style={{ marginTop: 12 }}>
        <Icon.info size={14} />
        <span>
          {!gated && (
            <>Too few videos carried a paid-promotion flag to report a rate,
            {' '}so only individually checkable cases are listed. </>
          )}
          A creator who takes money and ticks nothing is invisible to this
          check. “No declared sponsorship” never means “no sponsorship”.
        </span>
      </p>
    </section>
  )
}

function Evidence({ p, productId, title, factor, setFactor }) {
  const reviewsRef = useRef(null)
  const shown = availableFactors(p)
  const gone = p.factors.filter(f => !f.available)
  const ci = p.confidence_interval
  const factorName = factor ? p.factors.find(f => f.key === factor)?.name : null

  function pick(key) {
    const next = key === factor ? null : key
    setFactor(next)
    if (next) requestAnimationFrame(() => reviewsRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }))
  }

  const notes = []
  if (ci) notes.push(`Likely range ${ci[0].toFixed(0)}–${ci[1].toFixed(0)}.`)
  if (p.single_source) notes.push('Only one source had enough reviews, so that range is wider than it could be.')
  if (gone.length) notes.push(`${plural(gone.length, 'factor')} couldn't be worked out here, so the others were reweighted.`)

  const setAside = p.n_credible != null ? Math.max(0, p.n_total - p.n_credible) : null
  const reasons = [
    [p.n_excluded_fabrication, 'looked fabricated'],
    [p.n_excluded_promotion, 'promotional'],
    [p.n_excluded_irrelevant, 'off-topic'],
  ].filter(([n]) => n > 0)
  const sources = Object.keys({ ...p.per_source_raw, ...p.per_source })

  return (
    <div className="vstack">
      <section>
        <div className="sechead"><h2>How the score was worked out</h2><span className="aside">Select a factor to see its reviews</span></div>
        <div className="list">
          {shown.map(f => <FactorRow key={f.key} f={f} sel={factor === f.key} onClick={() => pick(f.key)} />)}
          {gone.map(f => <FactorRow key={f.key} f={f} />)}
        </div>
        {notes.length > 0 && (
          <p className="smallnote" style={{ marginTop: 12 }}><Icon.info size={14} /><span>{notes.join(' ')}</span></p>
        )}
      </section>

      {sources.length > 0 && (
        <section>
          <div className="sechead">
            <h2>Where the reviews came from</h2>
            {setAside != null && <span className="aside">{p.n_credible} used, {setAside} set aside</span>}
          </div>
          <div className="list">
            {sources.map(s => (
              <div className="row" key={s}>
                <span className="grow rowtitle">{SOURCE_ROW_NAME[s] || s}</span>
                <span className="trail">{p.per_source?.[s] ?? 0} of {p.per_source_raw?.[s] ?? 0} used</span>
              </div>
            ))}
          </div>
          {reasons.length > 0 && (
            <p className="smallnote" style={{ marginTop: 12 }}>
              <Icon.info size={14} />
              <span>Set aside: {reasons.map(([n, l]) => `${n} ${l}`).join(' · ')}.</span>
            </p>
          )}
        </section>
      )}

      <ConflictMap p={p} />

      <Timeline t={p.timeline} />

      <BurstPanel b={p.burst} />

      <SponsorshipSection s={p.sponsorship} />

      <YouTubeVideos productId={productId} title={title} />

      <div ref={reviewsRef} style={{ scrollMarginTop: 120 }}>
        <ReviewList productId={productId} title={title} factor={factor} factorName={factorName}
                    onClearFactor={() => setFactor(null)} />
      </div>
    </div>
  )
}

// FR36: the evidence behind a number. `factor` selects the units THAT factor
// consumed (routers/collection.py product_units), not always the whole set.
function ReviewList({ productId, title, factor, factorName, onClearFactor }) {
  const [d, setD] = useState(null)
  const [src, setSrc] = useState('all')
  const [n, setN] = useState(8)
  const [showSetAside, setShowSetAside] = useState(false)

  useEffect(() => {
    let ok = true
    setD(null); setN(8)
    fetch(`/api/product/${productId}/units` +
      `?title=${encodeURIComponent(title)}&factor=${factor || ''}&limit=100${asinQs()}`)
      .then(r => r.json()).then(x => ok && setD(x))
      .catch(() => ok && setD({ units: [], n_matching: 0, n_returned: 0, failed: true }))
    return () => { ok = false }
  }, [productId, title, factor])

  // Reviews that fed the score come first; the ones set aside (off-topic,
  // promotional, likely fabricated) stay one tap away rather than leading
  // the list -- they're the audit trail, not the evidence.
  const all = d?.units || []
  const nSetAside = all.filter(u => !u.in_credible_subset).length
  const pool = showSetAside
    ? [...all].sort((a, b) => Number(b.in_credible_subset) - Number(a.in_credible_subset))
    : all.filter(u => u.in_credible_subset)
  const platforms = [...new Set(pool.map(u => SOURCE_DISPLAY[u.source] || u.source))]
  const active = platforms.includes(src) ? src : 'all'
  const units = active === 'all' ? pool : pool.filter(u => (SOURCE_DISPLAY[u.source] || u.source) === active)

  return (
    <section>
      <div className="sechead">
        <h2>Reviews</h2>
        {d && !d.failed && <span className="aside">{d.n_matching} {factor ? 'read by this factor' : 'collected'}</span>}
      </div>
      {(factor || platforms.length > 1 || nSetAside > 0) && (
        <div className="chips" style={{ marginBottom: 12 }}>
          {factor && (
            <button className="chip filter" onClick={onClearFactor} aria-label={`Clear filter ${factorName || factor}`}>
              {factorName || factor} <Icon.close size={12} />
            </button>
          )}
          {platforms.length > 1 && ['all', ...platforms].map(s => (
            <button key={s} className={`chip ${active === s ? 'on' : ''}`}
                    onClick={() => { setSrc(s); setN(8) }}>
              {s === 'all' ? 'All' : s}
            </button>
          ))}
          {nSetAside > 0 && (
            <button className={`chip ${showSetAside ? 'filter' : ''}`} aria-pressed={showSetAside}
                    onClick={() => { setShowSetAside(v => !v); setN(8) }}>
              {showSetAside ? 'Hide' : 'Show'} set aside ({nSetAside})
            </button>
          )}
        </div>
      )}
      <div className="list">
        {!d ? (
          <div className="row"><span className="spin" /><span className="muted" style={{ fontSize: 15 }}>Loading reviews…</span></div>
        ) : d.failed ? (
          <div className="row muted" style={{ fontSize: 15 }}>Couldn't load reviews.</div>
        ) : units.length === 0 ? (
          <div className="row muted" style={{ fontSize: 15 }}>No reviews here.</div>
        ) : units.slice(0, n).map((u, i) => <ReviewCell u={u} key={`${factor}-${active}-${i}`} />)}
        {units.length > n && (
          <button className="more" onClick={() => setN(v => v + 10)}>Show more</button>
        )}
      </div>
      {d && d.n_returned < d.n_matching && (
        <p className="smallnote" style={{ marginTop: 12 }}>Showing the first {d.n_returned} of {d.n_matching}.</p>
      )}
    </section>
  )
}

const DROP_LABEL = {
  channel_plug: 'channel plug',
  no_product_content: 'not about the product',
  sponsor_read: 'sponsor read',
}

// One piece of evidence. A creator's spoken review and a viewer's comment
// both come from YouTube, so the KIND is labelled; a transcript also carries
// its audit trail (passages used, passages dropped and why) and the
// creator's own sponsorship disclosure, linked to the moment they said it.
function ReviewCell({ u }) {
  const [open, setOpen] = useState(false)
  const [trail, setTrail] = useState(false)
  const disc = u.sponsorship_disclosure
  const kept = u.transcript_passages || []
  const dropped = u.transcript_dropped || []
  const isTranscript = kept.length > 0 || dropped.length > 0
  const long = (u.text || '').length > 320

  return (
    <div className="review">
      <div className="rm">
        <span className="rsrc">{u.evidence_kind || u.source}</span>
        {u.timestamp && <span>· {u.timestamp.slice(0, 10)}</span>}
        {u.rating ? <span aria-label={`${u.rating} stars`}>· {'★'.repeat(Math.round(u.rating))}</span> : null}
        {u.verified_purchase === true && <span className="badge ok">Verified purchase</span>}
        {u.video_sponsored === true && <span className="badge warn">Sponsored video</span>}
        {!u.in_credible_subset && <span className="badge">Set aside</span>}
      </div>

      <p className={`rt ${long && !open ? 'clamp4' : ''}`}>{u.text}</p>

      {disc && (
        <div className="infocard guess">
          <div className="lab">The creator disclosed a paid relationship ({disc.kind})</div>
          <div>It still counts, at a lower weight: disclosed isn't the same as fake.</div>
          {disc.quote && <div style={{ marginTop: 6, fontStyle: 'italic' }}>"{disc.quote}"</div>}
          {u.source_url && (
            <a className="textlink sm" style={{ marginTop: 6 }} href={ytAt(u.source_url, disc.start)}
               target="_blank" rel="noreferrer">Hear them say it</a>
          )}
        </div>
      )}

      {(long || isTranscript || u.source_url) && (
        <div className="ractions">
          {long && <button className="textlink sm" onClick={() => setOpen(v => !v)}>{open ? 'Less' : 'More'}</button>}
          {isTranscript && (
            <button className="textlink sm" onClick={() => setTrail(v => !v)}>
              {trail ? 'Hide' : 'Show'} what was used ({kept.length} used{dropped.length ? `, ${dropped.length} skipped` : ''})
            </button>
          )}
          {u.source_url && (
            <a className="textlink sm" href={u.source_url} target="_blank" rel="noreferrer">
              Open source <Icon.external size={12} />
            </a>
          )}
        </div>
      )}

      {trail && (
        <div className="trail">
          {kept.slice(0, 8).map((ps, j) => (
            <div className="tl" key={`k${j}`}>
              <StatusIcon tone="ok" size={16} />
              <span>
                {u.source_url
                  ? <a href={ytAt(u.source_url, ps.start)} target="_blank" rel="noreferrer">{fmtTime(ps.start)}</a>
                  : <b>{fmtTime(ps.start)}</b>}
                {': '}{ps.text.length > 160 ? `${ps.text.slice(0, 160)}…` : ps.text}
              </span>
            </div>
          ))}
          {dropped.slice(0, 5).map((ps, j) => (
            <div className="tl muted" key={`d${j}`}>
              <StatusIcon tone="off" size={16} />
              <span>
                <b>{fmtTime(ps.start)}</b> ({DROP_LABEL[ps.reason] || ps.reason}){': '}
                {ps.text.length > 120 ? `${ps.text.slice(0, 120)}…` : ps.text}
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

// A video's id lives only inside `source_url` ("watch?v=<id>").
function extractVideoId(url) {
  const m = /[?&]v=([\w-]{11})/.exec(url || '')
  return m ? m[1] : null
}

// One row per distinct video -- a transcript and its comments otherwise
// cite the same source_url several times.
function groupYouTubeUnits(units) {
  const map = new Map()
  for (const u of units) {
    if (u.source !== 'youtube' && u.source !== 'youtube_transcript') continue
    const vid = extractVideoId(u.source_url)
    if (!vid) continue
    if (!map.has(vid)) {
      map.set(vid, { vid, url: `https://www.youtube.com/watch?v=${vid}`,
                     hasTranscript: false, nComments: 0, sponsored: false, disclosure: null })
    }
    const g = map.get(vid)
    if (u.source === 'youtube_transcript') {
      g.hasTranscript = true
      if (u.sponsorship_disclosure) g.disclosure = u.sponsorship_disclosure
    } else {
      g.nComments += 1
    }
    if (u.video_sponsored) g.sponsored = true
  }
  return Array.from(map.values())
}

// YouTube's public oEmbed endpoint -- title only, falls back to a plain label.
function VideoTitle({ videoId }) {
  const [t, setT] = useState(null)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    let ok = true
    const watchUrl = `https://www.youtube.com/watch?v=${videoId}`
    fetch(`https://www.youtube.com/oembed?url=${encodeURIComponent(watchUrl)}&format=json`)
      .then(r => { if (!r.ok) throw new Error('oembed failed'); return r.json() })
      .then(d => ok && setT(d.title))
      .catch(() => ok && setFailed(true))
    return () => { ok = false }
  }, [videoId])
  if (t) return <>{t}</>
  return <>{failed ? `YouTube video (${videoId})` : 'YouTube video'}</>
}

function YouTubeVideos({ productId, title }) {
  const [videos, setVideos] = useState(null)
  useEffect(() => {
    let ok = true
    setVideos(null)
    fetch(`/api/product/${productId}/units?title=${encodeURIComponent(title)}&limit=300${asinQs()}`)
      .then(r => r.json())
      .then(d => ok && setVideos(groupYouTubeUnits(d.units || [])))
      .catch(() => ok && setVideos([]))
    return () => { ok = false }
  }, [productId, title])

  if (!videos?.length) return null
  return (
    <section>
      <div className="sechead"><h2>Videos</h2><span className="aside">{plural(videos.length, 'video')} used as evidence</span></div>
      <div className="list">
        {videos.map(v => {
          const sub = [
            v.hasTranscript && 'Creator review used',
            v.nComments > 0 && `${plural(v.nComments, 'comment')} used`,
            v.sponsored && (v.disclosure ? 'Sponsored, disclosed' : 'Sponsored, not disclosed'),
          ].filter(Boolean).join(' · ')
          return (
            <a className="row" key={v.vid} href={v.url} target="_blank" rel="noreferrer">
              <span className="thumbicon"><Icon.play size={12} /></span>
              <span className="grow">
                <span className="rowtitle clamp1"><VideoTitle videoId={v.vid} /></span>
                {sub && <span className="rowsub">{sub}</span>}
              </span>
              <Icon.external size={14} className="faint" />
            </a>
          )
        })}
      </div>
    </section>
  )
}

// ---------------------------------------------------------------- research
// src/api/research.py: expert reviews (searched and quoted live by
// src/collect/expert_reviews.py -- display-only, never part of the score)
// plus the YouTube creator reviews and Reddit threads the score was built
// from, regrouped per source. Laid out like flash.co's Research tab: what
// was read, what reviewers liked/disliked, then every source with its quotes.

const RESEARCH_KINDS = [
  { key: 'expert', label: 'Expert reviews', one: 'expert review' },
  { key: 'youtube', label: 'YouTube', one: 'video' },
  { key: 'reddit', label: 'Reddit', one: 'thread' },
]
const TIER_BADGE = { HIGH: ['ok', 'Top source'], MED: ['blue', 'Trusted source'] }
const SENT_TONE = { positive: 'tone-green', negative: 'tone-red', neutral: 'tone-gray' }

function SentDot({ s }) {
  if (!s) return null
  return <span className={`dot ${SENT_TONE[s] || 'tone-gray'}`} title={`Read as ${s}`} />
}

function ResearchHighlights({ h }) {
  if (!h || (!h.liked?.length && !h.disliked?.length)) return null
  const n = h.n_reviews
  const item = (x, tone, i) => (
    <div className="rhl" key={`${tone}-${x.aspect}-${i}`}>
      <StatusIcon tone={tone} size={20} />
      <div className="grow">
        <div className="rhl-text">“{x.text}”</div>
        <div className="rhl-meta">
          {x.aspect_label && <span className="badge">{x.aspect_label}</span>}
          <span>{x.text_outlet}</span>
          {n > 1 && <span className="faint">· {x.n_outlets} of {plural(n, 'review')}</span>}
        </div>
      </div>
    </div>
  )
  return (
    <section className="card fadein">
      <div className="sechead" style={{ marginTop: 0 }}>
        <h2>What experts say</h2>
        <span className="aside">from {plural(n, 'review')}</span>
      </div>
      <div className="rhlcols">
        {h.liked?.length > 0 && (
          <div>
            <div className="hlgrouphead">Liked</div>
            {h.liked.map((x, i) => item(x, 'ok', i))}
          </div>
        )}
        {h.disliked?.length > 0 && (
          <div>
            <div className="hlgrouphead">Didn't like</div>
            {h.disliked.map((x, i) => item(x, 'warn', i))}
          </div>
        )}
      </div>
      <p className="smallnote" style={{ marginTop: 16 }}>
        <Icon.info size={14} />
        <span>
          {h.from_lists
            ? "Each point is one outlet's own words from its pros and cons list; the count is how many of the reviews raised the same feature."
            : 'None of these reviews had a pros and cons list, so these are sentences lifted from the reviews and sorted by tone.'}
        </span>
      </p>
    </section>
  )
}

function ExpertCard({ a }) {
  const [tone, tierLabel] = TIER_BADGE[a.tier] || ['', null]
  return (
    <article className="rcard">
      <div className="rcard-head">
        <span className="rcard-outlet">{a.outlet}</span>
        {tierLabel && <span className={`badge ${tone}`}>{tierLabel}</span>}
        <span className="badge">Expert review</span>
        {a.rating && (
          <span className="rcard-rating" title="The reviewer's own published rating">
            {+a.rating.value.toFixed(1)}<span>/{+a.rating.best.toFixed(0)}</span>
          </span>
        )}
      </div>
      <a className="rcard-title" href={a.url} target="_blank" rel="noreferrer">
        {a.title} <Icon.external size={13} className="faint" />
      </a>
      {a.verdict && <p className="rcard-verdict">{a.verdict}</p>}
      {(a.pros?.length > 0 || a.cons?.length > 0) && (
        <div className="rproscons">
          {a.pros?.length > 0 && (
            <ul>{a.pros.map((t, i) => <li key={i}><span className="pc plus">+</span>{t}</li>)}</ul>
          )}
          {a.cons?.length > 0 && (
            <ul>{a.cons.map((t, i) => <li key={i}><span className="pc minus">−</span>{t}</li>)}</ul>
          )}
        </div>
      )}
      {a.quotes?.length > 0 && (
        <div className="rquotes">
          {a.quotes.map((q, i) => (
            <blockquote key={i}>
              <span className="rq-aspect"><SentDot s={q.sentiment} />{q.aspect_label}</span>
              {q.text}
            </blockquote>
          ))}
        </div>
      )}
    </article>
  )
}

function YouTubeCard({ v }) {
  return (
    <article className="rcard">
      <div className="rcard-head">
        <span className="thumbicon"><Icon.play size={12} /></span>
        <span className="rcard-outlet">YouTube</span>
        {v.in_credible_subset
          ? <span className="badge ok">Used in score</span>
          : <span className="badge">Set aside by filter</span>}
        {v.sponsored && <span className="badge warn">Sponsored</span>}
      </div>
      <a className="rcard-title" href={v.url} target="_blank" rel="noreferrer">
        <VideoTitle videoId={v.video_id} /> <Icon.external size={13} className="faint" />
      </a>
      {v.quotes?.length > 0 && (
        <div className="rquotes">
          {v.quotes.map((q, i) => (
            <blockquote key={i}>
              {q.start != null && (
                <a className="rq-aspect" href={ytAt(v.url, q.start)} target="_blank" rel="noreferrer">
                  {fmtStart(q.start)}
                </a>
              )}
              {q.text}
            </blockquote>
          ))}
        </div>
      )}
    </article>
  )
}

function RedditCard({ t }) {
  return (
    <article className="rcard">
      <div className="rcard-head">
        <span className="rcard-outlet">{t.subreddit}</span>
        <span className="badge">{plural(t.n_posts, 'post')} read</span>
        {t.n_credible > 0 && <span className="badge ok">{t.n_credible} used in score</span>}
      </div>
      <a className="rcard-title" href={t.url} target="_blank" rel="noreferrer">
        {t.title || 'Reddit thread'} <Icon.external size={13} className="faint" />
      </a>
      {t.quotes?.length > 0 && (
        <div className="rquotes">
          {t.quotes.map((q, i) => (
            <blockquote key={i}>
              {q.sentiment && <span className="rq-aspect"><SentDot s={q.sentiment} />{q.sentiment}</span>}
              {q.text}
            </blockquote>
          ))}
        </div>
      )}
    </article>
  )
}

function Research({ productId, title }) {
  const [d, setD] = useState(null)
  const [err, setErr] = useState(null)
  const [kind, setKind] = useState('all')
  const [n, setN] = useState(6)

  useEffect(() => {
    let cancelled = false
    setD(null); setErr(null); setKind('all'); setN(6)
    fetch(`/api/product/${productId}/research?title=${encodeURIComponent(title)}${asinQs()}`)
      .then(r => { if (!r.ok) throw new Error(); return r.json() })
      .then(data => { if (!cancelled) setD(data) })
      .catch(() => { if (!cancelled) setErr("Couldn't load the research. Try again in a moment.") })
    return () => { cancelled = true }
  }, [productId, title])

  if (err) return <div className="card narrowcol"><p className="muted" style={{ fontSize: 15 }}>{err}</p></div>
  if (!d) {
    return (
      <div className="narrowcol">
        <div className="list">
          <div className="row"><span className="spin" /><span className="grow" style={{ fontSize: 15 }}>Finding and reading expert reviews…</span></div>
        </div>
        <p className="smallnote" style={{ marginTop: 12 }}>The first look at a product can take up to a minute.</p>
      </div>
    )
  }

  const experts = d.experts || {}
  const cards = [
    ...(experts.articles || []).map(a => ({ kind: 'expert', key: `e-${a.url}`, node: <ExpertCard a={a} /> })),
    ...(d.youtube || []).map(v => ({ kind: 'youtube', key: `y-${v.video_id}`, node: <YouTubeCard v={v} /> })),
    ...(d.reddit || []).map(t => ({ kind: 'reddit', key: `r-${t.url}`, node: <RedditCard t={t} /> })),
  ]
  const shown = kind === 'all' ? cards : cards.filter(c => c.kind === kind)
  const total = cards.length

  return (
    <div className="narrowcol">
      <section className="card fadein">
        <div className="sechead" style={{ marginTop: 0 }}>
          <h2>What we read</h2>
          <span className="aside">{plural(total, 'source')}</span>
        </div>
        <div className="rstats">
          {RESEARCH_KINDS.map(k => (
            <div className="rstat" key={k.key}>
              <b>{d.counts?.[k.key] ?? 0}</b>
              <span>{k.label}</span>
            </div>
          ))}
        </div>
        {experts.ratings?.n > 0 && (
          <p className="smallnote" style={{ marginTop: 14 }}>
            <Icon.info size={14} />
            <span>
              Expert ratings average <b>{experts.ratings.mean}/100</b> across {plural(experts.ratings.n, 'review')},
              part of the Product Score, never of Review Trust.
            </span>
          </p>
        )}
        {!experts.available && experts.reason && (
          <p className="smallnote" style={{ marginTop: 14 }}>
            <Icon.info size={14} /><span>No expert reviews shown: {experts.reason}.</span>
          </p>
        )}
      </section>

      <div style={{ marginTop: 16 }}><ResearchHighlights h={experts.highlights} /></div>

      {total > 0 && (
        <>
          <div className="sechead"><h2>Sources</h2></div>
          <div className="chips" style={{ marginBottom: 12 }}>
            {['all', ...RESEARCH_KINDS.map(k => k.key)].map(k => {
              const count = k === 'all' ? total : (d.counts?.[k] ?? 0)
              if (k !== 'all' && count === 0) return null
              const label = k === 'all' ? 'All' : RESEARCH_KINDS.find(x => x.key === k).label
              return (
                <button key={k} className={`chip ${kind === k ? 'on' : ''}`}
                        onClick={() => { setKind(k); setN(6) }}>
                  {label} ({count})
                </button>
              )
            })}
          </div>
          <div className="rcards">
            {shown.slice(0, n).map(c => <div key={c.key}>{c.node}</div>)}
          </div>
          {shown.length > n && (
            <div className="btnrow" style={{ marginTop: 16 }}>
              <button className="btn btn-gray sm" onClick={() => setN(v => v + 6)}>
                Show {Math.min(6, shown.length - n)} more
              </button>
            </div>
          )}
        </>
      )}

      <p className="smallnote" style={{ marginTop: 16 }}>
        <Icon.info size={14} /><span>{d.note}</span>
      </p>
    </div>
  )
}

// ------------------------------------------------------------- methodology
// Fixed, non-product-specific research copy mirroring real measurements on
// disk (data/eval/*.json). Every number is an external-benchmark or weak-
// label/dev-set result computed independently of the withdrawn annotation
// set -- see each entry's own wording.

const PIPELINE_STAGES = [
  { n: '01', name: 'Collect', body: 'Amazon.in, Reddit and YouTube (comments and creator transcripts), live. A source seen in the last 24 hours is served from the database instead.' },
  { n: '02', name: 'Filter', body: 'Drop units flagged as fabricated, promotional, or off-topic. Absence of a signal is kept, never treated as evidence of fakery.' },
  { n: '03', name: 'Factor', body: 'Compute six independent factors (authenticity, credibility, sponsorship, cross-platform agreement, timing, sufficiency) on what survives.' },
  { n: '04', name: 'Combine', body: 'A weighted sum becomes the score; a 2,000-iteration bootstrap gives its range. Below a floor of credible evidence, the system refuses to score.' },
]

const COMPONENT_VALIDATION = [
  {
    name: 'Sentiment classifier', status: 'Validated',
    body: 'A pre-trained transformer (cardiffnlp/twitter-roberta-base-sentiment-latest), evaluated against weak labels drawn from Amazon star ratings (3-star discarded as ambiguous) on 17,466 units: 94.0% accuracy, 94.0% macro F1. This is a weak-label check, not a human-annotated one; star ratings are a real but imperfect proxy for sentiment.',
  },
  {
    name: 'Aspect-based sentiment (ABSA)', status: 'Validated',
    body: 'An aspect-conditioned DeBERTa-v3 model reads each review once per feature it mentions. On the official SemEval-2014 laptop test set (638 aspects, an external benchmark none of the models trained on) it scores 81.8% accuracy overall and 68.0% on sentences that mix praise and complaints, against 78.4% and 51.0% for the earlier clause-level model. The gain on mixed sentences clears a paired significance test (p = 0.016); the overall gain does not (p = 0.078). If the DeBERTa weights are not installed, the earlier model is used and its own figures are shown instead.',
  },
  {
    name: 'Relevance filter', status: 'Experimental',
    body: 'Distinguishes on-topic opinions from off-topic comments (video meta-commentary, bare questions, giveaway requests). Development-set evaluation, 96 units, single labeler: precision 1.000, recall 0.559. A more sophisticated combiner (Dawid-Skene) was tried and measured worse (recall 0.017) and was not adopted. This is a development-set result, not an independently validated one.',
  },
  { name: 'Informativeness classifier', status: 'Experimental', body: null },
  {
    name: 'Fabrication / suspicion detector', status: 'Validated',
    body: 'A supervised classifier trained to detect machine-generated text scored well in-domain (94.6% accuracy) but failed a cross-domain transfer test against an independent, external deception-detection benchmark (Ott et al., n = 1,600 hotel reviews): 50.1% accuracy, ROC-AUC ≈ 0.52, indistinguishable from chance. This is a validated finding of failure, and it is why the live system uses label-free, rule-based suspicion signals (duplicate clustering, rating/sentiment mismatches, arrival bursts) instead of this classifier.',
  },
]

const SYSTEM_DESIGN_CHECKS = [
  {
    name: 'Refusal gates', status: 'Descriptive',
    body: 'The system declines to score with fewer than 20 credible units, when no single source has at least 10, or when fewer than 3 of the 6 factors are computable. Motivated by a real case: a product with 402 single-platform reviews and no other qualifying factor scored a perfect 100 with a zero-width confidence interval: a number that meant "there are a lot of reviews," not "the evidence is trustworthy."',
  },
  {
    name: 'Product matching', status: 'Descriptive',
    body: 'Two product names are matched using brand, model-tier ("Pro"/"Max"/"Ultra") and model-number rules, deliberately capping the score low when a model number disagrees ("Rockerz 450" vs. "Rockerz 510") even when everything else about the names matches. The failure mode this guards against is silently merging evidence for two different products.',
  },
  {
    name: 'Cross-platform calibration', status: 'Descriptive',
    body: 'The threshold for "platforms agree / disagree" is calibrated against real, measured baseline disagreement between platform pairs in the corpus (e.g. Amazon–YouTube baseline distance 0.094 of 84 eligible products), not an arbitrary cutoff. This is a corpus-derived calibration, not a validation against independently verified ground truth.',
  },
  {
    name: 'Chat evidence filtering', status: 'Descriptive',
    body: 'Evidence used to answer a chat question is held to a stricter authenticity threshold than evidence used to compute the score, because a fabricated quote in a generated answer is worse than one excluded from a percentage. A video-relevance filter also removed the majority of off-topic YouTube comments (roughly two-thirds, measured across the corpus) before they could be counted as evidence at all.',
  },
]

// Mirrors constants.LAMBDA's rubric table -- argued judgements, not measurements.
const SOURCE_WEIGHTS = [
  { src: 'Reddit discussion', w: 1.000, why: 'Pseudonymous but heavily traceable; least commercial incentive.' },
  { src: 'Creator review, no sponsorship', w: 0.906, why: 'On camera, under their own name, with a public history of past reviews.' },
  { src: 'Creator review, sponsorship disclosed', w: 0.719, why: 'Same visibility, but the review is commercially compensated.' },
  { src: 'Viewer comment (YouTube)', w: 0.563, why: 'Real experience, but anonymous and rarely verifiable.' },
  { src: 'Amazon / Flipkart review', w: 0.500, why: 'Purchase-linked, but the strongest incentive to inflate.' },
]

const FUTURE_VALIDATION_PLAN = [
  '3 independent human annotators',
  'The same evidence packets shown for every product, not a summary of them',
  'Annotators blinded to the score while rating',
  'Inter-rater agreement measured and reported before any AI-vs-human comparison',
  'Score vs. human judgment compared only once agreement is established',
  'Error analysis on any large disagreements, published either way',
]

const STATUS_TONE = {
  Validated: 'ok', 'Validated (partial)': 'warn', Experimental: 'warn', Descriptive: '',
  Pending: 'blue', 'Pending validation': 'blue', Closed: 'warn', 'Not available here': '',
}

function Disclosure({ title, status, children }) {
  return (
    <details className="disc">
      <summary>
        <span className="grow">{title}</span>
        {status && <span className={`badge ${STATUS_TONE[status] ?? ''}`}>{status}</span>}
        <Icon.chevronRight size={14} className="chev" />
      </summary>
      <div className="body">{children}</div>
    </details>
  )
}

function InformativenessExplainer() {
  const tiers = [
    ['High', 'tone-green', 'Detailed, checkable product evidence.'],
    ['Moderate', 'tone-orange', 'Useful but less specific evidence.'],
    ['Low', 'tone-red', 'Very short, generic, or low-information content.'],
  ]
  return (
    <>
      {tiers.map(([k, tone, d]) => (
        <div key={k} style={{ display: 'flex', gap: 8, alignItems: 'center', marginBottom: 6 }}>
          <span className={`dot ${tone}`} /><b style={{ color: 'var(--label)', fontWeight: 600 }}>{k}</b> {d}
        </div>
      ))}
      <p style={{ marginTop: 8 }}>
        Development-set evaluation (100 hand-labeled units, single labeler):
        precision 0.917, recall 0.600, F1 0.725 for the low-information tier.
      </p>
    </>
  )
}

// The Product Score's methodology, mirroring src/intelligence/verdict.py --
// fixed copy, not product-specific.
const PRODUCT_SCORE_PARTS = [
  { part: '1. Collect findings', why: 'Expert reviews (their pros, cons and quotes), YouTube review transcripts, trusted buyer reviews and the spec sheet. Each finding is tagged with a category and whether it is praise or a complaint.' },
  { part: '2. Fact-check', why: 'A finding is kept only when at least two independent sources (different outlets, different videos, the buyer pool) report the same thing about the same category. Everything else is dropped. Spec rows are facts and are kept.' },
  { part: '3. Score each category', why: 'A language model scores four categories (for a laptop: Performance, Display, Battery Life, Build & Portability) from the kept findings only, against a fixed rubric, and writes a one-line reason. It must cite the findings it used; anything uncited is thrown away.' },
  { part: '4. Average', why: 'The Product Score is the plain average of the category scores. At least two categories must be scored.' },
]

const PRODUCT_SCORE_NOTES = [
  { name: 'Only trusted evidence', status: 'Descriptive',
    body: 'Buyer reviews count only after the fake, paid and off-topic filters, the same credible reviews the Review Trust uses, so a fake-review campaign cannot lift it the way it lifts a star rating.' },
  { name: 'Tied to the Review Trust, never mixed into it', status: 'Descriptive',
    body: 'No Review Trust means no Product Score. When the Review Trust is Low, the number is greyed out as unreliable and never ranks first. The Review Trust itself is unchanged: a test pins its values.' },
  { name: 'The rubric', status: 'Descriptive',
    body: '90 to 100 best in class. 75 to 89 very good, minor trade-offs. 60 to 74 good, with trade-offs reviewers mention. 45 to 59 mediocre, a weakness that affects everyday use. Below 45 poor, a serious problem reported repeatedly. The same bands label the final score.' },
  { name: 'Why a language model scores the categories', status: 'Experimental',
    body: 'Turning a set of findings into a 0 to 100 category score is a judgement. The model is only allowed to use findings that passed the fact-check, and every score must cite them, so each number can be traced back to its sources on the Verdict tab. Results are cached, so the same evidence gives the same score.' },
  { name: 'While the verdict runs', status: 'Descriptive',
    body: 'The first time a product is checked, the Product Score shows “Scoring” until the verdict is ready, usually within a minute; the Review Trust is available straight away. An earlier fixed-weight formula (expert ratings, review sentiment, feature scores, star rating) is shown instead only when the verdict cannot be worked out, and it is labelled as the quick formula score.' },
  { name: 'Validation', status: 'Pending validation',
    body: 'E24 was pre-registered for the earlier formula score. This scoring method has not been validated yet, so the Product Score is labelled Experimental.' },
]

// The human-validation result: from the product payload when there is one,
// else from GET /api/validation (the standalone /methodology page) -- the
// same services.VALIDATION object either way.
function useValidation(p) {
  const [v, setV] = useState(null)
  useEffect(() => {
    if (p?.validation) return undefined
    let ok = true
    fetch('/api/validation').then(r => (r.ok ? r.json() : null))
      .then(d => { if (ok && d) setV(d) }).catch(() => {})
    return () => { ok = false }
  }, [p?.validation])
  return p?.validation || v
}

function Methodology({ p, onBack, backLabel }) {
  const validation = useValidation(p)
  return (
    <div>
      <TopBar left={<BackLink label={backLabel} onClick={onBack} />} />
      <main className="page narrow fadein">
        <header className="prodhead">
          <h1 className="prodtitle">How Truthified works</h1>
          <p className="blurb">
            The detail behind every score. You never need this to use the app;
            it's here so any number can be checked.
          </p>
        </header>

        <div className="vstack">
          <section>
            <div className="sechead"><h2>The pipeline</h2></div>
            <div className="pipeline">
              {PIPELINE_STAGES.map(s => (
                <div className="card" key={s.n} style={{ padding: 20 }}>
                  <div className="n">{s.n}</div><h3>{s.name}</h3><p>{s.body}</p>
                </div>
              ))}
            </div>
          </section>

          <section>
            <div className="sechead">
              <h2>The Product Score</h2>
              <span className="badge warn">Experimental</span>
            </div>
            <p className="blurb" style={{ marginBottom: 14 }}>
              The Review Trust answers “can I believe these reviews?”. The Product Score answers a different
              question (“what do the believable ones say about the product?”) and never feeds the Review Trust.
            </p>
            <div className="list tblwrap">
              <table className="tbl">
                <thead><tr><th>Step</th><th>What happens</th></tr></thead>
                <tbody>
                  {PRODUCT_SCORE_PARTS.map(r => (
                    <tr key={r.part}><td>{r.part}</td><td className="muted">{r.why}</td></tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="smallnote" style={{ marginTop: 10 }}>
              <Icon.info size={14} />
              <span>Modelled on flash.co's research pipeline. Levels: 90+ Best in class, 75 to 89 Very good,
                60 to 74 Good, 45 to 59 Mediocre, under 45 Poor. The quick formula score keeps its own
                levels: 80+ Excellent, 65 to 79 Good, 50 to 64 Average, 35 to 49 Below average, under 35 Poor.</span>
            </p>
            <div className="list" style={{ marginTop: 14 }}>
              {PRODUCT_SCORE_NOTES.map(c => (
                <Disclosure key={c.name} title={c.name} status={c.status}>{c.body}</Disclosure>
              ))}
            </div>
          </section>

          <section>
            <div className="sechead"><h2>How each part was tested</h2></div>
            <div className="list">
              {COMPONENT_VALIDATION.map(c => (
                <Disclosure key={c.name} title={c.name} status={c.status}>
                  {c.body ?? <InformativenessExplainer />}
                </Disclosure>
              ))}
            </div>
          </section>

          <section>
            <div className="sechead"><h2>Design safeguards</h2></div>
            <div className="list">
              {SYSTEM_DESIGN_CHECKS.map(c => (
                <Disclosure key={c.name} title={c.name} status={c.status}>{c.body}</Disclosure>
              ))}
            </div>
          </section>

          <section>
            <div className="sechead"><h2>How much each source counts</h2></div>
            <div className="list tblwrap">
              <table className="tbl">
                <thead><tr><th>Evidence</th><th className="w">Weight</th><th>Why</th></tr></thead>
                <tbody>
                  {SOURCE_WEIGHTS.map(r => (
                    <tr key={r.src}>
                      <td>{r.src}</td><td className="w">{r.w.toFixed(3)}</td><td className="muted">{r.why}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="smallnote" style={{ marginTop: 12 }}>
              <Icon.info size={14} />
              <span>
                These weights are reasoned judgements, not measurements. They follow
                a documented rubric (incentive to manipulate, verification available,
                author traceability), but no experiment here has validated the exact numbers.
              </span>
            </p>
          </section>

          {validation && (
            <section>
              <div className="sechead">
                <h2>Human validation</h2>
                <span className={`badge ${STATUS_TONE[validation.status] ?? ''}`}>{validation.status}</span>
              </div>
              <div className="card"><p style={{ fontSize: 15 }}>{validation.note}</p></div>
            </section>
          )}

          <section>
            <div className="sechead"><h2>Next validation study (held-out, pre-registered)</h2></div>
            <div className="list numlist">
              {FUTURE_VALIDATION_PLAN.map((item, i) => (
                <div className="row" key={i}><span className="n">{i + 1}</span><span className="grow">{item}</span></div>
              ))}
            </div>
          </section>

          <section>
            <div className="sechead"><h2>Reading the numbers</h2></div>
            <div className="list">
              <Disclosure title="Platform star rating">
                The retailer's own rating, for comparison only. In the human validation
                study above it tracked human judgement less closely than the Review Trust
                did, but not by a margin large enough to call the Review Trust better.
              </Disclosure>
              <Disclosure title="The likely range">
                A statistical bootstrap interval, not a confidence percentage. Wider
                means less certain, and width mostly reflects whether a second source
                exists, not how well anything was measured.
              </Disclosure>
              {p?.aspects_caveat && <Disclosure title="What reviewers talk about">{p.aspects_caveat}</Disclosure>}
            </div>
          </section>

          {p?.factors && (
            <section>
              <div className="sechead"><h2>Each factor and its limits</h2></div>
              <div className="list">
                {p.factors.map(f => (
                  <Disclosure key={f.key} title={f.name}
                              status={f.status === 'closed' ? 'Closed' : !f.available ? 'Not available here' : null}>
                    {f.caveat}
                  </Disclosure>
                ))}
              </div>
            </section>
          )}
        </div>
      </main>
    </div>
  )
}

// -------------------------------------------------------------- assessment

// The tab lives in the URL (/product/:id/:tab), so switching tabs is a real
// navigation -- the back button walks back through them, and any tab can be
// linked to directly. This component stays mounted across tab changes (same
// route), so the assessment runs once per product, not once per tab.
function Assessment({ productId, title, asin, slug, seed }) {
  const navigate = useNavigate()
  const openProduct = useOpenProduct()
  const showMethod = slug === 'methodology'
  const tab = SLUG_TAB[slug] || 'Overview'
  const [p, setP] = useState(null)
  const [err, setErr] = useState(null)
  const [stages, setStages] = useState({})
  const [log, setLog] = useState([])
  const [visited, setVisited] = useState(() => new Set([tab]))
  const [factor, setFactor] = useState(null)
  const [pendingQuestion, setPendingQuestion] = useState(null)
  // Bumped by "Try again" on the error card to re-open the stream.
  const [attempt, setAttempt] = useState(0)
  const tabRef = useRef(tab)
  tabRef.current = tab
  // Lifted here so the Overview's dials and the side column's chip show the
  // same number, and it's fetched once per product, not once per panel.
  const ps = useProductScore(productId, title, p?.product_score, !!p && !p.refused)

  useEffect(() => {
    if (!showMethod) setVisited(v => (v.has(tab) ? v : new Set(v).add(tab)))
  }, [tab, showMethod])

  // The check's progress title is done with once there's a result (or an
  // error): back to the page title, flagged "Ready" if nobody was looking.
  useEffect(() => {
    if (!p && !err) return
    const settled = `${shortTitle(title) || title} | Truthified`
    if (!document.hidden) { document.title = settled; return }
    document.title = `Ready: ${settled}`
    const back = () => { if (!document.hidden) document.title = settled }
    document.addEventListener('visibilitychange', back)
    return () => document.removeEventListener('visibilitychange', back)
  }, [!!p, !!err, title])

  // On a phone the tab bar scrolls sideways; keep the open tab in view.
  useEffect(() => {
    const on = document.querySelector('.topbar .seg a.on')
    on?.parentElement.scrollTo({ left: on.offsetLeft - 16, behavior: 'smooth' })
  }, [tab, p])

  useEffect(() => {
    setP(null); setErr(null); setStages({}); setLog([])
    setVisited(new Set([tabRef.current])); setFactor(null)
    let done = false
    // asin: only present when this product came from a /api/resolve
    // candidate the user picked -- carries the EXACT listing through to
    // collection instead of letting it re-search by title text alone. See
    // collect_for_query's own docstring for why that distinction matters
    // once more than one real variant is on screen at once.
    const url = `/api/product/${productId}/assess-stream?title=${encodeURIComponent(title)}`
      + (asin ? `&asin=${encodeURIComponent(asin)}` : '')
    // A check runs for minutes, so one dropped connection (Wi-Fi blip,
    // laptop sleep) shouldn't end it: reopen the stream up to twice. Sources
    // already collected come back from the 24h cache, so a reopen picks up
    // roughly where it left off instead of starting over.
    let es, retryTimer, retries = 0
    const open = () => {
      es = new EventSource(url)
      es.onmessage = (e) => {
        let msg
        try { msg = JSON.parse(e.data) } catch { return }
        retries = 0
        if (msg.stage === 'error') { done = true; setErr(msg.detail); es.close(); return }
        if (msg.stage === 'complete') { done = true; setP(msg.result); es.close(); return }
        setStages(s => ({ ...s, [msg.stage]: msg }))
        // A real, timestamped line per SSE event -- see logLineFor's own
        // comment on why nothing here is invented the way a demo terminal
        // usually is.
        const line = logLineFor(msg)
        if (line) setLog(l => [...l, { ...line, time: new Date() }])
      }
      es.onerror = () => {
        es.close()
        if (done) return
        if (retries < 2) {
          retries += 1
          setLog(l => [...l, { text: 'Connection dropped. Reconnecting…', tone: 'warn', time: new Date() }])
          retryTimer = setTimeout(open, 3000)
          return
        }
        setErr('Lost connection to the server while checking. Try again.')
      }
    }
    open()
    return () => { done = true; clearTimeout(retryTimer); es.close() }
  }, [productId, title, asin, attempt])

  const pathFor = s => productPath(productId, title, asin, s)
  const go = s => navigate(pathFor(s), { state: seed })
  const openTab = t => go(TAB_SLUG[t])
  const onBack = () => navigate('/')

  if (showMethod) return <Methodology p={p} backLabel="Back" onBack={() => go('overview')} />

  const back = <BackLink label="Search" onClick={onBack} />
  const methodLink = <Link className="navlink" to={pathFor('methodology')} state={seed}>Methodology</Link>

  if (err) {
    return (
      <div>
        <TopBar left={back} right={methodLink} />
        <main className="page narrow">
          <div className="card lg fadein" style={{ textAlign: 'center' }}>
            <StatusIcon tone="no" size={36} />
            <h1 style={{ fontSize: 22, fontWeight: 600, marginTop: 16 }}>Couldn't check this product</h1>
            <p className="muted" style={{ marginTop: 8, fontSize: 15 }}>{err}</p>
            <div className="btnrow">
              <button className="btn btn-primary sm" onClick={() => setAttempt(a => a + 1)}>Try again</button>
              <button className="btn btn-gray sm" onClick={onBack}>Back to search</button>
            </div>
          </div>
        </main>
      </div>
    )
  }

  if (!p) {
    return (
      <div>
        <TopBar left={back} right={methodLink} />
        <main className="page"><Checking stages={stages} log={log} title={title} /></main>
      </div>
    )
  }

  const tabs = p.refused ? ['Overview', 'Ask', 'Specs', 'Research'] : TABS
  // A linked tab this product doesn't have (Evidence on a refused score).
  if (!tabs.includes(tab)) return <Navigate to={pathFor('overview')} state={seed} replace />

  const seg = (
    <nav className="seg" aria-label="Sections">
      {tabs.map(t => (
        <Link key={t} to={pathFor(TAB_SLUG[t])} state={seed} className={tab === t ? 'on' : ''}
              aria-current={tab === t ? 'page' : undefined}>{t}</Link>
      ))}
    </nav>
  )

  // Panels mount on first visit and then stay mounted (just hidden), so the
  // chat keeps its history and Specs/Evidence don't refetch on every switch.
  const panel = (name, node) => visited.has(name) && <div hidden={tab !== name}>{node}</div>
  const hero = <ProductHero p={p} ps={ps} productId={productId} title={title} asin={asin} seed={seed} />

  return (
    <div>
      <TopBar left={back} center={seg} withSeg
              right={<>
                <GooeyInput placeholder="Search" label="Check another product"
                            onSubmit={q => navigate(`/?q=${encodeURIComponent(q)}`)} />
                {methodLink}
              </>} />
      <main className={`page ${tab === 'Overview' || tab === 'Verdict' ? 'wide' : ''}`}>
        {tab !== 'Overview' && tab !== 'Verdict' && <ProductHeader p={p} />}
        {panel('Overview', (
          <div className="ovgrid">
            {hero}
            {p.refused
              ? <Refused p={p} onTab={openTab} onPick={openProduct} />
              : <Overview p={p} ps={ps} productId={productId} title={title} onPick={openProduct}
                          onEvidence={() => openTab('Evidence')}
                          onAsk={q => { setPendingQuestion(q); openTab('Ask') }} />}
          </div>
        ))}
        {!p.refused && panel('Verdict', (
          <div className="ovgrid">
            {hero}
            <VerdictPanel ps={ps} />
          </div>
        ))}
        {panel('Ask',
          <Ask productId={productId} title={title} pendingQuestion={pendingQuestion}
               onConsumed={() => setPendingQuestion(null)} />)}
        {panel('Specs', <Specs productId={productId} title={title} />)}
        {panel('Research', <Research productId={productId} title={title} />)}
        {!p.refused && panel('Evidence',
          <Evidence p={p} productId={productId} title={title} factor={factor} setFactor={setFactor} />)}
      </main>
    </div>
  )
}

// ------------------------------------------------------------------- pages
// Loaded lazily by Root.jsx -- this whole module is the dashboard chunk.

export function BrowsePage() {
  const navigate = useNavigate()
  const openProduct = useOpenProduct()
  usePageMeta({ title: 'Products you checked | Truthified', noindex: true })
  return <Browse onBack={() => navigate('/')} onPick={(id, t, a) => openProduct(id, t, a)} />
}

export function MethodologyPage() {
  const navigate = useNavigate()
  usePageMeta({
    title: 'How the scores work | Truthified',
    description: 'How Truthified scores reviews: six independent checks for the Trust Score, what the '
      + 'experimental Product Score is built from, what each can and cannot tell you, and how they were validated.',
    path: '/methodology',
  })
  return <Methodology backLabel="Home" onBack={() => navigate('/')} />
}

export function ProductPage() {
  const { productId, tab } = useParams()
  const [params] = useSearchParams()
  const { state } = useLocation()
  const title = params.get('title')
  const asin = params.get('asin') || null
  usePageMeta({ title: title ? `${shortTitle(title)} | Truthified` : 'Truthified', noindex: true })

  if (!title) return <NotFound what="That product link is missing the product name." />
  if (!tab || !(tab in SLUG_TAB || tab === 'methodology')) {
    return <Navigate to={productPath(productId, title, asin)} state={state} replace />
  }
  return <Assessment productId={productId} title={title} asin={asin} slug={tab} seed={state} />
}

// ----------------------------------------------------------------- compare
// Two products from this session, side by side. Both come from
// GET /api/product/{id} -- the same payload each product page shows, served
// from the server's cache since both were checked in this session -- so
// every number here is one the reader could also see on that product's
// own page. Nothing is combined into a "winner".

function CompareCell({ children, best }) {
  return <td className={best ? 'best' : ''}>{children}</td>
}

// Index of the higher of two numbers, or -1 when tied or either is missing.
function higher(a, b) {
  if (a == null || b == null || a === b) return -1
  return a > b ? 0 : 1
}

function Compare({ ids }) {
  const openProduct = useOpenProduct()
  const navigate = useNavigate()
  const [state, setState] = useState({ loading: true })

  useEffect(() => {
    let ok = true
    setState({ loading: true })
    ;(async () => {
      try {
        const { products = [] } = await (await fetch('/api/session/recent')).json()
        const meta = ids.map(id => products.find(x => x.product_id === id))
        if (meta.some(m => !m)) {
          ok && setState({ error: 'One of these products is no longer in this session. Checks are kept for 6 hours. Open it again, then compare.' })
          return
        }
        const full = await Promise.all(meta.map(m => {
          const qs = new URLSearchParams({ title: m.title })
          if (m.asin) qs.set('asin', m.asin)
          return fetch(`/api/product/${encodeURIComponent(m.product_id)}?${qs}`).then(r => r.json())
        }))
        ok && setState({ items: full.map((p, i) => ({ ...p, _meta: meta[i] })) })
      } catch {
        ok && setState({ error: 'Could not load these products. Try again.' })
      }
    })()
    return () => { ok = false }
  }, [ids.join(',')])

  if (state.loading) return <div className="searching" role="status"><span className="spin" /> Loading both products…</div>
  if (state.error) {
    return (
      <div className="card emptystate">
        <p className="muted">{state.error}</p>
        <button className="btn btn-primary" onClick={() => navigate('/browse')} style={{ marginTop: 16 }}>Products you checked</button>
      </div>
    )
  }

  const [a, b] = state.items
  const ps = p => (p.product_score?.available ? p.product_score : null)
  const trust = p => (p.display_number ? Math.round(p.trust_score) : null)
  const rows = [
    { label: 'Product score', hint: 'Experimental', v: [ps(a)?.score, ps(b)?.score],
      show: p => ps(p) ? <><b>{ps(p).score}</b> {ps(p).band}</> : 'Not rated' },
    { label: 'Review trust', v: [trust(a), trust(b)],
      show: p => trust(p) != null ? <><b>{trust(p)}</b> {BAND_EVIDENCE_PHRASE[p.band] || p.band}</> : 'No score' },
    { label: 'Recommendation', v: [null, null], show: p => p.verdict || '–' },
    { label: 'Reviews used', v: [a.n_credible, b.n_credible],
      show: p => <>{p.n_credible ?? '–'} <span className="muted">of {p.n_total}</span></> },
    { label: 'Tone', v: [a.sentiment?.positive, b.sentiment?.positive],
      show: p => p.sentiment ? <><SentimentBar dist={p.sentiment} small /><span className="muted">{pct(p.sentiment.positive)}% positive</span></> : '–' },
  ]

  // The six checks, in the same order on both sides.
  const factorRows = (a.factors || []).map(fa => {
    const fb = (b.factors || []).find(f => f.key === fa.key)
    const val = f => (f?.available ? Math.round(f.value * 100) : null)
    return { label: fa.name, v: [val(fa), val(fb)], show: (_, i) => {
      const n = [val(fa), val(fb)][i]
      return n == null ? <span className="muted">n/a</span> : n
    } }
  })

  // Features both products' reviewers talked about.
  const aspectRows = (a.aspects || []).filter(x => x.score != null).map(xa => {
    const xb = (b.aspects || []).find(x => x.aspect === xa.aspect && x.score != null)
    return xb && { label: xa.label, v: [xa.score, xb.score], show: (_, i) => `${[xa.score, xb.score][i]}% positive` }
  }).filter(Boolean)

  const table = (title, list, note) => list.length > 0 && (
    <section className="card comparecard">
      <h2>{title}</h2>
      {note && <p className="smallnote">{note}</p>}
      <table className="comparetable">
        <tbody>
          {list.map(r => {
            const best = higher(r.v[0], r.v[1])
            return (
              <tr key={r.label}>
                <th scope="row">{r.label}{r.hint && <span className="badge">{r.hint}</span>}</th>
                <CompareCell best={best === 0}>{r.show(a, 0)}</CompareCell>
                <CompareCell best={best === 1}>{r.show(b, 1)}</CompareCell>
              </tr>
            )
          })}
        </tbody>
      </table>
    </section>
  )

  return (
    <div className="vstack">
      <div className="comparehead">
        <span />
        {[a, b].map(p => (
          <button key={p.product_id} className="comparename" onClick={() => openProduct(p.product_id, p._meta.title, p._meta.asin)}>
            <span className="clamp2">{shortTitle(p.title) || p._meta.title}</span>
            <span className="textlink sm">Open <Icon.chevronRight size={12} /></span>
          </button>
        ))}
      </div>
      {table('Scores', rows)}
      {table('The six checks', factorRows, 'Each out of 100. Higher means the reviews pass that check more clearly.')}
      {table('Features both were reviewed on', aspectRows, 'Share of mentions that were positive, not a lab rating.')}
      <p className="smallnote center"><Icon.info size={14} />
        <span>The higher value in each row is highlighted. A higher number isn't always the better buy: read why on each product's page.</span></p>
    </div>
  )
}

export function ComparePage() {
  const navigate = useNavigate()
  const [params] = useSearchParams()
  const ids = (params.get('ids') || '').split(',').filter(Boolean).slice(0, 2)
  usePageMeta({ title: 'Compare products | Truthified', noindex: true })
  return (
    <div>
      <TopBar left={<BackLink label="Back" onClick={() => navigate(-1)} />} />
      <main className="page">
        <div className="sectionhead2" style={{ marginBottom: 24 }}><h1>Compare</h1></div>
        {ids.length === 2
          ? <Compare ids={ids} />
          : (
            <div className="card emptystate">
              <p className="muted">Pick two products to compare from the ones you've checked.</p>
              <button className="btn btn-primary" onClick={() => navigate('/browse')} style={{ marginTop: 16 }}>
                Products you checked
              </button>
            </div>
          )}
      </main>
    </div>
  )
}

export function NotFound({ what = "There's no page at this address." }) {
  const navigate = useNavigate()
  usePageMeta({ title: 'Page not found | Truthified', noindex: true })
  return (
    <div>
      <TopBar left={<BackLink label="Home" onClick={() => navigate('/')} />} />
      <main className="page narrow">
        <div className="card lg fadein" style={{ textAlign: 'center' }}>
          <StatusIcon tone="off" size={36} />
          <h1 style={{ fontSize: 22, fontWeight: 600, marginTop: 16 }}>Page not found</h1>
          <p className="muted" style={{ marginTop: 8, fontSize: 15 }}>{what}</p>
          <div className="btnrow"><Link className="btn btn-primary sm" to="/">Check a product</Link></div>
        </div>
      </main>
    </div>
  )
}
