import { useState, useEffect, useLayoutEffect, useRef } from 'react'
import gsap from 'gsap'
import { ScrollTrigger } from 'gsap/ScrollTrigger'
import { ShieldLogo } from './Shader.jsx'

gsap.registerPlugin(ScrollTrigger)

// A story, not a features list: feel the problem (a great rating that hides
// disagreement) before Truthified is ever named. One running illustrative
// example carries the whole page -- disclosed ONCE, plainly, in the hero
// pill below. Everything AFTER that one disclosure that could be mistaken
// for a live claim is real, working copy this project actually ships: the
// six-factor blurbs and the RAG chat's grounding note are lifted verbatim
// from the real dashboard/API, not invented for effect.
//
// RETRACTED 2026-08-30: this page used to close with a human-vs-Trust-Score
// correlation figure (rho = -0.11, 60 annotated products, 3 annotators).
// That annotation dataset's human provenance could not be independently
// established, so the figure -- and the f1 factor blurb's "human-verified
// AUC 0.508" claim, which drew on the same disputed confirmation step -- are
// both gone. "The verdict" section now states plainly that human validation
// is pending, matching src/api/main.py's VALIDATION note word for word.

const FACTORS = [
  { key: 'f1', name: 'Authenticity', status: 'live',
    blurb: 'Label-free, not a trained classifier: a supervised detector trained on machine-generated text failed a cross-domain transfer test against an independent deception-detection benchmark (ROC-AUC ~0.52, chance level), so this flags duplicate text, rating/sentiment mismatches and arrival bursts instead. Under-counts by design -- unflagged is not confirmed genuine.' },
  { key: 'f2', name: 'Reviewer Credibility', status: 'live',
    blurb: 'Live, but structurally near-flat: every signal available in the rubric is near-constant on this data, so it varies about 2 score points corpus-wide.' },
  { key: 'f3', name: 'Sponsorship Independence', status: 'live',
    blurb: "Rebuilt on YouTube's own creator-declared paid-promotion flag -- ground truth, not a classifier. Under-counts by construction: it can only ever see DECLARED sponsorship." },
  { key: 'f4', name: 'Cross-Platform Agreement', status: 'live',
    blurb: 'The distinctive claim: a high-incentive source (Amazon) and a low-incentive one (YouTube) disagreeing is treated as a signal, not noise, via Jensen-Shannon distance.' },
  { key: 'f5', name: 'Temporal Consistency', status: 'live',
    blurb: 'Computed per source, never pooled -- pooling two non-overlapping arrival windows was manufacturing false burstiness. A low score means concentrated arrival, not a proven campaign.' },
  { key: 'f6', name: 'Evidence Sufficiency', status: 'live',
    blurb: 'How much credible evidence backs the other five. Below a derived threshold, the system declines to score at all rather than guess.' },
]

const STATUS_LABEL = { live: 'live', closed: 'closed, honestly' }

// The one running example's factor readings, for the Trust Score reveal.
// f1 is live (see FACTORS above) but shown with no number here -- a real,
// common outcome for a label-free heuristic that this illustrative product's
// evidence doesn't happen to trip. Never a fabricated number.
const EXAMPLE_FACTORS = [
  { key: 'f2', name: 'Reviewer Credibility', value: '71%', tone: 'var(--tertiary)' },
  { key: 'f3', name: 'Sponsorship Independence', value: '93%', tone: 'var(--tertiary)' },
  { key: 'f4', name: 'Cross-Platform Agreement', value: '52%', tone: 'var(--warning)' },
  { key: 'f5', name: 'Temporal Consistency', value: '81%', tone: 'var(--tertiary)' },
  { key: 'f6', name: 'Evidence Sufficiency', value: '88%', tone: 'var(--tertiary)' },
  { key: 'f1', name: 'Authenticity', value: null, tone: null },
]

const FAST_MARQUEE = ['LIVE EVIDENCE', 'NO CATALOGUE', 'THREE PLATFORMS',
  'REFUSES TO GUESS', 'CROSS-PLATFORM AGREEMENT', '24-HOUR CACHE']
const SLOW_MARQUEE = ['Amazon.in', 'Reddit', 'YouTube comments',
  'YouTube transcripts', 'Collected live, cached for 24 hours']

// Pure-CSS infinite marquee, content duplicated once so the loop is
// seamless -- no external library. Disabled under reduced motion by the
// stylesheet's own media query (falls back to a static, scrollable row).
function Marquee({ items, speed = 'fast' }) {
  return (
    <div className={`marquee ${speed === 'slow' ? 'slow' : ''}`}>
      <div className={`marqtrack ${speed}`}>
        {[0, 1].map(rep => (
          <span key={rep} style={{ display: 'inline-flex' }}>
            {items.map((it, i) => <span className="marqitem" key={`${rep}-${i}`}>{it}</span>)}
          </span>
        ))}
      </div>
    </div>
  )
}

// Same three-segment shape App.jsx's real SentimentBar renders per source --
// duplicated as a tiny standalone version here rather than imported.
function MiniSentBar({ pos, neu, neg }) {
  return (
    <div className="sentbar">
      <i className="pos" style={{ width: `${pos}%` }} />
      <i className="neu" style={{ width: `${neu}%` }} />
      <i className="neg" style={{ width: `${neg}%` }} />
    </div>
  )
}

const _URL_RE = /^https?:\/\//i

// Rotating example placeholder -- inspired by buyhatke.com's search bar,
// which cycles its placeholder through several retailer names. Ours cycles
// through real example queries plus a reminder that a pasted link works
// from ANY store, not a fixed list -- `_URL_RE` above accepts any
// http(s) URL, and src/resolve/link_preview.py resolves it generically via
// Open Graph tags, so "any store" here isn't an exaggeration.
const SEARCH_PLACEHOLDERS = [
  'Try "boat rockerz 255 pro"…',
  'Try "oneplus 13s"…',
  'Try "noise buds vs104"…',
  'Paste a product link from any store…',
]

function useRotatingPlaceholder(list, intervalMs = 2600) {
  const [i, setI] = useState(0)
  useEffect(() => {
    const id = setInterval(() => setI(v => (v + 1) % list.length), intervalMs)
    return () => clearInterval(id)
  }, [list, intervalMs])
  return list[i]
}

// Query-resolution confirmation ("do you mean this product?"): before a
// typed name commits to a live, 30-90s assessment, show what Amazon.in
// actually thinks it matched -- title AND image -- so a wrong guess gets
// caught here, not after the wait. A pasted product link (any site, not
// just Amazon.in -- see src/resolve/link_preview.py) skips search entirely
// and confirms that exact page instead.
//
// NEVER WORSE THAN BEFORE: if resolution comes back empty (most likely
// because OpenCLI's browser extension isn't connected on the machine
// running this), this falls straight through to the old direct-search
// behaviour rather than blocking the user on a broken confirmation step --
// see /api/resolve's own docstring for the same contract on the backend
// side.
function AssessSearch({ onPick }) {
  const [q, setQ] = useState('')
  const placeholder = useRotatingPlaceholder(SEARCH_PLACEHOLDERS)
  const [state, setState] = useState({})
  const [candidates, setCandidates] = useState(null)
  const [linkCandidate, setLinkCandidate] = useState(null)
  const [clarify, setClarify] = useState(null)

  function reset() {
    setCandidates(null)
    setLinkCandidate(null)
    setClarify(null)
    setState({})
  }

  // `override` lets a clarification chip re-run search with a refined
  // query ("Samsung" + "Mobile Phones" clicked -> "Samsung mobile")
  // without the user retyping anything.
  async function go(e, override) {
    e?.preventDefault?.()
    const query = (override ?? q).trim()
    if (!query) return
    if (override != null) setQ(override)
    setCandidates(null)
    setLinkCandidate(null)
    setClarify(null)
    setState({ loading: true })
    try {
      if (_URL_RE.test(query)) {
        const d = await (await fetch(`/api/resolve_link?url=${encodeURIComponent(query)}`)).json()
        if (d.available) {
          setState({})
          setLinkCandidate(d)
        } else {
          // CONFIRMED LIVE 2026-08-31: a search/category link (not a
          // specific product page) used to fall through to onPick(d.title)
          // -- and d.title there is a URL-derived fallback, not a real
          // product name ("https www amazon in wireless headphones"),
          // which then ran a doomed assessment on that text. Never start
          // an assessment on a title we know is not real; tell the user
          // instead, same as any other resolve failure.
          setState({ error: "Couldn't identify a specific product on that link — "
            + "make sure it's a direct product page, not a search or category page." })
        }
        return
      }

      const d = await (await fetch(`/api/resolve?q=${encodeURIComponent(query)}`)).json()
      if (d.clarify) {
        // A bare brand name ("Samsung") -- too broad to search at all.
        // See /api/resolve's own docstring for why only THIS case asks
        // first rather than showing candidates.
        setState({})
        setClarify(d.clarify)
      } else if (d.candidates?.length > 0) {
        setState({})
        setCandidates(d.candidates)
      } else {
        const s = await (await fetch(`/api/search?q=${encodeURIComponent(query)}`)).json()
        setState({})
        onPick(s.product_id, s.title)
      }
    } catch (err) { setState({ error: String(err) }) }
  }

  return (
    <>
      <div className="searchwrap">
        <form className="searchbar" onSubmit={go}>
          <input value={q} onChange={e => setQ(e.target.value)}
                 placeholder={placeholder}
                 aria-label="Product name or link" />
          <button className="primary" type="submit" disabled={state.loading}>
            {state.loading ? 'Looking…' : 'Assess'}
          </button>
        </form>
      </div>

      {state.error && <div className="card"><p className="bad">{state.error}</p></div>}

      {clarify && (
        <div className="confirmwrap">
          <p className="muted center" style={{ marginBottom: 14 }}>{clarify.message}</p>
          <div className="chips" style={{ justifyContent: 'center' }}>
            {clarify.chips.map(c => (
              <button className="chip" key={c.label}
                      onClick={e => go(e, `${q.trim()} ${c.term}`)}>
                {c.label}
              </button>
            ))}
          </div>
          <p className="muted center" style={{ marginTop: 14, fontSize: 12.5 }}>
            Or just type the specific model you mean above.
          </p>
        </div>
      )}

      {candidates && (
        <div className="confirmwrap">
          <p className="muted center" style={{ marginBottom: 14 }}>Do you mean one of these?</p>
          <div className="candidategrid">
            {candidates.map(c => (
              <button key={c.product_id} className="candidatecard"
                      onClick={() => onPick(c.product_id, c.title)}>
                {c.image_url
                  ? <img src={c.image_url} alt="" className="candidateimg" />
                  : <div className="candidateimg noimg">No image</div>}
                <div className="candidatetitle">{c.title}</div>
              </button>
            ))}
          </div>
          <button className="linky" style={{ marginTop: 14 }} onClick={reset}>
            None of these — search again
          </button>
        </div>
      )}

      {linkCandidate && (
        <div className="confirmwrap">
          <p className="muted center" style={{ marginBottom: 14 }}>Is this the product?</p>
          <div className="candidatecard single">
            {linkCandidate.image_url
              ? <img src={linkCandidate.image_url} alt="" className="candidateimg" />
              : <div className="candidateimg noimg">No image</div>}
            <div className="candidatetitle">{linkCandidate.title}</div>
          </div>
          <div className="stack" style={{ marginTop: 14, justifyContent: 'center' }}>
            <button className="primary" onClick={() => onPick(linkCandidate.product_id, linkCandidate.title)}>
              Yes, assess this
            </button>
            <button className="ghost" onClick={reset}>Try a different link</button>
          </div>
        </div>
      )}
    </>
  )
}

export default function Landing({ onPick }) {
  const root = useRef(null)
  const heroRef = useRef(null)
  const heroInnerRef = useRef(null)
  const progressRef = useRef(null)

  const scrollTo = (id) => document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' })

  useLayoutEffect(() => {
    const ctx = gsap.context(() => {
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches

    if (progressRef.current) {
      if (reduced) {
        gsap.set(progressRef.current, { scaleX: 1 })
      } else {
        gsap.fromTo(progressRef.current, { scaleX: 0 }, {
          scaleX: 1, ease: 'none',
          scrollTrigger: { start: 0, end: 'max', scrub: 0.3 },
        })
      }
    }

    const heroTargets = gsap.utils.toArray('[data-hero-in]', root.current)
    if (reduced) {
      gsap.set(heroTargets, { opacity: 1, y: 0 })
    } else {
      gsap.fromTo(heroTargets, { opacity: 0, y: 26 },
        { opacity: 1, y: 0, duration: 0.9, ease: 'power3.out', stagger: 0.12, delay: 0.1 })

      gsap.to(heroInnerRef.current, {
        opacity: 0, y: -50, ease: 'none',
        scrollTrigger: { trigger: heroRef.current, start: 'top top', end: 'bottom top', scrub: true },
      })
    }

    gsap.utils.toArray('[data-reveal]', root.current).forEach((el) => {
      if (reduced) { gsap.set(el, { opacity: 1, y: 0 }); return }
      gsap.fromTo(el, { opacity: 0, y: 22 }, {
        opacity: 1, y: 0, duration: 0.7, ease: 'power3.out',
        scrollTrigger: { trigger: el, start: 'top 88%' },
      })
    })

    gsap.utils.toArray('[data-counter]', root.current).forEach((el) => {
      const target = Number(el.dataset.counter)
      if (reduced) { el.textContent = target.toLocaleString(); return }
      const obj = { v: 0 }
      gsap.fromTo(obj, { v: 0 }, {
        v: target, duration: 1.3, ease: 'power2.out',
        onUpdate: () => { el.textContent = Math.round(obj.v).toLocaleString() },
        scrollTrigger: { trigger: el, start: 'top 85%', once: true },
      })
    })

    gsap.utils.toArray('[data-stamp]', root.current).forEach((el, i) => {
      if (reduced) { gsap.set(el, { opacity: 1, scale: 1, rotate: 0 }); return }
      gsap.fromTo(el,
        { opacity: 0, scale: 1.12, rotate: 0 },
        { opacity: 1, scale: 1, rotate: 0, duration: 0.5, ease: 'power3.out', delay: i * 0.06,
          scrollTrigger: { trigger: el, start: 'top 90%' } })
    })
    }, root)

    const refresh = () => ScrollTrigger.refresh()
    requestAnimationFrame(refresh)
    document.fonts?.ready?.then(refresh)
    window.addEventListener('load', refresh)

    const onScroll = () => ScrollTrigger.update()
    window.addEventListener('scroll', onScroll, { passive: true })

    return () => {
      window.removeEventListener('load', refresh)
      window.removeEventListener('scroll', onScroll)
      ctx.revert()
    }
  }, [])

  return (
    <div className="story" ref={root}>
      <div className="progressbar"><div ref={progressRef} /></div>

      {/* ---------------------------------------------------- 1. THE DECISION */}
      <div className="herowrap" ref={heroRef}>
        <div className="hero" ref={heroInnerRef}>
          <div className="pill" data-hero-in>
            <b>Illustrative example</b> — walked through below, not live data
          </div>
          <p className="muted" data-hero-in style={{ fontSize: 15 }}>You're about to spend ₹70,000.</p>
          <h1 className="display" data-hero-in style={{ fontSize: 'clamp(2.4rem, 9vw, 6rem)' }}>
            You check the reviews.
          </h1>
          <div className="card" data-hero-in
               style={{ maxWidth: 340, margin: '24px auto 0', textAlign: 'left' }}>
            <div className="label">Example product</div>
            <h3 style={{ marginTop: 6, marginBottom: 0 }}>Laptop Model QX-15</h3>
            <div className="scorerow" style={{ marginTop: 10, alignItems: 'baseline' }}>
              <span className="score good" style={{ fontSize: 38 }}>4.6</span>
              <span className="muted">/ 5 · 12,482 reviews</span>
            </div>
          </div>
          <p data-hero-in style={{ marginTop: 24, fontWeight: 700, fontSize: 20, textTransform: 'uppercase' }}>
            Looks perfect. Right?
          </p>
          <div className="herobtns" data-hero-in>
            <button className="ghost lg" onClick={() => scrollTo('doubt')}>
              See what the reviews don't tell you ↓
            </button>
          </div>
        </div>
        <div className="scrollhint" aria-hidden="true"><span /></div>
      </div>

      <Marquee items={FAST_MARQUEE} speed="fast" />

      {/* -------------------------------------------------------- 2. THE DOUBT */}
      <section className="storysection" id="doubt">
        <div className="storyhead center" data-reveal>The doubt</div>
        <h2 className="center" data-reveal>One product. Three platforms.<br />Three different stories.</h2>
        <div className="grid" style={{ marginTop: 28 }} data-reveal>
          <div className="card" style={{ margin: 0 }}>
            <div className="label">Amazon.in</div>
            <div className="score good" style={{ fontSize: 28, marginTop: 6 }}>★ 4.6</div>
            <p className="muted" style={{ marginTop: 8 }}>"Excellent value, very happy with this purchase."</p>
          </div>
          <div className="card" style={{ margin: 0 }}>
            <div className="label">YouTube</div>
            <p style={{ marginTop: 14, fontWeight: 600 }}>"Amazing laptop, must buy!"</p>
            <p className="muted" style={{ marginTop: 8 }}>Sponsored unboxing · 40K views</p>
          </div>
          <div className="card" style={{ margin: 0 }}>
            <div className="label">Reddit</div>
            <p style={{ marginTop: 14, fontWeight: 600 }}>"Battery life is honestly terrible after 6 months."</p>
            <p className="muted" style={{ marginTop: 8 }}>r/laptops · 340 upvotes</p>
          </div>
        </div>
        <p className="lede center" data-reveal style={{ margin: '28px auto 0' }}>
          Some reviews are glowing. Others are furious. All about the same laptop.
        </p>
        <p className="punchline" data-reveal>So… which one do you believe?</p>
      </section>

      {/* ------------------------------------------------- 3. THE HIDDEN PROBLEM */}
      <section className="storysection">
        <div className="storyhead center" data-reveal>The hidden problem</div>
        <h2 className="center" data-reveal>A star rating doesn't show you this.</h2>
        <div className="split2" style={{ marginTop: 28 }} data-reveal>
          <div style={{ padding: 28 }}>
            <div className="score good" style={{ fontSize: 20 }}>★★★★★</div>
            <p style={{ marginTop: 10 }}>"Best laptop ever! Absolutely amazing! Buy it without thinking!"</p>
            <div className="stack" style={{ marginTop: 14 }}>
              <span className="tag warn">⚠ promotional language</span>
              <span className="tag warn">⚠ similar to other reviews</span>
            </div>
          </div>
          <div style={{ padding: 28 }}>
            <div className="score good" style={{ fontSize: 20 }}>★★★★★</div>
            <p style={{ marginTop: 10 }}>"Perfect product. Perfect in every way. Highly recommend to everyone!"</p>
            <div className="stack" style={{ marginTop: 14 }}>
              <span className="tag warn">⚠ low reviewer history</span>
              <span className="tag warn">⚠ templated phrasing</span>
            </div>
          </div>
        </div>
        <p className="punchline" data-reveal>
          A 5-star rating doesn't tell you whether the review deserves five stars.
        </p>
        <p className="muted center" data-reveal style={{ marginTop: 10, maxWidth: 560, marginLeft: 'auto', marginRight: 'auto' }}>
          These are the actual kinds of signals Truthified's evidence layer checks for on every
          review — see the six factors below for what's really live and what isn't.
        </p>
      </section>

      {/* ----------------------------------------------- 4. TRUTHIFIED ENTERS */}
      <section className="storysection" style={{ textAlign: 'center' }}>
        <p className="lede center" data-reveal style={{ margin: '0 auto' }}>
          What if you could look beyond the rating?
        </p>
        <div data-reveal style={{ marginTop: 28, display: 'flex', flexDirection: 'column',
                                   alignItems: 'center', gap: 14 }}>
          <ShieldLogo size={64} />
          <div className="display" style={{ fontSize: 'clamp(2.6rem, 12vw, 8rem)' }}>Truthified AI</div>
        </div>
        <p className="punchline" data-reveal>
          We don't just count reviews.<br />We analyze the evidence behind them.
        </p>
      </section>

      {/* ------------------------------------------- 5. SIX FACTORS (real, live) */}
      <section className="storysection factorsection" id="factors">
        <div className="storyhead center" data-reveal>Six things we actually check</div>
        <h2 className="center" data-reveal>Not one score. Six reasons for it.</h2>
        <div className="factorstack">
          {FACTORS.map((f, i) => (
            <div className={`factorcard ${f.status}`} key={f.key}>
              <div className="factornum">{String(i + 1).padStart(2, '0')}</div>
              <div className="factorbody">
                <div className="rowbetween" style={{ marginBottom: 10 }}>
                  <span className="fkey lg">{f.key}</span>
                  <span className={`tag ${f.status === 'closed' ? 'warn' : 'off'}`}>
                    {STATUS_LABEL[f.status]}
                  </span>
                </div>
                <h3>{f.name}</h3>
                <p className="muted">{f.blurb}</p>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* --------------------------------------------------- 6. THE INVESTIGATION */}
      <section className="storysection">
        <div className="storyhead center" data-reveal>The investigation</div>
        <h2 className="center" data-reveal>What actually happens to those 2,847 reviews</h2>
        <div className="flowdiagram" data-reveal>
          <div className="flowstep">2,847 opinion units collected</div>
          <div className="flowarrow">↓</div>
          <div className="flowstep main">AI analysis</div>
          <div className="flowarrow">↓</div>
          <div className="flowrow">
            <div className="flowstep small">Sentiment</div>
            <div className="flowstep small">Fabrication screening</div>
            <div className="flowstep small">Reviewer credibility</div>
          </div>
          <div className="flowarrow">↓</div>
          <div className="flowstep">Cross-platform agreement check</div>
          <div className="flowarrow">↓</div>
          <div className="flowstep main highlight">Trust Score</div>
        </div>
      </section>

      {/* --------------------------------------------------- 7. THE MOMENT OF TRUTH */}
      <section className="storysection" style={{ textAlign: 'center' }}>
        <div className="storyhead center" data-reveal>The moment of truth</div>
        <div className="score good" data-counter="74" data-reveal
             style={{ fontSize: 'clamp(4rem, 14vw, 10rem)' }}>0</div>
        <div className="label" data-reveal>Trust Score / 100</div>
        <div className="bandtag" data-reveal style={{ marginTop: 12, display: 'inline-block' }}>
          Reasonably trustworthy
        </div>
        <div className="grid" style={{ marginTop: 32, maxWidth: 760, marginLeft: 'auto', marginRight: 'auto' }}>
          {EXAMPLE_FACTORS.map(f => (
            <div style={{ padding: 22 }} key={f.key} data-stamp>
              <div className="fname">{f.name}</div>
              {f.value != null
                ? <div className="score" style={{ fontSize: 26, marginTop: 6, color: f.tone }}>{f.value}</div>
                : <div className="tag off" style={{ marginTop: 10 }}>not available here</div>}
            </div>
          ))}
        </div>
        <p className="punchline" data-reveal style={{ position: 'relative', zIndex: 1 }}>Now you know why.</p>
      </section>

      {/* ------------------------------------------------------ 8. SHOW THE CONFLICT */}
      <section className="storysection">
        <div className="storyhead center" data-reveal>Show the conflict</div>
        <h2 className="center" data-reveal>Not all platforms agree.</h2>
        <div className="card" style={{ maxWidth: 560, margin: '28px auto 0' }} data-reveal>
          <div className="aspectsources">
            <div className="aspectsourcerow">
              <span className="tag off" style={{ minWidth: 90, textAlign: 'center' }}>Amazon.in</span>
              <MiniSentBar pos={78} neu={14} neg={8} />
            </div>
            <div className="aspectsourcerow">
              <span className="tag off" style={{ minWidth: 90, textAlign: 'center' }}>YouTube</span>
              <MiniSentBar pos={70} neu={18} neg={12} />
            </div>
            <div className="aspectsourcerow">
              <span className="tag off" style={{ minWidth: 90, textAlign: 'center' }}>Reddit</span>
              <MiniSentBar pos={41} neu={19} neg={40} />
            </div>
          </div>
        </div>
        <p className="punchline" data-reveal>Truthified detects the disagreement instead of hiding it.</p>
      </section>

      {/* ------------------------------------------------ 9. THE AI SUMMARY */}
      <section className="storysection">
        <div className="storyhead center" data-reveal>You don't need to read everything</div>
        <h2 className="center" data-reveal>What buyers actually said</h2>
        <div className="card split2" style={{ maxWidth: 700, margin: '28px auto 0', padding: 0 }} data-reveal>
          <div style={{ padding: 28 }}>
            <div className="label">What people like</div>
            <div className="line" style={{ marginTop: 8 }}><span className="ok">✓</span><span>Strong everyday performance</span></div>
            <div className="line"><span className="ok">✓</span><span>Comfortable keyboard for long sessions</span></div>
            <div className="line"><span className="ok">✓</span><span>Good battery life away from a charger</span></div>
          </div>
          <div style={{ padding: 28 }}>
            <div className="label">What people dislike</div>
            <div className="line" style={{ marginTop: 8 }}><span className="warn">⚠</span><span>Runs hot under sustained gaming</span></div>
            <div className="line"><span className="warn">⚠</span><span>Speakers sound thin at high volume</span></div>
            <div className="line"><span className="warn">⚠</span><span>A few reports of charger reliability</span></div>
          </div>
        </div>
        <p className="punchline" data-reveal>Thousands of opinions. One understandable story.</p>
      </section>

      {/* --------------------------------------------------------- 10. LET THE USER ASK */}
      <section className="storysection">
        <div className="storyhead center" data-reveal>Let the user ask</div>
        <h2 className="center" data-reveal>Ask Truthified directly</h2>
        <div className="card" style={{ maxWidth: 560, margin: '28px auto 0' }} data-reveal>
          <div className="chat" style={{ maxHeight: 'none' }}>
            <div className="msgrow me"><div className="msg me">Does this laptop have heating problems?</div></div>
            <div className="msgrow ai">
              <div className="avatar"><ShieldLogo size={16} /></div>
              <div className="msg ai">
                Reviewers mention heating mainly during sustained gaming or heavy load; day-to-day
                use is generally described as fine.
                <div className="muted" style={{ marginTop: 8, fontSize: 12.5 }}>Confidence: Moderate · based on 41 relevant reviews</div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ------------------------------------------------------------ 11. THE VERDICT */}
      <section className="storysection">
        <div className="storyhead center" data-reveal>The verdict</div>
        <h2 className="center" data-reveal>Still not just a number</h2>
        <div className="card" style={{ maxWidth: 520, margin: '28px auto 0', textAlign: 'center' }} data-reveal>
          <div className="line" style={{ justifyContent: 'center' }}>
            <span className="warn">⚠</span><span><b>Recommended with caution</b></span>
          </div>
          <p style={{ marginTop: 12, fontSize: 13.5 }}>
            Most evidence is positive, but some real concerns remain. Review the evidence below
            before deciding.
          </p>
          <div className="pendingblock" style={{ marginTop: 16, textAlign: 'left' }}>
            <span className="tag pending">Pending validation</span>
            <p style={{ marginTop: 10 }}>
              Human validation is currently pending. Previous annotation results were
              withdrawn because their human provenance could not be independently
              established. A fresh independent annotation study will be used for
              final validation.
            </p>
          </div>
        </div>
        <p className="punchline" data-reveal>Even a good score comes with an honest limit.</p>
      </section>

      <Marquee items={SLOW_MARQUEE} speed="slow" />

      {/* --------------------------------------------------------- 12. THE DECISION, AGAIN */}
      <section className="storysection" style={{ textAlign: 'center' }} id="assess">
        <p className="muted" data-reveal>You were about to spend ₹70,000.</p>
        <h2 className="center" data-reveal>Now you know what you're buying.</h2>
        <p className="punchline" data-reveal>Don't just trust the rating.<br />Trust the evidence.</p>
        <div data-reveal style={{ marginTop: 28 }}>
          <AssessSearch onPick={onPick} />
        </div>
      </section>
    </div>
  )
}
