import { useState, useEffect, useLayoutEffect, useRef } from 'react'
import gsap from 'gsap'
import { ScrollTrigger } from 'gsap/ScrollTrigger'

gsap.registerPlugin(ScrollTrigger)

// Every number on this page is real: the corpus stats and the E5/E6 headline
// finding are read from the same places PROJECT_DIARY.md and README.md quote
// them from. This file tells the project's actual story on the way down to
// the search box -- it does not invent a friendlier one, and it does not
// borrow the dashboard's violet accent: this page is deliberately its own
// thing (near-black, one warm signal colour) rather than another purple-glow
// AI-product template.

const FACTORS = [
  { key: 'f1', name: 'Authenticity', status: 'closed',
    blurb: 'Three fabrication detectors were built and measured. None beats chance on this corpus -- human-verified AUC 0.508. Switched off rather than reported.' },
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

function AssessSearch({ onPick }) {
  const [q, setQ] = useState('')
  const [state, setState] = useState({})
  const [browse, setBrowse] = useState(null)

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
    <>
      <div className="searchwrap">
        <form className="searchbar" onSubmit={go}>
          <input value={q} onChange={e => setQ(e.target.value)}
                 placeholder="Try “boat rockerz 255 pro”…" aria-label="Product name" />
          <button className="primary" type="submit" disabled={state.loading}>
            {state.loading ? 'Assessing…' : 'Assess'}
          </button>
        </form>
      </div>

      {state.error && <div className="card"><p className="bad">{state.error}</p></div>}

      {state.candidates && (
        <div className="card">
          <h3>Not resolved to a single product</h3>
          {state.candidates.length === 0
            ? <p className="muted">Nothing in the catalogue matches. The corpus is 380
                consumer-electronics products; anything outside it cannot be assessed.</p>
            : <>
                <p className="muted">Closest matches — pick one, or refine the name.</p>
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

      {browse?.length > 0 && (
        <div className="card">
          <div className="rowbetween">
            <h3>Most evidence available</h3><span className="muted">click to assess</span>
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
    </>
  )
}

export default function Landing({ onPick }) {
  const root = useRef(null)
  const heroRef = useRef(null)
  const heroInnerRef = useRef(null)
  const factorPinRef = useRef(null)
  const factorTrackRef = useRef(null)
  const progressRef = useRef(null)

  const scrollTo = (id) => document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' })

  // Plain gsap.context() + useLayoutEffect rather than @gsap/react's useGSAP --
  // same scoped-selector + auto-cleanup behaviour, no extra package. Runs
  // before paint so nothing flashes in its un-animated state first.
  useLayoutEffect(() => {
    const ctx = gsap.context(() => {
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches

    // Top progress bar -- fills across the whole document scroll, not scoped
    // to any one section. Skipped under reduced motion (a static full bar
    // reads better than a tracker nobody asked to watch move).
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

    // Hero: staggers in once on load; on reduced motion it just appears.
    const heroTargets = gsap.utils.toArray('[data-hero-in]', root.current)
    if (reduced) {
      gsap.set(heroTargets, { opacity: 1, y: 0 })
    } else {
      gsap.fromTo(heroTargets, { opacity: 0, y: 26 },
        { opacity: 1, y: 0, duration: 0.9, ease: 'power3.out', stagger: 0.12, delay: 0.1 })

      // As the hero scrolls past, it recedes rather than just disappearing --
      // scrubbed to scroll position, not a fixed-duration animation, so it
      // tracks the scrollbar exactly.
      gsap.to(heroInnerRef.current, {
        opacity: 0, y: -50, ease: 'none',
        scrollTrigger: { trigger: heroRef.current, start: 'top top', end: 'bottom top', scrub: true },
      })
    }

    // Generic scroll-reveal for anything marked data-reveal: fade + rise,
    // once, when it's ~85% up the viewport. This is the workhorse for the
    // prose sections.
    gsap.utils.toArray('[data-reveal]', root.current).forEach((el) => {
      if (reduced) { gsap.set(el, { opacity: 1, y: 0 }); return }
      gsap.fromTo(el, { opacity: 0, y: 22 }, {
        opacity: 1, y: 0, duration: 0.7, ease: 'power3.out',
        scrollTrigger: { trigger: el, start: 'top 88%' },
      })
    })

    // Six factors: a pinned, horizontally-scrolling gallery -- the vertical
    // scroll gesture drives horizontal motion for the length of the section,
    // then releases. Falls back to a plain wrapping grid (CSS handles the
    // layout switch) under reduced motion, with no pin and no scrub.
    if (!reduced && factorPinRef.current && factorTrackRef.current) {
      const track = factorTrackRef.current
      const distance = () => Math.max(0, track.scrollWidth - factorPinRef.current.offsetWidth)
      gsap.to(track, {
        x: () => -distance(),
        ease: 'none',
        scrollTrigger: {
          trigger: factorPinRef.current,
          start: 'top top',
          end: () => '+=' + (distance() + window.innerHeight * 0.4),
          scrub: 1,
          pin: true,
          invalidateOnRefresh: true,
        },
      })
    }

    // Stat counters: count up once, from the real value baked into the DOM
    // via data-counter, when scrolled into view. Same tween-owns-its-trigger
    // shape as the reveal/stamp animations above, rather than a standalone
    // ScrollTrigger.create -- one pattern for every scroll-triggered effect
    // on this page, not two.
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

    // The honesty cards land like a stamp on a document -- a small rotation
    // that settles, not a slide. One-shot on scroll, not a gesture, so a
    // bouncy ease here doesn't fight the apple-design "no overshoot unless
    // momentum earned it" rule (there's no drag to carry momentum from).
    gsap.utils.toArray('[data-stamp]', root.current).forEach((el, i) => {
      if (reduced) { gsap.set(el, { opacity: 1, scale: 1, rotate: 0 }); return }
      gsap.fromTo(el,
        { opacity: 0, scale: 1.12, rotate: i % 2 === 0 ? -5 : 5 },
        { opacity: 1, scale: 1, rotate: 0, duration: 0.6, ease: 'back.out(1.6)', delay: i * 0.06,
          scrollTrigger: { trigger: el, start: 'top 85%' } })
    })
    }, root)

    // The horizontal factor-gallery distance and the hero pin both depend on
    // real layout (webfont metrics, image/card widths) that isn't settled
    // yet at the exact moment this effect runs -- ScrollTrigger's own
    // function-based start/end values (used above) only get re-measured on
    // an explicit refresh, so force one once fonts and the full page have
    // actually loaded, instead of shipping the too-early first measurement.
    const refresh = () => ScrollTrigger.refresh()
    requestAnimationFrame(refresh)
    document.fonts?.ready?.then(refresh)
    window.addEventListener('load', refresh)

    // Belt-and-suspenders: ScrollTrigger already listens for 'scroll' itself,
    // but some embedding contexts (an iframe preview, certain trackpad
    // drivers, scroll issued programmatically rather than by real input)
    // don't reliably deliver that event. update() is cheap when nothing
    // actually changed, so a redundant listener costs nothing.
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

      <div className="herowrap" ref={heroRef}>
        <div className="hero" ref={heroInnerRef}>
          <div className="pill" data-hero-in>
            <b>Evidence</b> assessment, not product reviews
          </div>
          <h1 className="display" data-hero-in>
            How much can you<br />trust what these<br />reviews tell you?
          </h1>
          <p data-hero-in>Every review and comment across Amazon, Flipkart and YouTube — scored
             on whether the evidence supports a conclusion, not on the product.
             Six interpretable factors, a confidence interval, and a refusal path
             for evidence too thin to trust.</p>
          <div className="herobtns" data-hero-in>
            <button className="primary lg" onClick={() => scrollTo('assess')}>Assess a product</button>
            <button className="ghost lg" onClick={() => scrollTo('factors')}>See the six factors</button>
          </div>
        </div>
        <div className="scrollhint" aria-hidden="true"><span /></div>
      </div>

      <section className="storysection split2">
        <div data-reveal>
          <div className="storyhead">The problem</div>
          <h2>A rating answers one question.<br />It can't tell you the other.</h2>
        </div>
        <div data-reveal>
          <p className="lede">A 4.6-star average assembled from fabricated reviews and an
             identical average built from genuine purchases are, at the point of decision,
             indistinguishable. Sentiment and credibility are logically independent
             quantities — and conflating them is exactly what makes manufactured
             consensus work.</p>
          <p className="lede muted">So instead of one more opinion score, this system reports
             credibility explicitly: an Explainable Trust Score, on 0–100, with an interval
             and a reason for every point of it.</p>
        </div>
      </section>

      <section className="storysection factorsection" id="factors">
        <div className="storyhead center" data-reveal>Six factors, computed on real data</div>
        <h2 className="center" data-reveal>Not one score. Six reasons for it.</h2>
        <div className="factorpin" ref={factorPinRef}>
          <div className="factortrack" ref={factorTrackRef}>
            {FACTORS.map(f => (
              <div className={`factorcard ${f.status}`} key={f.key}>
                <div className="rowbetween">
                  <span className="fkey lg">{f.key}</span>
                  <span className={`tag ${f.status === 'closed' ? 'warn' : 'off'}`}>
                    {STATUS_LABEL[f.status]}
                  </span>
                </div>
                <h3>{f.name}</h3>
                <p className="muted">{f.blurb}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="storysection">
        <div className="storyhead center" data-reveal>The evidence base</div>
        <div className="statgrid">
          <div className="stat" data-reveal>
            <div className="statnum" data-counter="380">0</div>
            <div className="muted">products assessed</div>
          </div>
          <div className="stat" data-reveal>
            <div className="statnum" data-counter="77524">0</div>
            <div className="muted">opinion units scored</div>
          </div>
          <div className="stat" data-reveal>
            <div className="statnum" data-counter="3">0</div>
            <div className="muted">structurally distinct sources</div>
          </div>
          <div className="stat" data-reveal>
            <div className="statnum" data-counter="864">0</div>
            <div className="muted">automated tests passing</div>
          </div>
        </div>
        <p className="muted center source-split" data-reveal>
          Amazon 51,344 · Flipkart 6,667 · YouTube 11,462 · Reddit joins live on
          first view of each product, through Agent Reach/OpenCLI rather than
          the sanctioned API, and is cached from then on (see the dashboard's
          Sources tab)
        </p>
      </section>

      <section className="storysection">
        <div data-reveal>
          <div className="storyhead">What we found when we checked ourselves</div>
          <h2>The honest result, not the flattering one</h2>
          <p className="lede">Against three blind human annotators rating 60 products,
             the Trust Score does not track human trustworthiness judgement
             — and neither does the platform's own star rating. We're
             reporting that rather than the number we hoped for.</p>
        </div>
        <div className="honestygrid">
          <div className="honesty bad" data-stamp>
            <div className="label">TRUST SCORE VS HUMAN JUDGEMENT</div>
            <div className="score" style={{ fontSize: 40, margin: '10px 0' }}>ρ = −0.11</div>
            <div className="muted">95% CI [−0.41, +0.22] · n = 50 · not distinguishable from no relationship</div>
          </div>
          <div className="honesty bad" data-stamp>
            <div className="label">STAR RATING VS HUMAN JUDGEMENT</div>
            <div className="score" style={{ fontSize: 40, margin: '10px 0' }}>ρ = −0.21</div>
            <div className="muted">the simple baseline fails too — no comparison separated from any other</div>
          </div>
          <div className="honesty good" data-stamp>
            <div className="label">REFUSAL GATE VS HUMAN JUDGEMENT</div>
            <div className="score" style={{ fontSize: 40, margin: '10px 0' }}>+1.31</div>
            <div className="muted">95% CI [+0.57, +2.09], excludes zero — declining to score thin evidence is validated</div>
          </div>
        </div>
      </section>

      <section className="storysection" id="assess">
        <div className="storyhead center" data-reveal>Try it</div>
        <h2 className="center" data-reveal>Assess a product</h2>
        <div data-reveal>
          <AssessSearch onPick={onPick} />
        </div>
      </section>
    </div>
  )
}
