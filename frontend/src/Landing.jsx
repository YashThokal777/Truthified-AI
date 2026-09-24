import { useState, useEffect } from 'react'
import { ShieldLogo } from './Shader.jsx'
import { Icon } from './components/icons.jsx'

// Home, rebuilt 2026-09-15 on the minimal Apple-HIG redesign (Figma file
// FgnVpdGnHOlycTFkgGraJr, frame "01 Home"): one headline, one field, three
// steps, one caveat. The previous page's fictional "Cosmic Byte" walkthrough,
// its invented metrics ("99.2% verified", "₹14.5 Cr+ saved", "2.4M bot
// reviews") and its dead buttons (a browser extension and API docs that don't
// exist) were removed rather than restyled -- nothing on this page now claims
// anything the system doesn't actually do. The search itself is unchanged:
// the same resolve -> confirm -> assess flow as before.

const _URL_RE = /^https?:\/\//i

// Rotating example placeholder (inspired by buyhatke.com's search bar). The
// "any store" line isn't an exaggeration: /api/resolve_link
// (src/resolve/link_preview.py) resolves any http(s) URL via Open Graph tags.
const SEARCH_PLACEHOLDERS = [
  'Product name or link',
  'Try "boat rockerz 255 pro"',
  'Try "noise buds vs104"',
  'Paste a product link from any store',
]

const EXAMPLES = ['boAt Airdopes 141', 'Noise Buds VS104', 'OnePlus 13s']

const STEPS = [
  { Glyph: Icon.doc, name: 'Collect', body: 'Live reviews from Amazon.in, Reddit and YouTube.' },
  { Glyph: Icon.filter, name: 'Filter', body: 'Duplicates, suspicious bursts and paid promotions set aside.' },
  { Glyph: Icon.gauge, name: 'Score', body: 'One number, with the reasons behind it.' },
]

// Abstract, not a scored example: what the six factors MEAN, mirrored
// verbatim from src/trust/constants.py's FACTOR_NAMES/FACTOR_MEANING (the
// same strings the real Evidence tab and the chatbot's own prompt use) --
// copied rather than fetched, since this renders before any product has
// been picked and nothing here is product-specific. Replaces an earlier
// version of this section that showed one real product's scored result
// (a specific number felt like a claim about THAT product, not an
// explanation of the system -- this is deliberately number-free).
const FACTOR_CHECKS = [
  { key: 'f1', name: 'Authenticity', meaning: 'Proportion of the evidence believed genuine' },
  { key: 'f2', name: 'Reviewer Credibility', meaning: 'Reliability of those whose opinion is counted' },
  { key: 'f3', name: 'Sponsorship Independence', meaning: 'Freedom of the evidence from commercial influence' },
  { key: 'f4', name: 'Cross-Platform Agreement', meaning: 'Degree to which independent sources corroborate one another' },
  { key: 'f5', name: 'Temporal Consistency', meaning: 'Absence of coordinated review campaigns' },
  { key: 'f6', name: 'Evidence Sufficiency', meaning: 'Whether sufficient evidence exists to support a judgement' },
]

// The three things that actually separate this from a star rating --
// mirrors the app's own real behaviour, never a claim it doesn't back up
// (no "we catch fake reviews": the fabrication signal is heuristic, not a
// validated classifier -- see the real Methodology page for that caveat
// in full). Disagreement-as-signal goes first: it's the genuinely
// distinctive part, not a me-too feature every review tool claims.
const TRUST_POINTS = [
  { Glyph: Icon.filter, title: 'Disagreement is a signal, not noise.',
    body: "When Amazon and YouTube tell different stories about the same "
         + "product, most tools average them away. We measure the gap "
         + "instead — it's often the most useful thing we find." },
  { Glyph: Icon.minus, title: 'We refuse to guess.',
    body: "Below a minimum of credible evidence, we don't produce a score "
         + "at all. A blank result is more honest than a confident-looking "
         + "bad one." },
  { Glyph: Icon.doc, title: 'Every number traces back to a review.',
    body: 'No hidden math. Open any score and see exactly which reviews it came from.' },
]

function useRotatingPlaceholder(list, intervalMs = 2800) {
  const [i, setI] = useState(0)
  useEffect(() => {
    const id = setInterval(() => setI(v => (v + 1) % list.length), intervalMs)
    return () => clearInterval(id)
  }, [list, intervalMs])
  return list[i]
}

// Query-resolution confirmation ("do you mean this product?"): before a typed
// name commits to a live, 30-90s assessment, show what Amazon.in actually
// matched -- title AND image -- so a wrong guess gets caught here, not after
// the wait. A pasted product link skips search and confirms that exact page.
//
// NEVER WORSE THAN BEFORE: if resolution comes back empty (most likely
// because OpenCLI's browser extension isn't connected), this falls straight
// through to direct search rather than blocking on a broken confirmation
// step -- see /api/resolve's docstring for the same contract server-side.
// The last search's results survive a trip to a product page and back (the
// browser's Back button lands here again) -- per tab, via sessionStorage;
// a blocked or empty store just means starting fresh.
const SAVED_SEARCH_KEY = 'truthified.search'

function loadSavedSearch() {
  try { return JSON.parse(sessionStorage.getItem(SAVED_SEARCH_KEY)) || {} } catch { return {} }
}

function AssessSearch({ onPick, examples }) {
  const [saved] = useState(loadSavedSearch)
  const [q, setQ] = useState(saved.q || '')
  const placeholder = useRotatingPlaceholder(SEARCH_PLACEHOLDERS)
  const [state, setState] = useState({})
  const [candidates, setCandidates] = useState(saved.candidates || null)
  const [linkCandidate, setLinkCandidate] = useState(saved.linkCandidate || null)
  const [clarify, setClarify] = useState(saved.clarify || null)

  useEffect(() => {
    try {
      sessionStorage.setItem(SAVED_SEARCH_KEY, JSON.stringify({ q, candidates, linkCandidate, clarify }))
    } catch { /* storage unavailable: nothing to restore later, that's all */ }
  }, [q, candidates, linkCandidate, clarify])

  function reset() {
    setCandidates(null)
    setLinkCandidate(null)
    setClarify(null)
    setState({})
  }

  // `override` lets an example chip or a clarification chip run a search
  // without the user retyping anything.
  async function go(e, override) {
    e?.preventDefault?.()
    const query = (override ?? q).trim()
    if (!query || state.loading) return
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
          // A search/category link (not a product page) only yields a
          // URL-derived fallback title -- never start an assessment on a
          // title we know isn't a real product name.
          setState({ error: "Couldn't find a specific product on that link. "
            + 'Make sure it opens one product, not a search or category page.' })
        }
        return
      }

      const d = await (await fetch(`/api/resolve?q=${encodeURIComponent(query)}`)).json()
      if (d.clarify) {
        // A bare brand name ("Samsung") -- too broad to search at all.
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
    } catch (err) {
      setState({ error: `Something went wrong while searching (${String(err.message || err)}). Try again.` })
    }
  }

  const confirming = candidates || linkCandidate || clarify

  return (
    <>
      <form className="searchfield" role="search" onSubmit={go}>
        <Icon.search size={18} />
        <input id="product-search" value={q} onChange={e => setQ(e.target.value)}
               placeholder={placeholder} aria-label="Product name or link"
               autoComplete="off" spellCheck="false" />
        <button className="btn btn-primary" type="submit" disabled={state.loading || !q.trim()}>
          Check
        </button>
      </form>

      {state.loading && (
        <div className="searching" role="status"><span className="spin" /> Finding the product…</div>
      )}

      {!state.loading && !confirming && examples?.length > 0 && (
        <div className="tryrow">
          <span className="trylabel">Try</span>
          {examples.map(x => (
            <button type="button" className="chip" key={x} onClick={() => go(null, x)}>{x}</button>
          ))}
        </div>
      )}

      {state.error && <p className="inlineerror" role="alert">{state.error}</p>}

      {clarify && (
        <div className="confirm fadein">
          <p className="q">{clarify.message}</p>
          <div className="chips">
            {clarify.chips.map(c => (
              <button className="chip" key={c.label} onClick={e => go(e, `${q.trim()} ${c.term}`)}>
                {c.label}
              </button>
            ))}
          </div>
          <p className="smallnote center" style={{ marginTop: 14 }}>Or type the exact model you mean.</p>
        </div>
      )}

      {candidates && (
        <div className="confirm fadein">
          <p className="q">Which one do you mean?</p>
          <div className="candgrid">
            {candidates.map(c => (
              <button key={c.product_id} className="cand" onClick={() => onPick(c.product_id, c.title, c.asin, { image: c.image_url, price: c.price })}>
                {c.image_url ? <img src={c.image_url} alt="" loading="lazy" /> : <div className="noimg">No image</div>}
                {c.variant && <span className="badge blue" style={{ alignSelf: 'flex-start' }}>{c.variant}</span>}
                <div className="name">{c.title}</div>
                {c.price && <div className="price">{c.price}</div>}
              </button>
            ))}
          </div>
          <div className="btnrow">
            <button className="textlink" onClick={reset}>None of these — search again</button>
          </div>
        </div>
      )}

      {linkCandidate && (
        <div className="confirm fadein">
          <p className="q">Is this the product?</p>
          <div className="cand single">
            {linkCandidate.image_url
              ? <img src={linkCandidate.image_url} alt="" />
              : <div className="noimg">No image</div>}
            <div className="name">{linkCandidate.title}</div>
            {linkCandidate.price && <div className="price">{linkCandidate.price}</div>}
          </div>
          <div className="btnrow">
            <button className="btn btn-primary sm"
                    onClick={() => onPick(linkCandidate.product_id, linkCandidate.title, linkCandidate.asin,
                                          { image: linkCandidate.image_url, price: linkCandidate.price })}>
              Yes, check this
            </button>
            <button className="btn btn-gray sm" onClick={reset}>Try a different link</button>
          </div>
        </div>
      )}
    </>
  )
}

function scrollToSearch() {
  const el = document.getElementById('product-search')
  el?.scrollIntoView({ behavior: 'smooth', block: 'center' })
  el?.focus()
}

// The six real checks (src/trust/constants.py FACTOR_NAMES/FACTOR_MEANING),
// number-free and abstract on purpose -- a peek at the mechanism, not a
// scored example. The full detail (what each one is weak at, exact
// weights, validation status) lives one click away on Methodology; this is
// deliberately "not fully", just what each one is FOR.
function WhatWeCheckSection({ onMethodology }) {
  return (
    <section style={{ marginTop: 96 }}>
      <div className="sectionhead2">
        <h2>What we actually check</h2>
        <p className="sub">Six independent checks feed every score — never one black-box number.</p>
      </div>

      <div className="pipeline" style={{ marginTop: 32 }}>
        {FACTOR_CHECKS.map(f => (
          <div className="card" key={f.key} style={{ padding: 20 }}>
            <div className="n">{f.key}</div>
            <h3>{f.name}</h3>
            <p>{f.meaning}</p>
          </div>
        ))}
      </div>

      <p className="smallnote center" style={{ marginTop: 20 }}>
        <Icon.info size={14} />
        <span>A product without enough evidence for a check simply doesn't get one.</span>
      </p>

      <div className="btnrow" style={{ marginTop: 4 }}>
        <button className="btn btn-primary" onClick={scrollToSearch}>Check your own product</button>
        <button className="btn btn-gray" onClick={onMethodology}>See the full detail</button>
      </div>
    </section>
  )
}

function WhySection() {
  return (
    <section aria-label="Why this isn't just another star rating" style={{ marginTop: 96 }}>
      <div className="sectionhead2"><h2>Why this isn't just another star rating</h2></div>
      <div className="steps" style={{ marginTop: 32 }}>
        {TRUST_POINTS.map(({ Glyph, title, body }) => (
          <div className="card step" key={title}>
            <div className="stepicon"><Glyph size={18} /></div>
            <h3>{title}</h3>
            <p>{body}</p>
          </div>
        ))}
      </div>
    </section>
  )
}

export default function Landing({ onPick, onMethodology, onBrowse }) {
  const scrollToHow = () =>
    document.getElementById('how')?.scrollIntoView({ behavior: 'smooth', block: 'start' })

  return (
    <div>
      <header className="topbar">
        <div className="left"><span className="brand"><ShieldLogo size={28} />Truthified</span></div>
        <div />
        <nav className="right">
          <button className="navlink" onClick={scrollToHow}>How it works</button>
          <button className="navlink" onClick={onBrowse}>Browse</button>
          <button className="navlink" onClick={onMethodology}>Methodology</button>
        </nav>
      </header>

      <main className="page">
        <section className="hero fadein">
          <h1 className="display">Know if the reviews<br />are telling the truth.</h1>
          <p className="lede">
            We read Amazon.in, Reddit and YouTube, set aside likely fakes, and
            tell you how much of the rest you can trust.
          </p>
          <AssessSearch onPick={onPick} examples={EXAMPLES} />
        </section>

        <WhatWeCheckSection onMethodology={onMethodology} />

        <section id="how" className="steps" aria-label="How it works">
          {STEPS.map(({ Glyph, name, body }) => (
            <div className="card step" key={name}>
              <div className="stepicon"><Glyph size={18} /></div>
              <h3>{name}</h3>
              <p>{body}</p>
            </div>
          ))}
        </section>

        <WhySection />

        <p className="smallnote center homefoot">
          <Icon.info size={14} /> Scores describe the evidence behind a product, never the product itself.
        </p>
      </main>
    </div>
  )
}
