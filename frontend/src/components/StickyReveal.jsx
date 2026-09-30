import { useEffect, useRef, useState } from 'react'
import { Icon } from './icons.jsx'

// "How it works" as a sticky scroll reveal (the pattern of Aceternity's
// sticky-scroll-reveal, rebuilt here in the app's own styles rather than
// installed: the demo ships colour-gradient panels and placeholder copy,
// and pulls in shadcn setup this project doesn't use).
//
// Text steps scroll on the left; the panel on the right stays pinned and
// switches to match the step in the middle of the screen. Plain CSS
// transitions (opacity, 8px lift), switched off under prefers-reduced-motion.
// Below 720px there is no sticky column: each step shows its panel inline.
//
// Every panel describes what the system really does. No numbers, no sample
// scores: a figure here would read as a claim about some product.

const SOURCES = [
  ['Amazon.in', 'Customer reviews and star ratings'],
  ['Reddit', 'Threads and comments that mention the product'],
  ['YouTube', "Reviewers' own videos and the comments under them"],
]

const SET_ASIDE = [
  ['Copied text', 'The same review posted more than once'],
  ['Bursts', 'Many reviews arriving in a few hours'],
  ['Paid promotion', 'Sponsored videos that do not say so'],
  ['Off-topic', 'Comments about the video, not the product'],
]

const CHECKS = [
  ['f1', 'Authenticity'],
  ['f2', 'Reviewer Credibility'],
  ['f3', 'Sponsorship Independence'],
  ['f4', 'Cross-Platform Agreement'],
  ['f5', 'Temporal Consistency'],
  ['f6', 'Evidence Sufficiency'],
]

function Rows({ items, glyph: Glyph }) {
  return (
    <div className="sr-rows">
      {items.map(([title, sub]) => (
        <div className="sr-row" key={title}>
          <span className="sr-glyph"><Glyph size={15} /></span>
          <span>
            <span className="sr-rowtitle">{title}</span>
            <span className="sr-rowsub">{sub}</span>
          </span>
        </div>
      ))}
    </div>
  )
}

const STEPS = [
  {
    tag: 'Collect',
    title: 'Reviews from three places, read when you search.',
    body: 'We gather what buyers wrote on Amazon.in, what people said on Reddit, and what reviewers said on YouTube. Nothing comes from a stored catalogue.',
    panel: <Rows items={SOURCES} glyph={Icon.doc} />,
  },
  {
    tag: 'Filter',
    title: 'Likely fakes are set aside before anything is counted.',
    body: 'Reviews that look copied, arrive in suspicious bursts, come from undisclosed paid promotion or talk about something else are kept out of the scores. You can still see every one of them.',
    panel: <Rows items={SET_ASIDE} glyph={Icon.filter} />,
  },
  {
    tag: 'Check',
    title: 'Six separate checks, not one black box.',
    body: 'What is left is tested six ways, from whether the platforms agree to whether there is enough evidence at all. A check without enough evidence is left out rather than guessed.',
    panel: (
      <div className="sr-checks">
        {CHECKS.map(([key, name]) => (
          <div className="sr-check" key={key}>
            <span className="sr-key">{key}</span>
            <span>{name}</span>
          </div>
        ))}
      </div>
    ),
  },
  {
    tag: 'Explain',
    title: 'Every score opens up to the reviews behind it.',
    body: 'Review Trust says whether you can believe the reviews. The Product Score says what the believable ones think. Open either one to see which reviews it came from.',
    panel: (
      <div className="sr-explain">
        <div className="sr-score">
          <span className="sr-scoretag trust">Review Trust</span>
          <span className="sr-scoreq">Can I believe these reviews?</span>
        </div>
        <div className="sr-score">
          <span className="sr-scoretag product">Product Score</span>
          <span className="sr-scoreq">How good is the product?</span>
        </div>
        <div className="sr-trace">
          <Icon.chevronRight size={14} /> Each one links to the reviews it was built from
        </div>
      </div>
    ),
  },
]

export function StickyReveal() {
  const [active, setActive] = useState(0)
  const refs = useRef([])

  useEffect(() => {
    // The active step is the one whose centre is closest to the middle of
    // the viewport. A passive scroll listener rather than an
    // IntersectionObserver band: a fast scroll can jump a thin band
    // entirely, and this always lands on some step. Four rect reads per
    // scroll event is cheap, and React skips the render when the index
    // hasn't changed.
    const pick = () => {
      const mid = window.innerHeight / 2
      let best = 0, bestDist = Infinity
      refs.current.forEach((el, i) => {
        if (!el) return
        const r = el.getBoundingClientRect()
        const d = Math.abs(r.top + r.height / 2 - mid)
        if (d < bestDist) { bestDist = d; best = i }
      })
      setActive(best)
    }
    pick()
    window.addEventListener('scroll', pick, { passive: true })
    window.addEventListener('resize', pick)
    return () => {
      window.removeEventListener('scroll', pick)
      window.removeEventListener('resize', pick)
    }
  }, [])

  return (
    <section id="how" className="sr" aria-labelledby="how-title">
      <div className="sectionhead2">
        <h2 id="how-title">How it works</h2>
        <p className="sub">From a product name to two scores you can check.</p>
      </div>

      <div className="sr-grid">
        <div className="sr-steps">
          {STEPS.map((s, i) => (
            <div key={s.tag} ref={el => { refs.current[i] = el }} data-i={i}
                 className={`sr-step ${i === active ? 'on' : ''}`}>
              <div className="sr-tag">{String(i + 1).padStart(2, '0')} {s.tag}</div>
              <h3>{s.title}</h3>
              <p>{s.body}</p>
              <div className="sr-inline card">{s.panel}</div>
            </div>
          ))}
        </div>

        <div className="sr-stick" aria-hidden="true">
          <div className="sr-frame card">
            {STEPS.map((s, i) => (
              <div key={s.tag} className={`sr-panel ${i === active ? 'on' : ''}`}>
                <div className="sr-panelhead">{s.tag}</div>
                {s.panel}
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  )
}
