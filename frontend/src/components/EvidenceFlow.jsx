import { useLayoutEffect, useRef, useState } from 'react'
import { useReducedMotion } from 'motion/react'
import { Icon } from './icons.jsx'

// "How Truthified checks the evidence": the whole pipeline, drawn in the
// order the code actually runs it (src/api/services._assess_events, then
// src/trust/score.compute_trust_score):
//
//   1 Collect live    Amazon.in, Reddit, YouTube comments, then the creators'
//                     own spoken reviews (demo.collect_transcript_units);
//                     24 h per product and source; repeated text removed.
//   2 Read            every review is analysed -- nothing is dropped here:
//                     sentiment, feature sentiment (DeBERTa ABSA), fake-review
//                     signals, reviewer record, declared sponsorship, relevance.
//   3 Set aside       the credible subset: likely fakes, paid promotion and
//                     off-topic posts are left out (factors.credible_subset).
//                     How DETAILED a review is (informativeness) is shown in
//                     Evidence but never drops a review, so it is not here.
//   4 Six checks      f1..f6 on what is left.
//   Gate              20+ credible reviews, 10+ from one source, 3+ checks
//                     computable -- else no score, with the reason.
//   Review Trust      0-100, band, 2,000-sample bootstrap range, per-check
//                     contributions. Then, only for a scored product: the
//                     Product Score (+ expert reviews and spec sheets,
//                     fact-checked, src/intelligence/verdict.py), the Evidence
//                     tab and the Ask chat.
//
// Laid out once on a fixed 1240 x 545 stage and scaled as a whole to the
// width available, so boxes, text and wires can never drift apart. Below
// 900px it becomes a vertical list (.pf-stack) instead.

const W = 1240
const H = 545

function AmazonMark() {
  return (
    <svg viewBox="0 0 32 32" width="24" height="24" aria-hidden="true">
      <text x="16" y="19" textAnchor="middle" fontFamily="Arial, Helvetica, sans-serif"
            fontSize="18" fontWeight="700" style={{ fill: 'var(--label)' }}>a</text>
      <path d="M8 22.5c4.8 2.6 11.2 2.6 16 0" fill="none" stroke="#FF9900" strokeWidth="2.2" strokeLinecap="round" />
      <path d="M21.6 21.2l2.6 1.2-.9 2.6" fill="none" stroke="#FF9900" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

function RedditMark() {
  return (
    <svg viewBox="0 0 32 32" width="24" height="24" aria-hidden="true">
      <circle cx="16" cy="16" r="14" fill="#FF4500" />
      <ellipse cx="16" cy="18" rx="8" ry="5.6" fill="#fff" />
      <circle cx="13" cy="17.4" r="1.3" fill="#FF4500" />
      <circle cx="19" cy="17.4" r="1.3" fill="#FF4500" />
      <path d="M13.2 20.3c1.6 1 4 1 5.6 0" fill="none" stroke="#FF4500" strokeWidth="1" strokeLinecap="round" />
      <path d="M16 12.4l1.2-4.2 3.4.8" fill="none" stroke="#fff" strokeWidth="1.2" strokeLinecap="round" />
      <circle cx="21.4" cy="9.2" r="1.4" fill="#fff" />
    </svg>
  )
}

function YouTubeMark({ lines = false }) {
  return (
    <svg viewBox="0 0 32 32" width="24" height="24" aria-hidden="true">
      <rect x="3" y={lines ? 5 : 8} width="26" height="17" rx="5" fill="#FF0000" />
      <path d={lines ? 'M13.5 9.5v8l6.5-4z' : 'M13.5 12.5v8l6.5-4z'} fill="#fff" />
      {lines && <path d="M6 26h20M9 29h14" stroke="#86868B" strokeWidth="1.6" strokeLinecap="round" />}
    </svg>
  )
}

const stroke = { fill: 'none', stroke: 'currentColor', strokeWidth: 1.8, strokeLinecap: 'round', strokeLinejoin: 'round' }
const Glyph = {
  collect: <svg viewBox="0 0 24 24" width="22" height="22" {...stroke} aria-hidden="true"><ellipse cx="12" cy="6" rx="7" ry="2.8" /><path d="M5 6v12c0 1.5 3.1 2.8 7 2.8s7-1.3 7-2.8V6M5 12c0 1.5 3.1 2.8 7 2.8s7-1.3 7-2.8" /></svg>,
  read: <svg viewBox="0 0 24 24" width="22" height="22" {...stroke} aria-hidden="true"><circle cx="10.5" cy="10.5" r="6" /><path d="M15 15l5 5" /></svg>,
  setAside: <Icon.filter size={22} />,
  checks: <svg viewBox="0 0 24 24" width="22" height="22" {...stroke} aria-hidden="true"><path d="M5 20v-8M10 20V6M15 20v-9M20 20V9" /></svg>,
  gate: <svg viewBox="0 0 24 24" width="22" height="22" {...stroke} aria-hidden="true"><path d="M12 4v16M7 20h10M5 8h14M5 8l-2.5 5.5h5zM19 8l-2.5 5.5h5z" /></svg>,
  refuse: <svg viewBox="0 0 24 24" width="22" height="22" {...stroke} aria-hidden="true"><circle cx="12" cy="12" r="8.5" /><path d="M6 6l12 12" /></svg>,
  trust: <svg viewBox="0 0 24 24" width="24" height="24" {...stroke} aria-hidden="true"><path d="M12 3l7.5 3v5.5c0 4.5-3.2 8.3-7.5 9.5-4.3-1.2-7.5-5-7.5-9.5V6z" /><path d="M8.5 12l2.5 2.5 4.5-5" /></svg>,
  product: <Icon.check size={22} />,
  evidence: <svg viewBox="0 0 24 24" width="22" height="22" {...stroke} aria-hidden="true"><rect x="4" y="3.5" width="12" height="16" rx="2.5" /><path d="M7.5 8h5M7.5 11.5h3" /><circle cx="16" cy="15.5" r="3.2" /><path d="M18.4 17.9l2.3 2.3" /></svg>,
  ask: <svg viewBox="0 0 24 24" width="22" height="22" {...stroke} aria-hidden="true"><path d="M5 5h14a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-7l-4 3v-3H5a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2z" /><path d="M8 10h8M8 13h5" /></svg>,
}

const SOURCES = [
  { mark: <AmazonMark />, name: 'Amazon.in reviews' },
  { mark: <RedditMark />, name: 'Reddit threads' },
  { mark: <YouTubeMark />, name: 'YouTube comments' },
  { mark: <YouTubeMark lines />, name: 'YouTube creator reviews', sub: 'what the video says' },
]
const COLLECT_NOTE = 'Kept 24 hours per product and source. Repeated text removed.'

// The steps between collection and the score, in pipeline order.
const STEPS = [
  { id: 'read', n: 2, title: 'Read every review', glyph: Glyph.read, x: 236, y: 30, w: 196, h: 320,
    items: ['Sentiment', 'Sentiment per feature', 'Signs of fakes: copied text, rating mismatch, bursts',
            'Reviewer track record', 'Declared sponsorship', 'On topic or not'],
    foot: 'Nothing is dropped yet.' },
  { id: 'aside', n: 3, title: 'Set aside', glyph: Glyph.setAside, x: 462, y: 85, w: 164, h: 210,
    items: ['Likely fakes', 'Paid promotion', 'Off-topic posts'],
    foot: 'What is left are the credible reviews.' },
  { id: 'checks', n: 4, title: 'Six checks', glyph: Glyph.checks, x: 656, y: 30, w: 200, h: 320,
    items: ['Authenticity', 'Reviewer credibility', 'Sponsorship independence', 'Cross-platform agreement',
            'Temporal consistency', 'Evidence sufficiency'],
    foot: 'Run on the credible reviews only.' },
]

const GATE = { x: 936, y: 190, title: 'Enough credible evidence?',
               rule: '20+ credible reviews, 10+ from one source, 3+ checks' }

const REFUSE = { x: 1034, y: 10, w: 206, h: 76, title: 'No score',
                 body: 'The page says why, instead of guessing.' }

const TRUST = { x: 1034, y: 100, w: 206, h: 186, title: 'Review Trust',
                items: ['Score 0 to 100, with its band', 'Likely range from 2,000 resamples', 'What each check added'] }

const OUTPUTS = [
  { id: 'ask', title: 'Ask', glyph: Glyph.ask, x: 236, w: 300,
    body: 'Answers from the credible reviews and the spec sheet, citing what they used.' },
  { id: 'evidence', title: 'Evidence', glyph: Glyph.evidence, x: 586, w: 300,
    body: 'Every review, and whether it counted. Open any check to see the reviews behind it.' },
  { id: 'product', title: 'Product Score', tag: 'Experimental', glyph: Glyph.product, x: 936, w: 304,
    body: 'Credible reviews plus expert reviews and spec sheets, kept only where two sources agree, then scored by category.' },
]
const OUT_Y = 376
const OUT_H = 132

const NOTE = 'Runs live for each product. A first check takes about 2 to 5 minutes; the same product again within a day is faster.'

// Wires, each drawn in the direction the evidence moves, so the travelling
// dots do too. Arrowheads mark where a wire enters the next step.
const ROWS_Y = [106, 160, 214, 268]  // centres of the four .pf-src rows, measured
const WIRES = [
  ...ROWS_Y.map(y => `M200 ${y} H216 V190`),
  'M216 190 H236',
  'M432 190 H462',
  'M626 190 H656',
  'M856 190 H868',
  'M1004 190 H1034',          // yes
  'M936 122 V48 H1034',       // no
  'M1137 286 V356 H386 V376',
  'M736 356 V376',
  'M1088 356 V376',
]
const ARROWS_RIGHT = [[236, 190], [462, 190], [656, 190], [868, 190], [1034, 190], [1034, 48]]
const ARROWS_DOWN = [[386, 376], [736, 376], [1088, 376]]

const pct = (v, total) => `${(v / total) * 100}%`
const box = (x, y, w, h) => ({ left: pct(x, W), top: pct(y, H), width: pct(w, W), height: pct(h, H) })

function StepCard({ s }) {
  return (
    <div className="pf-card" style={box(s.x, s.y, s.w, s.h)}>
      <div className="pf-head"><span className="pf-glyph">{s.glyph}</span><span className="pf-n">{s.n}</span></div>
      <h3>{s.title}</h3>
      <ul>{s.items.map(i => <li key={i}>{i}</li>)}</ul>
      {s.foot && <p className="pf-foot">{s.foot}</p>}
    </div>
  )
}

export function EvidenceFlow() {
  const reduced = useReducedMotion()
  // Measured before first paint, so the unscaled stage never shows, then
  // again whenever the width changes.
  const canvasRef = useRef(null)
  const [scale, setScale] = useState(1)
  useLayoutEffect(() => {
    const el = canvasRef.current
    if (!el) return
    const fit = () => setScale(Math.min(1, el.clientWidth / W))
    fit()
    window.addEventListener('resize', fit)
    const ro = 'ResizeObserver' in window ? new ResizeObserver(fit) : null
    ro?.observe(el)
    return () => { window.removeEventListener('resize', fit); ro?.disconnect() }
  }, [])

  return (
    <section className="flow" aria-labelledby="flow-title">
      <div className="sectionhead2">
        <h2 id="flow-title">How Truthified checks the evidence</h2>
        <p className="sub">The same steps for every product, in this order. Doubtful reviews are set aside before
          anything is scored, and without enough evidence nothing is scored at all.</p>
      </div>

      <div className="pf-canvas" ref={canvasRef} style={{ height: H * scale }} role="img"
           aria-label="Step 1: Amazon.in reviews, Reddit threads, YouTube comments and YouTube creator reviews are collected live. Step 2: every review is read for sentiment, signs of fakes, reviewer record, sponsorship and relevance. Step 3: likely fakes, paid promotion and off-topic posts are set aside. Step 4: six checks run on the credible reviews. With too little credible evidence there is no score and the page says why; otherwise the Review Trust score is given, followed by the Product Score, the Evidence view and the Ask chat.">
        <div className="pf-stage" style={{ transform: `scale(${scale})` }}>
          <svg className="pf-wires" viewBox={`0 0 ${W} ${H}`} aria-hidden="true">
            {WIRES.map((d, i) => (
              <g key={d}>
                <path d={d} className="pf-wire" />
                {!reduced && (
                  <circle r="3.5" className="pf-dot">
                    <animateMotion dur={`${2.6 + (i % 3) * 0.5}s`} begin={`${(i * 0.37) % 2.2}s`}
                                   repeatCount="indefinite" path={d} />
                  </circle>
                )}
              </g>
            ))}
            {ARROWS_RIGHT.map(([x, y]) => (
              <path key={`r${x}-${y}`} className="pf-arrow" d={`M${x - 8} ${y - 5} L${x - 1} ${y} L${x - 8} ${y + 5}`} />
            ))}
            {ARROWS_DOWN.map(([x, y]) => (
              <path key={`d${x}-${y}`} className="pf-arrow" d={`M${x - 5} ${y - 8} L${x} ${y - 1} L${x + 5} ${y - 8}`} />
            ))}
            <text x="946" y="40" className="pf-branch">No</text>
            <text x="1008" y="180" className="pf-branch">Yes</text>
          </svg>

          <div className="pf-card pf-sources" style={box(0, 10, 200, 360)}>
            <div className="pf-head"><span className="pf-glyph">{Glyph.collect}</span><span className="pf-n">1</span></div>
            <h3>Collect live</h3>
            {SOURCES.map(s => (
              <div key={s.name} className="pf-src">
                <span className="pf-srcmark">{s.mark}</span>
                <span>{s.name}{s.sub && <small>{s.sub}</small>}</span>
              </div>
            ))}
            <p className="pf-foot">{COLLECT_NOTE}</p>
          </div>

          {STEPS.map(s => <StepCard key={s.id} s={s} />)}

          <div className="pf-gate" style={{ left: pct(GATE.x, W), top: pct(GATE.y, H) }}>
            <span className="pf-diamond" />
            <div className="pf-gatetext"><span className="pf-glyph">{Glyph.gate}</span>{GATE.title}</div>
          </div>
          <p className="pf-gaterule" style={{ left: pct(GATE.x, W), top: pct(GATE.y + 84, H) }}>{GATE.rule}</p>

          <div className="pf-card pf-refuse" style={box(REFUSE.x, REFUSE.y, REFUSE.w, REFUSE.h)}>
            <span className="pf-glyph">{Glyph.refuse}</span>
            <div><h3>{REFUSE.title}</h3><p>{REFUSE.body}</p></div>
          </div>

          <div className="pf-card pf-trust" style={box(TRUST.x, TRUST.y, TRUST.w, TRUST.h)}>
            <div className="pf-head"><span className="pf-glyph">{Glyph.trust}</span></div>
            <h3>{TRUST.title}</h3>
            <ul>{TRUST.items.map(i => <li key={i}>{i}</li>)}</ul>
          </div>

          {OUTPUTS.map(o => (
            <div key={o.id} className={`pf-card pf-out ${o.id}`} style={box(o.x, OUT_Y, o.w, OUT_H)}>
              <span className="pf-glyph">{o.glyph}</span>
              <div>
                <h3>{o.title}{o.tag && <span className="pf-tag">{o.tag}</span>}</h3>
                <p>{o.body}</p>
              </div>
            </div>
          ))}

          <p className="pf-note" style={box(0, 384, 200, 120)}>{NOTE}</p>
        </div>
      </div>

      {/* Phone layout: the same steps as a vertical list. */}
      <ol className="pf-stack" aria-hidden="true">
        <li className="pf-card">
          <h3><span className="pf-n">1</span>Collect live</h3>
          <ul>{SOURCES.map(s => <li key={s.name}>{s.name}</li>)}</ul>
          <p className="pf-foot">{COLLECT_NOTE}</p>
        </li>
        {STEPS.map(s => (
          <li key={s.id} className="pf-card">
            <h3><span className="pf-n">{s.n}</span>{s.title}</h3>
            <ul>{s.items.map(i => <li key={i}>{i}</li>)}</ul>
            {s.foot && <p className="pf-foot">{s.foot}</p>}
          </li>
        ))}
        <li className="pf-card pf-gatecard">
          <h3>{GATE.title}</h3>
          <p>{GATE.rule}.</p>
          <p><b>If not:</b> no score. {REFUSE.body}</p>
        </li>
        <li className="pf-card pf-trust">
          <h3>{TRUST.title}</h3>
          <ul>{TRUST.items.map(i => <li key={i}>{i}</li>)}</ul>
        </li>
        {[...OUTPUTS].reverse().map(o => (
          <li key={o.id} className="pf-card">
            <h3>{o.title}{o.tag && <span className="pf-tag">{o.tag}</span>}</h3>
            <p>{o.body}</p>
          </li>
        ))}
      </ol>
    </section>
  )
}
