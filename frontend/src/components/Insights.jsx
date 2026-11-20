import { useState, useEffect } from 'react'
import { Icon } from './icons.jsx'
import { asinQs } from '../routes.js'

// GET /api/product/{id}/insights -- src/intelligence/insights.py. Display
// only: none of these sections changes the Trust Score or Product Score.
// Each section renders only when its model is installed and it found
// something, so a missing model costs one section and never shows an
// empty box.
export function Insights({ productId, title, refused, onPick }) {
  const [d, setD] = useState(null)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    if (refused) return
    let ok = true
    setD(null); setFailed(false)
    fetch(`/api/product/${productId}/insights?title=${encodeURIComponent(title)}${asinQs()}`)
      .then(r => { if (!r.ok) throw new Error(r.status); return r.json() })
      .then(x => ok && setD(x))
      .catch(() => ok && setFailed(true))
    return () => { ok = false }
  }, [productId, title, refused])

  if (refused || failed) return null
  if (!d) {
    return (
      <p className="smallnote" aria-busy="true">
        <Icon.info size={14} /> Reading the review text for topics and unusual patterns...
      </p>
    )
  }

  return (
    <>
      <Topics t={d.topics} />
      <Similar s={d.similar} onPick={onPick} />
      <Unusual a={d.anomalies} />
      <Sarcasm s={d.sarcasm} />
      <Languages l={d.languages} />
    </>
  )
}

const cap = s => (s ? s[0].toUpperCase() + s.slice(1) : s)
const reviews = n => `${n} ${n === 1 ? 'review' : 'reviews'}`

// Clause-level verdict from src/intelligence/aspect_discovery.py: how the
// topic's own sentences read, not the mood of the whole reviews.
const TOPIC_VERDICT = {
  mostly_positive: ['ok', 'Mostly liked'],
  mixed: ['', 'Mixed'],
  mostly_negative: ['warn', 'Mostly complaints'],
  few_opinions: ['', 'Mentioned, few opinions'],
}

function TopicRow({ x }) {
  const [tone, word] = TOPIC_VERDICT[x.sentiment?.verdict] || ['', null]
  const quotes = [
    x.quote_positive && ['+', x.quote_positive],
    x.quote_negative && ['−', x.quote_negative],
  ].filter(Boolean)
  if (!quotes.length && x.quotes?.[0]) quotes.push(['', x.quotes[0]])
  return (
    <div className="row static topicrow">
      <span className="grow">
        <span className="rowtitle">{cap(x.label)}</span>
        {quotes.map(([mark, q]) => (
          <span className="rowsub topicquote" key={q}>
            {mark && <b className={mark === '+' ? 'tone-green' : 'tone-orange'}>{mark}</b>} “{q}”
          </span>
        ))}
      </span>
      <span className="vstack-end">
        {word && <span className={`badge ${tone}`}>{word}</span>}
        <span className="rowsub">{reviews(x.n_reviews)}</span>
      </span>
    </div>
  )
}

function Topics({ t }) {
  if (!t?.available || !t.topics?.length) return null
  const scored = t.topics.filter(x => x.known_aspect)
  const other = t.topics.filter(x => !x.known_aspect)
  return (
    <section>
      <div className="sechead">
        <h2>What reviewers talk about</h2>
        <span className="aside">Grouped by meaning, not keywords</span>
      </div>
      {other.length > 0 && (
        <>
          <div className="hlgrouphead" style={{ margin: '4px 0 8px' }}>Other things reviewers mention</div>
          <div className="list">{other.map(x => <TopicRow x={x} key={x.label} />)}</div>
        </>
      )}
      {scored.length > 0 && (
        <>
          <div className="hlgrouphead" style={{ margin: '18px 0 8px' }}>Features we already score</div>
          <div className="list">
            {scored.map(x => <TopicRow x={x} key={x.label} />)}
          </div>
        </>
      )}
      <p className="smallnote" style={{ marginTop: 12 }}>
        <Icon.info size={14} />
        <span>
          Found by grouping {t.n_clauses} sentences from trusted reviews by meaning. Liked or
          complained about is judged sentence by sentence, so a happy review that complains
          about one thing counts as a complaint for that topic.
        </span>
      </p>
    </section>
  )
}

function Similar({ s, onPick }) {
  if (!s?.available || !s.items?.length) return null
  return (
    <section>
      <div className="sechead">
        <h2>Described the same way</h2>
        <span className="aside">Products you checked with similar feature scores</span>
      </div>
      <div className="list">
        {s.items.map(it => (
          <button className="row" key={it.product_id} onClick={() => onPick?.(it.product_id, it.title)}>
            <span className="grow">
              <span className="rowtitle clamp1">{it.title}</span>
              <span className="rowsub">
                Closest on {it.most_alike_on.map(k => k.replace(/_/g, ' ')).join(' and ')},
                compared on {it.shared_aspects} features
              </span>
            </span>
            <span className="badge">{Math.round(it.similarity * 100)}% alike</span>
            <Icon.chevronRight size={16} className="faint" />
          </button>
        ))}
      </div>
    </section>
  )
}

function Unusual({ a }) {
  if (!a?.available || !a.flagged?.length) return null
  const rho = a.agreement?.spearman
  return (
    <section>
      <div className="sechead">
        <h2>Reviews that stand out</h2>
        <span className="aside">{a.n_flagged} of {a.n_units} reviews</span>
      </div>
      <div className="list">
        {a.flagged.slice(0, 5).map((f, i) => (
          <div className="row static" key={i}>
            <span className="grow">
              <span className="rowtitle clamp2">“{f.text}”</span>
              {f.why?.length > 0 && <span className="rowsub">{cap(f.why.join('; '))}</span>}
            </span>
          </div>
        ))}
      </div>
      <p className="smallnote" style={{ marginTop: 12 }}>
        <Icon.info size={14} />
        <span>
          Each review is compared with other reviews from the same site on
          signals such as duplicated or garbled text, stars that contradict the
          words, brand-new accounts and review bursts. A review is shown only
          when one of those actually holds. Unusual is not the same as fake,
          and these reviews still count in the scores.
          {rho != null && ` Rank agreement with the fabrication check: ${rho.toFixed(2)} over ${reviews(a.agreement.n)}.`}
        </span>
      </p>
    </section>
  )
}

function Sarcasm({ s }) {
  if (!s?.available || !s.flagged?.length) return null
  return (
    <section>
      <div className="sechead">
        <h2>Probably sarcastic</h2>
        <span className="aside">Read as positive, likely meant as a complaint</span>
      </div>
      <div className="list">
        {s.flagged.slice(0, 5).map((f, i) => (
          <div className="row static" key={i}>
            <span className="grow">
              <span className="rowtitle clamp2">“{f.text}”</span>
              <span className="rowsub">{cap(f.evidence)}</span>
            </span>
          </div>
        ))}
      </div>
      <p className="smallnote" style={{ marginTop: 12 }}>
        <Icon.info size={14} />
        <span>
          Flagged when an irony model is confident and the review also has a low
          star rating or a complaint, or when it praises the product while
          reporting an early failure. Their sentiment is not changed in the
          scores yet.
        </span>
      </p>
    </section>
  )
}

const LANG_NAME = { en: 'English', hi: 'Hindi', hinglish: 'Hinglish', unknown: 'Too short to tell',
  ta: 'Tamil', te: 'Telugu', bn: 'Bengali', mr: 'Marathi', ur: 'Urdu', es: 'Spanish',
  fr: 'French', de: 'German', pt: 'Portuguese', id: 'Indonesian', ar: 'Arabic' }

function Languages({ l }) {
  if (!l?.available || !l.n_non_english) return null
  const r = l.rescored
  return (
    <section>
      <div className="sechead">
        <h2>Reviews not in English</h2>
        <span className="aside">{reviews(l.n_non_english)}</span>
      </div>
      <div className="card">
        <div className="chips">
          {Object.entries(l.counts).map(([k, n]) => (
            <span className="badge" key={k}>{LANG_NAME[k] || k.toUpperCase()}: {n}</span>
          ))}
        </div>
        {r?.available && (
          <p className="muted" style={{ fontSize: 15, marginTop: 14 }}>
            A multilingual sentiment model reads {r.n_changed} of them differently
            from the English model.
            {!r.applied_to_score && ' The scores still use the English reading for now.'}
          </p>
        )}
      </div>
    </section>
  )
}
