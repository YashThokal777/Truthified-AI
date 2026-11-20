import { memo, useEffect, useMemo, useRef, useState } from 'react'
import { motion, useReducedMotion } from 'motion/react'

// Aceternity's text-flipping-board (a split-flap departures board), ported
// to plain JSX and CSS (.fb-* in index.css). Changes from the original:
// the random accent flaps use the app's own blue, green and orange instead
// of a rainbow that included violet; under prefers-reduced-motion each
// cell shows its final letter straight away, with no scramble.

const FLAP_CHARS = " ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$()-+&=;:'\"%,./?"
const ROWS = 4
const COLS = 22
const COL_DELAY = 30
const ROW_DELAY = 20
const STEP_MS = 55
const FLIP_S = 0.35
const ACCENTS = ['blue', 'green', 'orange']

const FlapCell = memo(function FlapCell({ target, delay, reduced }) {
  const [cur, setCur] = useState(' ')
  const [prev, setPrev] = useState(' ')
  const [flipId, setFlipId] = useState(0)
  const [accent, setAccent] = useState(null)
  const curRef = useRef(' ')
  const tgtRef = useRef(null)
  const timers = useRef([])

  useEffect(() => {
    timers.current.forEach(clearTimeout)
    timers.current = []
    const next = FLAP_CHARS.includes(target.toUpperCase()) ? target.toUpperCase() : ' '
    if (next === tgtRef.current) return
    tgtRef.current = next
    if (reduced) {
      curRef.current = next
      setCur(next); setAccent(null)
      return
    }
    if (next === ' ' && curRef.current === ' ') return
    const count = next === ' ' ? 8 + Math.floor(Math.random() * 8) : 20 + Math.floor(Math.random() * 12)
    const step = i => {
      const last = i === count
      const ch = last ? next : FLAP_CHARS[1 + Math.floor(Math.random() * (FLAP_CHARS.length - 1))]
      setPrev(curRef.current)
      curRef.current = ch
      setCur(ch)
      setAccent(!last && Math.random() < 0.1 ? ACCENTS[Math.floor(Math.random() * ACCENTS.length)] : null)
      setFlipId(n => n + 1)
      if (!last) timers.current.push(setTimeout(() => step(i + 1), STEP_MS))
    }
    timers.current.push(setTimeout(() => step(1), delay))
    return () => { timers.current.forEach(clearTimeout); timers.current = []; tgtRef.current = null }
  }, [target, delay, reduced])

  const show = cur === ' ' ? ' ' : cur
  const showPrev = prev === ' ' ? ' ' : prev
  return (
    <div className={`fb-cell ${accent ? `fb-${accent}` : ''}`}>
      <div className="fb-half fb-top"><span>{show}</span></div>
      <div className="fb-half fb-bottom"><span>{show}</span></div>
      {flipId > 0 && !reduced && (
        <motion.div key={flipId} className="fb-half fb-top fb-flap"
                    initial={{ rotateX: 0 }} animate={{ rotateX: -100 }}
                    transition={{ duration: FLIP_S, ease: [0.55, 0.055, 0.675, 0.19] }}>
          <span>{showPrev}</span>
        </motion.div>
      )}
      <div className="fb-seam" />
    </div>
  )
})

function layout(text) {
  const lines = []
  for (const para of text.split('\n')) {
    let line = ''
    for (const word of para.split(/\s+/).filter(Boolean)) {
      if (!line) line = word.slice(0, COLS)
      else if (line.length + 1 + word.length <= COLS) line += ` ${word}`
      else { lines.push(line); line = word.slice(0, COLS) }
    }
    lines.push(line)
  }
  const grid = Array.from({ length: ROWS }, () => Array(COLS).fill(' '))
  const shown = lines.slice(0, ROWS)
  const top = Math.floor((ROWS - shown.length) / 2)
  shown.forEach((l, i) => {
    const left = Math.floor((COLS - l.length) / 2)
    ;[...l].forEach((ch, c) => { grid[top + i][left + c] = ch })
  })
  return grid
}

// Cycles through `messages` every `interval` ms, only while on screen.
export function FlipBoard({ messages, interval = 6000, label }) {
  const reduced = useReducedMotion()
  const [idx, setIdx] = useState(0)
  const [visible, setVisible] = useState(false)
  const ref = useRef(null)

  useEffect(() => {
    const el = ref.current
    if (!el) return
    if (!('IntersectionObserver' in window)) { setVisible(true); return }
    const io = new IntersectionObserver(([e]) => setVisible(e.isIntersecting), { threshold: 0.3 })
    io.observe(el)
    return () => io.disconnect()
  }, [])

  useEffect(() => {
    if (!visible || messages.length < 2) return
    const id = setInterval(() => setIdx(i => (i + 1) % messages.length), interval)
    return () => clearInterval(id)
  }, [visible, messages.length, interval])

  const text = visible ? messages[idx] : ''
  const grid = useMemo(() => layout(text), [text])

  return (
    <div className="fb" ref={ref} role="img" aria-label={label || messages.join('. ')}>
      <div className="fb-grid" aria-hidden="true">
        {grid.map((row, r) => row.map((ch, c) => (
          <FlapCell key={`${r}-${c}`} target={ch} delay={c * COL_DELAY + r * ROW_DELAY} reduced={reduced} />
        )))}
      </div>
    </div>
  )
}
