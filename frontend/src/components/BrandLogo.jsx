import { useEffect, useId, useRef, useState } from 'react'
import { useReducedMotion } from 'motion/react'
import { ShieldLogo } from '../Shader.jsx'

// The brand in the top bar: mark + "Truthified", with the squiggly-text
// effect used as a meaning, not a decoration. On load both start
// hand-drawn and wobbly (noisy reviews) and settle into clean, still lines
// in about a second (the truth); hovering stirs them up again, and they
// settle when the pointer leaves. At rest there is no filter at all, so the
// logo is exactly as crisp as a plain SVG. prefers-reduced-motion: always
// at rest.
//
// Same technique as components/SquigglyText.jsx: an SVG turbulence +
// displacement filter, re-seeded each step so the wobble "boils".

const SETTLE = [3.2, 2.6, 2.1, 1.6, 1.1, 0.6, 0]  // displacement per step, loudest first
const STEP_MS = 110
const HOVER_SCALE = 1.8

export function BrandLogo({ size = 28, label = 'Truthified' }) {
  const reduced = useReducedMotion()
  const id = `brand-${useId().replace(/[:_]/g, '')}`
  const [scale, setScale] = useState(reduced ? 0 : SETTLE[0])
  const [seed, setSeed] = useState(1)
  const timer = useRef(null)

  const stop = () => { clearInterval(timer.current); timer.current = null }

  const settle = () => {
    stop()
    if (reduced) { setScale(0); return }
    let i = 0
    timer.current = setInterval(() => {
      i += 1
      setSeed(s => s + 1)
      setScale(SETTLE[Math.min(i, SETTLE.length - 1)])
      if (i >= SETTLE.length - 1) stop()
    }, STEP_MS)
  }

  const stir = () => {
    if (reduced) return
    stop()
    setScale(HOVER_SCALE)
    timer.current = setInterval(() => setSeed(s => s + 1), STEP_MS)
  }

  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { settle(); return stop }, [reduced])

  const active = scale > 0
  return (
    <span className="brand" onMouseEnter={stir} onMouseLeave={settle} aria-label={label}>
      <svg className="brand-defs" aria-hidden="true">
        <filter id={id} x="-15%" y="-15%" width="130%" height="130%">
          <feTurbulence type="fractalNoise" baseFrequency="0.035" numOctaves="2" seed={seed} result="noise" />
          <feDisplacementMap in="SourceGraphic" in2="noise" scale={scale}
                             xChannelSelector="R" yChannelSelector="G" />
        </filter>
      </svg>
      <ShieldLogo size={size} filter={active ? `url(#${id})` : undefined} />
      <span className="brand-word" aria-hidden="true" style={active ? { filter: `url(#${id})` } : undefined}>
        {label}
      </span>
    </span>
  )
}
