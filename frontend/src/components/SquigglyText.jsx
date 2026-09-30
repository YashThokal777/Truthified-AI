import { useId, useMemo } from 'react'
import { motion, useReducedMotion, useTime, useTransform } from 'motion/react'

// Aceternity's squiggly-text, ported to plain JSX (no Tailwind/cn): the
// text is pushed through one of `steps` SVG turbulence filters, switching
// every `stepDuration` ms, so the letters look hand-drawn and alive.
// Under prefers-reduced-motion it renders as ordinary text.
export function SquigglyText({ children, steps = 5, stepDuration = 90, scale = [2, 3],
                               baseFrequency = 0.02, numOctaves = 3, className, style }) {
  const reduced = useReducedMotion()
  const safeId = useId().replace(/[:_]/g, '')
  const filterId = i => `squiggly-${safeId}-${i}`
  const filters = useMemo(() => Array.from({ length: steps }, (_, i) => `url(#${filterId(i)})`),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [steps, safeId])
  const time = useTime()
  const filter = useTransform(time, t => filters[Math.floor(t / stepDuration) % filters.length])
  const scaleAt = i => (Array.isArray(scale) ? scale[i % scale.length] : scale)

  if (reduced) return <span className={className} style={style}>{children}</span>

  return (
    <motion.span className={className} style={{ display: 'inline-block', filter, ...style }}>
      <svg aria-hidden="true" style={{ position: 'absolute', width: 0, height: 0, overflow: 'hidden' }}>
        <defs>
          {Array.from({ length: steps }).map((_, i) => (
            <filter id={filterId(i)} key={i}>
              <feTurbulence baseFrequency={baseFrequency} numOctaves={numOctaves} result="noise" seed={i} />
              <feDisplacementMap in="SourceGraphic" in2="noise" scale={scaleAt(i)} />
            </filter>
          ))}
        </defs>
      </svg>
      {children}
    </motion.span>
  )
}
