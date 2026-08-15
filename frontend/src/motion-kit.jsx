import { useRef, useState } from 'react'
import { motion, useReducedMotion, animate } from 'motion/react'

// Shared spring: critically damped (no overshoot) per the apple-design skill --
// these are scroll reveals, not flicks, so nothing here earns bounce.
const SPRING = { type: 'spring', damping: 1, stiffness: 170, mass: 0.9 }
const EASE = [0.2, 0.7, 0.3, 1] // the curve already used by ScoreRing/.fbar in index.css

const TAGS = { div: motion.div, section: motion.section, h1: motion.h1, h2: motion.h2, span: motion.span }

// Reveal-on-scroll. Fires once, animates from the presentation value (opacity
// 0 / offset), and collapses to a plain fade under prefers-reduced-motion --
// no slide, no spring, per the skill's reduced-motion rule.
export function Reveal({ children, as = 'div', delay = 0, y = 22, className, ...rest }) {
  const reduced = useReducedMotion()
  const Tag = TAGS[as] || motion.div
  const initial = reduced ? { opacity: 0 } : { opacity: 0, y }
  const show = reduced ? { opacity: 1 } : { opacity: 1, y: 0 }
  return (
    <Tag
      className={className}
      initial={initial}
      whileInView={show}
      viewport={{ once: true, amount: 0.35, margin: '0px 0px -10% 0px' }}
      transition={reduced ? { duration: 0.25 } : { ...SPRING, delay }}
      {...rest}
    >
      {children}
    </Tag>
  )
}

// Stagger container + item -- for factor-card grids and similar groups. Each
// child settles a beat after the last, rather than all arriving at once.
export function Stagger({ children, className, gap = 0.08, ...rest }) {
  const reduced = useReducedMotion()
  return (
    <motion.div
      className={className}
      initial="hidden"
      whileInView="show"
      viewport={{ once: true, amount: 0.2 }}
      variants={{ hidden: {}, show: { transition: { staggerChildren: reduced ? 0 : gap } } }}
      {...rest}
    >
      {children}
    </motion.div>
  )
}

export function StaggerItem({ children, className, y = 18, ...rest }) {
  const reduced = useReducedMotion()
  const variants = reduced
    ? { hidden: { opacity: 0 }, show: { opacity: 1, transition: { duration: 0.2 } } }
    : { hidden: { opacity: 0, y }, show: { opacity: 1, y: 0, transition: SPRING } }
  return <motion.div className={className} variants={variants} {...rest}>{children}</motion.div>
}

// Counts up once, when scrolled into view. Jumps straight to the final value
// under reduced motion rather than animating it.
export function Counter({ value, format, className, style }) {
  const [display, setDisplay] = useState(0)
  const reduced = useReducedMotion()
  const fired = useRef(false)
  const fmt = format || ((n) => n.toLocaleString())
  return (
    <motion.span
      className={className}
      style={style}
      viewport={{ once: true, amount: 0.6 }}
      onViewportEnter={() => {
        if (fired.current) return
        fired.current = true
        if (reduced) { setDisplay(value); return }
        animate(0, value, { duration: 1.2, ease: EASE, onUpdate: (v) => setDisplay(Math.round(v)) })
      }}
    >
      {fmt(display)}
    </motion.span>
  )
}

export { motion, useReducedMotion }
