import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState } from 'react'
import { motion, useReducedMotion } from 'motion/react'

// Aceternity's gooey-input, ported to plain JSX and CSS (.gooey-* in
// index.css): a "Search" pill that stretches into a field on click, with a
// search-icon bubble that splits off it. The "goo" is an SVG filter (blur,
// then a hard alpha threshold) over both shapes, so they melt together
// while they overlap. Added here: Enter calls onSubmit, Escape closes, and
// reduced motion swaps the spring for an instant change.

function SearchIcon({ size = 16 }) {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeLinecap="round"
         strokeLinejoin="round" strokeWidth={2} width={size} height={size} aria-hidden="true">
      <circle cx="11" cy="11" r="8" /><path d="m21 21-4.3-4.3" />
    </svg>
  )
}

function GooFilter({ id, blur }) {
  return (
    <svg className="gooey-defs" aria-hidden="true">
      <defs>
        <filter id={id} x="-50%" y="-50%" width="200%" height="200%">
          <feGaussianBlur in="SourceGraphic" stdDeviation={blur} result="blur" />
          <feColorMatrix in="blur" type="matrix" values="1 0 0 0 0  0 1 0 0 0  0 0 1 0 0  0 0 0 20 -10" result="goo" />
          <feComposite in="SourceGraphic" in2="goo" operator="atop" />
        </filter>
      </defs>
    </svg>
  )
}

// The landing page's search, built like Aceternity's gooey-input demo at
// hero size: a dark rounded field with the search icon and placeholder; focus it and
// it stretches wide while the icon pops off its left end into its own round
// bubble. The demo's proportions are kept (bubble = pill height, 10px gap
// between them, blur 5): with a gap that size the goo bridges the two only
// WHILE they part, then lets go. The action button sits outside the goo
// filter, as its own button. `input` is the real <input> (the search logic
// stays in Landing.jsx); it opens on focus, so tabbing to it works too.
export function GooeyField({ open, input, button, onSubmit, height = 52,
                             collapsedWidth = 560, gap = 10, blur = 5 }) {
  const reduced = useReducedMotion()
  const filterId = `gooey-field-${useId().replace(/:/g, '')}`
  const spring = reduced ? { duration: 0 } : { type: 'spring', duration: 0.45, bounce: 0.25 }
  const rowRef = useRef(null)
  const btnRef = useRef(null)
  // null until the row is measured: the pill mounts only then, so its
  // first frame already has the right width (no grow-on-load).
  const [room, setRoom] = useState(null)

  // The expanded pill fills the row: row width minus the bubble, the gap
  // and the button. Measured before paint and on every resize.
  useLayoutEffect(() => {
    const fit = () => {
      const row = rowRef.current, btn = btnRef.current
      // On a phone the button wraps onto its own line (see .gfield in
      // index.css), so the field gets the whole row.
      const stacked = window.matchMedia('(max-width: 480px)').matches
      if (row && btn) setRoom(row.clientWidth - (stacked ? 0 : btn.offsetWidth + 12) - (height + gap))
    }
    fit()
    window.addEventListener('resize', fit)
    const ro = 'ResizeObserver' in window ? new ResizeObserver(fit) : null
    if (ro && rowRef.current) ro.observe(rowRef.current)
    return () => { window.removeEventListener('resize', fit); ro?.disconnect() }
  }, [height, gap])

  const expanded = Math.max(140, room ?? 0)
  const collapsed = Math.min(collapsedWidth, Math.max(160, (room ?? 0) + height + gap))

  return (
    <form className="gfield" role="search" onSubmit={onSubmit} ref={rowRef}>
      <GooFilter id={filterId} blur={blur} />
      <div className="gfield-goo" style={{ filter: `url(#${filterId})`, height }}>
        {room != null && <>
        <motion.div className="gfield-pill" initial={false}
                    style={{ height, borderRadius: 14 }}
                    onClick={e => e.currentTarget.querySelector('input')?.focus()}
                    animate={open ? { width: expanded, marginLeft: height + gap }
                                  : { width: collapsed, marginLeft: 0 }}
                    transition={spring}>
          <motion.span className="gfield-icon" aria-hidden="true" initial={false}
                       animate={{ width: open ? 0 : 18, opacity: open ? 0 : 1, marginRight: open ? -10 : 0 }}
                       transition={spring}>
            <SearchIcon />
          </motion.span>
          {input}
        </motion.div>
        <motion.div className="gfield-bubble" aria-hidden="true" initial={false}
                    style={{ width: height, height }}
                    animate={open ? { scale: 1, opacity: 1 } : { scale: 0, opacity: 0 }}
                    transition={spring}>
          <SearchIcon size={20} />
        </motion.div>
        </>}
      </div>
      <span ref={btnRef} className="gfield-action">{button}</span>
    </form>
  )
}

export function GooeyInput({ placeholder = 'Search', label = 'Search', onSubmit,
                             collapsedWidth = 104, expandedWidth = 220, expandedOffset = 48, blur = 5 }) {
  const reduced = useReducedMotion()
  const filterId = `gooey-${useId().replace(/:/g, '')}`
  const inputRef = useRef(null)
  const [open, setOpen] = useState(false)
  const [value, setValue] = useState('')
  const spring = reduced ? { duration: 0 } : { type: 'spring', duration: 0.4, bounce: 0.25 }

  useEffect(() => { if (open) inputRef.current?.focus(); else setValue('') }, [open])

  const submit = useCallback(e => {
    e.preventDefault()
    const v = value.trim()
    if (v) onSubmit?.(v)
  }, [value, onSubmit])

  return (
    <form className="gooey" role="search" onSubmit={submit}>
      <GooFilter id={filterId} blur={blur} />
      <div className="gooey-wrap" style={{ filter: `url(#${filterId})` }}>
        <motion.div className="gooey-pill"
                    initial={false}
                    animate={open ? { width: expandedWidth, marginLeft: expandedOffset }
                                  : { width: collapsedWidth, marginLeft: 0 }}
                    transition={spring}
                    onClick={() => setOpen(true)}>
          {!open && <SearchIcon />}
          <input ref={inputRef} type="search" value={value} aria-label={label}
                 placeholder={open ? 'Product name or link' : placeholder}
                 tabIndex={open ? 0 : -1} readOnly={!open} autoComplete="off" spellCheck="false"
                 onChange={e => setValue(e.target.value)}
                 onKeyDown={e => { if (e.key === 'Escape') setOpen(false) }}
                 onBlur={() => { if (!value) setOpen(false) }} />
          {!open && <button type="button" className="gooey-hit" aria-label={label}
                            onClick={() => setOpen(true)} />}
        </motion.div>
        <motion.div className="gooey-bubble" initial={false}
                    animate={open ? { scale: 1, opacity: 1 } : { scale: 0, opacity: 0 }}
                    transition={spring} aria-hidden="true">
          <SearchIcon />
        </motion.div>
      </div>
    </form>
  )
}
