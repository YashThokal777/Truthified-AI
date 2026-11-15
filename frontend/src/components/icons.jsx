// A small line-icon set in the SF Symbols spirit: 24px grid, 2px round
// strokes, currentColor -- so an icon always takes its colour from the text
// it sits next to and never introduces a colour of its own.
const BASE = {
  viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', strokeWidth: 2,
  strokeLinecap: 'round', strokeLinejoin: 'round', 'aria-hidden': true, focusable: 'false',
}

function make(children, defaults = {}) {
  return function SvgIcon({ size = 16, ...rest }) {
    return <svg {...BASE} {...defaults} width={size} height={size} {...rest}>{children}</svg>
  }
}

export const Icon = {
  search: make(<><circle cx="11" cy="11" r="7" /><path d="M20 20l-3.5-3.5" /></>),
  chevronLeft: make(<path d="M15 18l-6-6 6-6" />),
  chevronRight: make(<path d="M9 18l6-6-6-6" />),
  arrowUp: make(<><path d="M12 19V5" /><path d="M5 12l7-7 7 7" /></>),
  check: make(<path d="M5 12.5l4.5 4.5L19 7.5" />),
  exclaim: make(<><path d="M12 6v7" /><path d="M12 17.5h.01" /></>),
  minus: make(<path d="M6 12h12" />),
  close: make(<><path d="M6 6l12 12" /><path d="M18 6L6 18" /></>),
  info: make(<><circle cx="12" cy="12" r="9" /><path d="M12 11v5" /><path d="M12 7.5h.01" /></>),
  doc: make(<><rect x="5" y="4" width="14" height="16" rx="3" /><path d="M9 9h6M9 13h6M9 17h3" /></>),
  filter: make(<path d="M4 5h16l-6 7.5V19l-4-2v-4.5L4 5z" />),
  gauge: make(<><path d="M4 17a8 8 0 1 1 16 0" /><path d="M12 17l4-5" /></>),
  play: make(<path d="M8 5.5v13l11-6.5-11-6.5z" />, { fill: 'currentColor', stroke: 'none' }),
  share: make(<><path d="M12 15V4" /><path d="M8 8l4-4 4 4" /><path d="M6 12v6a1 1 0 0 0 1 1h10a1 1 0 0 0 1-1v-6" /></>),
  external: make(<><path d="M14 5h5v5" /><path d="M19 5l-8 8" /><path d="M18 14v4a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h4" /></>),
}

// Status glyph in a filled circle: ok (green check), warn (orange !),
// no (red cross), off (grey dash). Tone is the only thing that differs.
const GLYPH = { ok: Icon.check, warn: Icon.exclaim, no: Icon.close, off: Icon.minus }

export function StatusIcon({ tone = 'ok', size = 20 }) {
  const Glyph = GLYPH[tone] || Icon.minus
  return (
    <span className={`ic ${tone}`} style={{ width: size, height: size }}>
      <Glyph size={Math.round(size * 0.6)} strokeWidth={3} />
    </span>
  )
}
