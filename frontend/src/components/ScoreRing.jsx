import { useEffect, useState } from 'react'

const TONE_STROKE = {
  green: 'var(--green)', orange: 'var(--orange)', red: 'var(--red)', gray: 'var(--label-3)',
}

// The Overview's one big number: a full ring, coloured by the score's band
// (not by the raw value), filling in once on mount. `value` null means the
// backend chose not to display a number (display_number false) -- the ring
// stays empty and shows a dash rather than a zero.
export function ScoreRing({ value, tone = 'gray', size = 180, stroke = 16 }) {
  const r = (size - stroke) / 2
  const c = 2 * Math.PI * r
  const [drawn, setDrawn] = useState(0)

  useEffect(() => {
    const id = requestAnimationFrame(() => setDrawn(value ?? 0))
    return () => cancelAnimationFrame(id)
  }, [value])

  const pct = Math.max(0, Math.min(100, drawn)) / 100
  const label = value == null ? 'No score shown' : `Score ${Math.round(value)} out of 100`

  return (
    <div className="ring" style={{ width: size, height: size }} role="img" aria-label={label}>
      <svg width={size} height={size}>
        <circle cx={size / 2} cy={size / 2} r={r} fill="none"
                stroke="var(--track)" strokeWidth={stroke} />
        {value != null && (
          <circle className="arc" cx={size / 2} cy={size / 2} r={r} fill="none"
                  stroke={TONE_STROKE[tone] || TONE_STROKE.gray} strokeWidth={stroke}
                  strokeLinecap="round" strokeDasharray={c} strokeDashoffset={c * (1 - pct)} />
        )}
      </svg>
      <div className="center" aria-hidden="true">
        <div className="num">{value == null ? '—' : Math.round(value)}</div>
        <div className="of">out of 100</div>
      </div>
    </div>
  )
}
