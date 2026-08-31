// Brutalist mark: a hard-edged shield built from straight facets (no soft
// strokes, no gradients) with a solid acid-yellow checkmark cut through it --
// replaces the hand-drawn ink-stroke shield now that the whole UI reads as
// high-contrast kinetic typography rather than pencil-on-paper.
export function ShieldLogo({ size = 28 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 400 400" fill="none"
         xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <path d="M200 30L340 90V190C340 280 280 350 200 380C120 350 60 280 60 190V90L200 30Z"
            fill="#FAFAFA" />
      <path d="M200 30L340 90V190C340 280 280 350 200 380V30Z"
            fill="#3F3F46" />
      <path d="M115 205L175 260L290 130" fill="none" stroke="#DFE104"
            strokeWidth="34" strokeLinecap="square" strokeLinejoin="miter" />
    </svg>
  )
}
