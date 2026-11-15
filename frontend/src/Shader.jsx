// The Truthified mark: a white speech bubble (a review) with a check cut
// into it (verified), on a near-black rounded square -- app-icon shaped, so
// it reads the same at 20px in the top bar as on a home screen. No
// gradients, no accent colour: the one accent (system blue) is reserved for
// things you can press. Replaced the earlier shield-and-check on 2026-09-27:
// a shield says "security", a speech bubble says "reviews".
//
// frontend/scripts/make_brand_images.py draws the same shapes for the
// favicon, the home-screen icon and the link-preview image; change both
// together.
export const MARK_PATHS = {
  bubble: 'M8.6 6.2h10.8a3.6 3.6 0 0 1 3.6 3.6v6.2a3.6 3.6 0 0 1-3.6 3.6h-6.3l-3.9 3.1a.6.6 0 0 1-1-.5v-2.7a3.6 3.6 0 0 1-3.2-3.5V9.8a3.6 3.6 0 0 1 3.6-3.6Z',
  check: 'M10.6 13.1l2.4 2.4 4.6-4.7',
}

export function ShieldLogo({ size = 28, filter }) {
  return (
    <svg width={size} height={size} viewBox="0 0 28 28" fill="none"
         xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <rect width="28" height="28" rx="7.5" style={{ fill: 'var(--logo, #1D1D1F)' }} />
      <g filter={filter}>
        <path d={MARK_PATHS.bubble} fill="#FFFFFF" />
        <path d={MARK_PATHS.check} style={{ stroke: 'var(--logo, #1D1D1F)' }} strokeWidth="2.1"
              strokeLinecap="round" strokeLinejoin="round" />
      </g>
    </svg>
  )
}
