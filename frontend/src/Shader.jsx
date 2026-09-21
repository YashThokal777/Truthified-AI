// The Truthified mark: a white shield with a check, cut into a near-black
// rounded square -- app-icon shaped, so it reads the same at 20px in the
// top bar as it would on a home screen. No gradients, no accent colour:
// the one accent (system blue) is reserved for things you can press.
export function ShieldLogo({ size = 28 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 28 28" fill="none"
         xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <rect width="28" height="28" rx="7" fill="#1D1D1F" />
      <path d="M14 5.8L20.2 8.3V13.2C20.2 17.2 17.6 20.4 14 21.6C10.4 20.4 7.8 17.2 7.8 13.2V8.3L14 5.8Z"
            fill="#FFFFFF" />
      <path d="M11 13.6L13.1 15.7L17 11.6" stroke="#1D1D1F" strokeWidth="1.9"
            strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}
