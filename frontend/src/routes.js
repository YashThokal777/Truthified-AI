import { useNavigate } from 'react-router-dom'

// ------------------------------------------------------------------ routes
//   /                              search
//   /browse                        products checked this session
//   /methodology                   how the scores work
//   /compare?ids=a,b               two products from this session, side by side
//   /product/:id/:tab?title=&asin= one product; tab = overview | verdict | ask
//                                  | specs | research | evidence | methodology
// A product id is minted per search, so the title (and the picked listing's
// ASIN) ride along in the query string -- that is what lets a product URL
// be reloaded or shared and still start the same assessment.
//
// Kept apart from App.jsx so the search page (Root.jsx + Landing.jsx) can use
// these without pulling the whole dashboard into the first download.
export const TABS = ['Overview', 'Verdict', 'Ask', 'Specs', 'Research', 'Evidence']
export const TAB_SLUG = { Overview: 'overview', Verdict: 'verdict', Ask: 'ask', Specs: 'specs', Research: 'research', Evidence: 'evidence' }
export const SLUG_TAB = Object.fromEntries(Object.entries(TAB_SLUG).map(([t, s]) => [s, t]))

export function productPath(id, title, asin, slug = 'overview') {
  const qs = new URLSearchParams({ title })
  if (asin) qs.set('asin', asin)
  return `/product/${encodeURIComponent(id)}/${slug}?${qs}`
}

// Open a product page. `seed` ({image, price}) is what the search already
// showed for this listing -- carried in history state so the page can show
// the photo instantly, before the full gallery loads.
export function useOpenProduct() {
  const navigate = useNavigate()
  return (id, title, asin, seed) => navigate(productPath(id, title, asin), { state: seed || null })
}

// `&asin=...` for the Amazon.in listing picked for the product page being
// shown (it rides in the page URL, see productPath), or ''. Every product
// endpoint accepts it, so a re-collection after the server's cache expires
// scores the same listing instead of re-searching by title text.
export function asinQs() {
  const a = new URLSearchParams(window.location.search).get('asin')
  return a ? `&asin=${encodeURIComponent(a)}` : ''
}

export function pickedAsin() {
  return new URLSearchParams(window.location.search).get('asin') || undefined
}

// Two product ids from this session, side by side. Titles and ASINs are
// looked up from /api/session/recent, so the URL stays short.
export function comparePath(a, b) {
  return `/compare?${new URLSearchParams({ ids: `${a},${b}` })}`
}
