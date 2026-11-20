import { lazy, Suspense, useEffect } from 'react'
import { BrowserRouter, Routes, Route, useLocation, useNavigate } from 'react-router-dom'
import Landing from './Landing.jsx'
import { PrivacyPage, TermsPage, SiteFooter } from './Legal.jsx'
import { ShortcutPage } from './Shortcut.jsx'
import { useOpenProduct } from './routes.js'
import { usePageMeta } from './seo.js'

// The search page is what most visits (and every search engine) see first,
// so it is the only page in the first download. The dashboard -- product
// pages, Browse, Methodology -- is its own chunk, fetched when one of those
// routes is opened (or prefetched once the browser is idle, below).
const loadDashboard = () => import('./App.jsx')
const page = name => lazy(() => loadDashboard().then(m => ({ default: m[name] })))
const ProductPage = page('ProductPage')
const BrowsePage = page('BrowsePage')
const MethodologyPage = page('MethodologyPage')
const ComparePage = page('ComparePage')
const NotFound = page('NotFound')

// Every new page starts at the top -- including a tab switch, which is a
// new path too.
function ScrollToTop() {
  const { pathname } = useLocation()
  useEffect(() => { window.scrollTo(0, 0) }, [pathname])
  return null
}

function LandingPage() {
  const navigate = useNavigate()
  const openProduct = useOpenProduct()
  usePageMeta({ path: '/' })
  useEffect(() => {
    // Warm the dashboard chunk while the user is still typing a search.
    const idle = window.requestIdleCallback || (cb => setTimeout(cb, 1500))
    idle(() => { loadDashboard() })
  }, [])
  return <Landing onPick={openProduct} onMethodology={() => navigate('/methodology')}
                  onBrowse={() => navigate('/browse')} />
}

function Loading() {
  return (
    <div className="page" role="status" aria-live="polite">
      <div className="searching"><span className="spin" /> Loading…</div>
    </div>
  )
}

export default function Root() {
  return (
    <BrowserRouter>
      <ScrollToTop />
      <Suspense fallback={<Loading />}>
        <Routes>
          <Route path="/" element={<LandingPage />} />
          <Route path="/browse" element={<BrowsePage />} />
          <Route path="/methodology" element={<MethodologyPage />} />
          <Route path="/compare" element={<ComparePage />} />
          <Route path="/product/:productId/:tab?" element={<ProductPage />} />
          <Route path="/privacy" element={<PrivacyPage />} />
          <Route path="/terms" element={<TermsPage />} />
          <Route path="/shortcut" element={<ShortcutPage />} />
          <Route path="*" element={<NotFound />} />
        </Routes>
        <SiteFooter />
      </Suspense>
    </BrowserRouter>
  )
}
