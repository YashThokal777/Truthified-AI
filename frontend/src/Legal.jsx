import { Link, useNavigate } from 'react-router-dom'
import { BrandLogo } from './components/BrandLogo.jsx'
import { Icon } from './components/icons.jsx'
import { usePageMeta } from './seo.js'

// Privacy, Terms, the shared reading-page shell and the site-wide footer. Kept out of App.jsx so they ride
// in the first download with the search page (they're small) instead of
// pulling in the whole dashboard chunk.
//
// Every statement on the Privacy page mirrors what the code actually does:
// the `tsid` cookie (src/api/main.py, 6 hours, in-memory only), the two
// browser-storage keys (Landing.jsx SAVED_SEARCH_KEY, App.jsx SCORE_VIEW_KEY),
// the 24-hour source cache (src/trust/constants.py LIVE_CACHE_TTL_S) and the
// AI fallback chain (src/intelligence/gemini.py). Change one, change both.

const UPDATED = '21 October 2026'

// The plain reading-page shell: back to Home, a title, an intro line. Also
// used by Shortcut.jsx.
export function InfoPage({ title, intro, updated = true, children }) {
  const navigate = useNavigate()
  return (
    <div>
      <header className="topbar">
        <div className="left">
          <button className="backlink" onClick={() => navigate('/')}>
            <Icon.chevronLeft size={20} />Home
          </button>
        </div>
        <div />
        <nav className="right"><BrandLogo /></nav>
      </header>
      <main className="page narrow legal">
        <h1>{title}</h1>
        {updated && <p className="legal-updated">Last updated {UPDATED}</p>}
        <p className="legal-intro">{intro}</p>
        {children}
      </main>
    </div>
  )
}

export function PrivacyPage() {
  usePageMeta({ title: 'Privacy | Truthified', path: '/privacy',
                description: 'What Truthified stores, what it sends elsewhere, and what it never collects.' })
  return (
    <InfoPage title="Privacy"
               intro="Truthified has no accounts and no sign-in. This page lists everything it keeps and everything it sends elsewhere.">
      <h2>What we never collect</h2>
      <ul>
        <li>Your name, email, phone number or any other contact details.</li>
        <li>Payment details. Nothing on this site is for sale.</li>
        <li>Advertising or analytics trackers. There are none on this site.</li>
      </ul>

      <h2>One cookie</h2>
      <p>
        When you check a product, the server sets a cookie called <code>tsid</code>: a random id
        that lets Browse and “Compare with products you checked” show only what you looked up.
        It holds no personal information, is held only in the server’s memory, and expires
        after 6 hours.
      </p>

      <h2>Stored in your browser</h2>
      <ul>
        <li>Your last search and its results, so the Back button returns you to them. This is
          cleared when you close the tab.</li>
        <li>Whether you last viewed the Product Score or the Review Trust, so the page opens on
          the same one next time.</li>
      </ul>
      <p>Clearing your browser’s site data removes both.</p>

      <h2>What you type</h2>
      <p>
        Product names and links you enter are used to search Amazon.in, Reddit, YouTube and the
        web for that product. Questions you ask on the Ask tab, together with the reviews they
        are about, may be sent to an AI service (Google Gemini, Groq, Anthropic or OpenAI,
        whichever is available) to write the answer. Summaries and verdicts are written the same
        way. Please don’t type personal information into the search or Ask fields.
      </p>

      <h2>Reviews we show</h2>
      <p>
        The reviews, comments and videos on product pages are public posts from Amazon.in,
        Reddit and YouTube. We keep what we collect for up to 24 hours per product so a second
        visit is faster, then fetch it again.
      </p>
    </InfoPage>
  )
}

export function TermsPage() {
  usePageMeta({ title: 'Terms | Truthified', path: '/terms',
                description: 'The terms for using Truthified and what its scores do and do not mean.' })
  return (
    <InfoPage title="Terms of use"
               intro="By using Truthified you agree to these terms. They are short because the service is simple.">
      <h2>What the scores are</h2>
      <p>
        Review Trust and the Product Score are estimates worked out automatically from public
        reviews. They can be wrong, and they are not advice to buy or avoid anything.
        <Link to="/methodology"> How the scores work</Link> explains the method and its known limits.
      </p>

      <h2>“Likely fake” is a judgement, not an accusation</h2>
      <p>
        When a review is set aside as likely fake or paid, that is the result of automatic
        checks such as copied text or unusual timing. It is not a claim that any particular
        person acted dishonestly.
      </p>

      <h2>Prices and listings</h2>
      <p>
        Prices, photos and stock shown here come from the listing at the time it was read and
        may have changed since. Check the seller’s own page before you buy.
      </p>

      <h2>Not affiliated</h2>
      <p>
        Truthified is independent and not affiliated with or endorsed by Amazon, Reddit, YouTube
        or any brand shown. Their names and trademarks belong to their owners.
      </p>

      <h2>Fair use of the service</h2>
      <p>
        Each check reads several sites live, so please don’t send automated or bulk requests.
        We may limit access that harms the service for others.
      </p>

      <h2>No warranty</h2>
      <p>
        The service is provided as it is, without any warranty. To the extent the law allows,
        we are not liable for decisions made using it.
      </p>

      <h2>Changes</h2>
      <p>If these terms change, the date at the top of this page changes with them.</p>
    </InfoPage>
  )
}

export function SiteFooter() {
  return (
    <footer className="sitefoot">
      <span>© 2026 Truthified</span>
      <nav aria-label="Footer">
        <Link to="/methodology">Methodology</Link>
        <Link to="/shortcut">Amazon shortcut</Link>
        <Link to="/privacy">Privacy</Link>
        <Link to="/terms">Terms</Link>
      </nav>
    </footer>
  )
}
