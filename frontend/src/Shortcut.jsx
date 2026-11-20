import { useEffect, useRef } from 'react'
import { Link } from 'react-router-dom'
import { InfoPage } from './Legal.jsx'
import { usePageMeta } from './seo.js'

// "Check this on Truthified" from any product page, as a bookmarklet: it
// opens /?q=<the page's own URL>, and Landing.jsx's ?q= handling sends a URL
// through /api/resolve_link -- the same path as pasting the link by hand.
// Built from window.location.origin, so it points at whichever domain the
// site is served from.
export function ShortcutPage() {
  usePageMeta({ title: 'Amazon shortcut | Truthified', path: '/shortcut',
                description: 'Check a product’s reviews straight from its Amazon.in page with one click.' })
  const linkRef = useRef(null)
  const origin = window.location.origin
  const code = `javascript:(()=>{window.open('${origin}/?q='+encodeURIComponent(location.href),'_blank')})()`

  // React refuses javascript: URLs in JSX, so the href is set directly.
  useEffect(() => { linkRef.current?.setAttribute('href', code) }, [code])

  return (
    <InfoPage title="Check from Amazon" updated={false}
              intro="Looking at a product on Amazon.in or another store? One click checks its reviews here.">
      <h2>On a computer</h2>
      <ol>
        <li>Show your bookmarks bar (Ctrl+Shift+B, or Cmd+Shift+B on a Mac).</li>
        <li>Drag this button onto it:
          <div className="shortcut-wrap">
            <a ref={linkRef} className="btn btn-primary shortcut-btn" onClick={e => e.preventDefault()}
               title="Drag me to your bookmarks bar">Check on Truthified</a>
          </div>
        </li>
        <li>On any product page, click <b>Check on Truthified</b> in your bookmarks bar.</li>
      </ol>
      <p>
        It opens Truthified in a new tab with that product’s link. Nothing else on the page is
        read or sent.
      </p>

      <h2>On a phone</h2>
      <ol>
        <li>In the Amazon app or site, tap <b>Share</b> and then <b>Copy link</b>.</li>
        <li>Open <Link to="/">Truthified</Link> and paste the link into the search box.</li>
      </ol>
    </InfoPage>
  )
}
