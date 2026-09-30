import { useEffect } from 'react'

// Per-page <title>, description, robots and canonical -- index.html carries
// the site-wide defaults; each page overrides what's specific to it.
//
// noindex on product, Browse and not-found pages: a product page is minted
// per search and STARTS A LIVE SCRAPE when opened, so a crawler following a
// shared link must not index it (robots.txt also disallows /product/). Browse
// is this browser session's own history -- nothing for a search engine.

export const SITE_NAME = 'Truthified'
export const DEFAULT_TITLE = 'Truthified: Can you trust the reviews?'
export const DEFAULT_DESCRIPTION =
  'Check whether a product’s reviews can be trusted. Truthified reads Amazon.in, Reddit and YouTube, ' +
  'sets aside likely fake and paid reviews, and gives two scores: how far you can rely on the reviews, ' +
  'and how good trusted reviewers say the product is.'

function setMeta(attr, key, content) {
  let el = document.head.querySelector(`meta[${attr}="${key}"]`)
  if (!el) {
    el = document.createElement('meta')
    el.setAttribute(attr, key)
    document.head.appendChild(el)
  }
  el.setAttribute('content', content)
}

function setCanonical(href) {
  let el = document.head.querySelector('link[rel="canonical"]')
  if (!href) { el?.remove(); return }
  if (!el) {
    el = document.createElement('link')
    el.setAttribute('rel', 'canonical')
    document.head.appendChild(el)
  }
  el.setAttribute('href', href)
}

export function usePageMeta({ title = DEFAULT_TITLE, description = DEFAULT_DESCRIPTION, noindex = false, path } = {}) {
  useEffect(() => {
    document.title = title
    setMeta('name', 'description', description)
    setMeta('name', 'robots', noindex ? 'noindex, nofollow' : 'index, follow')
    setMeta('property', 'og:title', title)
    setMeta('property', 'og:description', description)
    setMeta('name', 'twitter:title', title)
    setMeta('name', 'twitter:description', description)
    // Canonical only for indexable pages, and without query strings.
    const url = !noindex && path != null ? `${window.location.origin}${path}` : null
    setCanonical(url)
    if (url) setMeta('property', 'og:url', url)
  }, [title, description, noindex, path])
}
