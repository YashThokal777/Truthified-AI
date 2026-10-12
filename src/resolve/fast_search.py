"""
Fast path for /api/resolve: SearXNG search + file caches.

WHY
    /api/resolve used to open Amazon.in's search page in the real browser
    (amazon_in_opencli.search_amazon_in) and then open EVERY candidate's
    page in that same single browser (link_preview.fetch_preview) to read
    its image and price -- one job at a time behind bridge_lock, so a fresh
    query cost many seconds, and repeating the same query cost it again.

WHAT THIS ADDS
    1. search_candidates(query): asks a self-hosted SearXNG instance
       (SEARXNG_URL, see deploy/searxng/) for `<query> site:amazon.in` over
       its JSON API -- a plain HTTP call, no browser -- and pulls the ASIN
       out of each result URL. Falls back to the browser search when
       SearXNG is not configured, unreachable, or finds nothing, so the
       worst case is exactly the old behaviour.
    2. A 24h query -> [(title, asin)] cache, so a repeated query skips the
       search entirely.
    3. Candidate cards no longer wait on a browser at all:
       - asin_image_url(asin): Amazon's ASIN-keyed image URL, built
         without any request -- the browser loads it straight from
         Amazon's CDN. Undocumented and old, so the frontend treats a
         failed/1px load as "no image" and swaps in listing_details'
         image when that arrives.
       - listing_details(asins): price + main image per ASIN, read from
         the product page over plain HTTP, several in parallel, cached
         LISTING_TTL_S. Only when that fails (CAPTCHA, timeout, layout
         change) does it fall back to the old one-at-a-time browser
         fetch (cached_preview). Served by /api/resolve/details, which the
         frontend calls after the cards are already on screen.

FAIL-SOFT: every cache read/write error is a cache miss, and every SearXNG
error is a fallback -- same contract as amazon_specs_cache.py.
"""

from __future__ import annotations

import html
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import requests

_ROOT = Path(__file__).resolve().parents[2]
SEARCH_CACHE_PATH = _ROOT / "data" / "resolve_search_cache.jsonl"
PREVIEW_CACHE_PATH = _ROOT / "data" / "resolve_preview_cache.jsonl"
LISTING_CACHE_PATH = _ROOT / "data" / "resolve_listing_cache.jsonl"
DOTENV_PATH = _ROOT / ".env"

SEARCH_TTL_S = 24 * 3600
PREVIEW_TTL_S = 7 * 24 * 3600
# Shorter than the preview cache: this one carries a PRICE, and Amazon.in
# prices move daily (sales, coupons); a week-old price shown as current
# would be a wrong number on a product the user is about to trust.
LISTING_TTL_S = 24 * 3600

# SearXNG waits on its upstream engines (its own default is ~3s); a little
# headroom over that, and no longer -- past this the browser fallback is
# the better use of the user's time.
SEARXNG_TIMEOUT_S = 6.0
# Engines that honour `site:`. SearXNG's defaults include engines (wikipedia,
# wikidata, ...) that ignore it and only add non-Amazon noise. duckduckgo is
# left out: confirmed live 2026-09-26 it answered a local instance with a
# CAPTCHA and zero results. They run in parallel, so latency is the slowest
# one (~2-3s measured), not the sum.
SEARXNG_ENGINES = "google,bing,brave"

# Same `/dp/` or `/gp/product/` rule amazon_in_opencli._ASIN_RE uses, so a
# review page, store page or search page is never taken for a product.
_ASIN_RE = re.compile(r"/(?:dp|gp/product)/([A-Z0-9]{10})(?:[/?#]|$)")
_AMAZON_IN_HOST_RE = re.compile(r"^https?://(?:www\.)?amazon\.in/", re.I)

# Search engines show Amazon.in's <title>, not the listing's own title:
#   "Amazon.in: Buy boAt Rockerz 450 ... Online at Low Prices in India | ..."
#   "boAt Rockerz 450 Bluetooth On Ear Headphones ... : Amazon.in: Electronics"
#   "JBL Go 3 Wireless Portable Bluetooth Mini Speaker, Small ... - Amazon"
_TITLE_PREFIX_RE = re.compile(r"^\s*amazon\.in\s*:\s*(?:buy\s+)?", re.I)
_TITLE_SUFFIX_RE = re.compile(
    r"\s*(?::\s*amazon\.in\b|\|\s*amazon\.in\b|-\s*amazon(?:\.in)?\s*$"
    r"|online at (?:low|best) prices? in india).*$",
    re.I,
)
# Engine truncation ("... Small ...") and the dangling separator a cut
# title is left with ("Padded Ear," / "Mic, Up").
_TRUNCATION_RE = re.compile(r"[\s,;:/-]*(?:\.\.\.|…)?[\s,;:/-]*$")

_dotenv_loaded = False


def _searxng_url() -> Optional[str]:
    global _dotenv_loaded
    if not _dotenv_loaded:
        _dotenv_loaded = True
        try:
            from dotenv import load_dotenv
            if DOTENV_PATH.exists():
                load_dotenv(DOTENV_PATH, override=False)
        except ImportError:
            pass
    url = (os.environ.get("SEARXNG_URL") or "").strip().rstrip("/")
    return url or None


def _norm_query(q: str) -> str:
    return " ".join(q.lower().split())


def _clean_title(title: str) -> str:
    t = _TITLE_PREFIX_RE.sub("", title)
    t = _TITLE_SUFFIX_RE.sub("", t)
    t = _TRUNCATION_RE.sub("", t)
    return " ".join(t.split())


# --- file cache ----------------------------------------------------------

def _load(path: Path) -> dict:
    if not path.exists():
        return {}
    out: dict = {}
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    out[row["key"]] = row
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue
    except OSError:
        return {}
    return out


def _get(path: Path, key: str, ttl_s: float):
    row = _load(path).get(key)
    if not row:
        return None
    try:
        if time.time() - float(row["cached_at"]) > ttl_s:
            return None
    except (KeyError, TypeError, ValueError):
        return None
    return row.get("value")


def _put(path: Path, key: str, value) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "cached_at": time.time(), "value": value},
                               ensure_ascii=False) + "\n")
    except OSError:
        pass


# --- search --------------------------------------------------------------

def search_searxng(query: str) -> list[tuple[str, str]]:
    """[(title, asin), ...] from SearXNG in its own ranking order, deduplicated
    on ASIN; [] if SearXNG is not configured, fails, or finds nothing."""
    base = _searxng_url()
    if not base:
        return []
    try:
        resp = requests.get(
            f"{base}/search",
            params={"q": f"{query} site:amazon.in", "format": "json",
                    "engines": SEARXNG_ENGINES, "language": "en-IN", "safesearch": 0},
            timeout=SEARXNG_TIMEOUT_S,
        )
        resp.raise_for_status()
        results = resp.json().get("results") or []
    except (requests.RequestException, ValueError):
        return []

    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for r in results:
        url = r.get("url") or ""
        if not _AMAZON_IN_HOST_RE.match(url):
            continue
        m = _ASIN_RE.search(url)
        if not m or m.group(1) in seen:
            continue
        title = _clean_title(r.get("title") or "")
        if len(title) < 4:
            continue
        seen.add(m.group(1))
        out.append((title, m.group(1)))
    return out


# --- Amazon.in's own search page over plain HTTP -------------------------
#
# Added 2026-09-26 after a live "esp32" search took ~4 minutes to show its
# card images: Amazon had started answering our per-product page fetches
# with a CAPTCHA or a reset connection, and the ASIN image URL returned a
# 1-pixel placeholder for those listings, so every card waited on the
# one-at-a-time browser fallback. The search results page carries every
# card's ASIN, full title, image and price in ONE request (~2 s measured,
# 16 cards, no CAPTCHA) -- one request per search instead of eight.

_CARD_RE = re.compile(r'<div([^>]*data-asin="([A-Z0-9]{10})"[^>]*data-component-type="s-search-result"[^>]*)>')
_CARD_IMG_RE = re.compile(r'<img[^>]*class="s-image"[^>]*src="([^"]+)"')
_CARD_TITLE_RE = re.compile(r'<h2[^>]*aria-label="([^"]+)"')
_CARD_H2_RE = re.compile(r"<h2[^>]*>(.*?)</h2>", re.S)
_TAG_RE = re.compile(r"<[^>]+>")


def parse_search_page(page: str) -> list[dict]:
    """[{asin, title, image_url, price}] for the organic result cards, in
    Amazon's own order. Sponsored cards (AdHolder) are skipped."""
    out: list[dict] = []
    seen: set[str] = set()
    marks = list(_CARD_RE.finditer(page))
    for i, m in enumerate(marks):
        tag, asin = m.group(1), m.group(2)
        if "AdHolder" in tag or asin in seen:
            continue
        end = marks[i + 1].start() if i + 1 < len(marks) else m.start() + 40000
        block = page[m.start():end]
        t = _CARD_TITLE_RE.search(block)
        if t:
            title = html.unescape(t.group(1))
        else:
            h2 = _CARD_H2_RE.search(block)
            title = html.unescape(_TAG_RE.sub("", h2.group(1))) if h2 else ""
        title = " ".join(title.split())
        if title.lower().startswith("sponsored ad"):
            continue
        img = _CARD_IMG_RE.search(block)
        price = _PRICE_WHOLE_RE.search(block)
        if len(title) < 4:
            continue
        seen.add(asin)
        out.append({"asin": asin, "title": title,
                    "image_url": img.group(1) if img else None,
                    "price": "\u20b9" + price.group(1) if price else None})
    return out


AMAZON_HTTP_SEARCH = True  # tests switch this off (no network)


def search_amazon_http(query: str) -> list[dict]:
    """parse_search_page for `query`, or [] on any error/CAPTCHA."""
    if not AMAZON_HTTP_SEARCH:
        return []
    try:
        resp = requests.get("https://www.amazon.in/s", params={"k": query},
                            headers=_HTTP_HEADERS, timeout=LISTING_TIMEOUT_S)
    except requests.RequestException:
        return []
    if resp.status_code != 200 or "validateCaptcha" in resp.text:
        return []
    cards = parse_search_page(resp.text)
    # What the card showed is what the candidate list shows first; a card with
    # a price is as good as a listing fetch for that purpose.
    for c in cards:
        if c["image_url"] and c["price"]:
            _put(LISTING_CACHE_PATH, c["asin"],
                 {"image_url": c["image_url"], "price": c["price"], "in_stock": True, "title": c["title"]})
    return cards


def _any_relevant(query: str, hits: list[tuple[str, str]]) -> bool:
    """True when at least one hit clears /api/resolve's own relevance bar.
    Imported at call time: services pulls in far more than the search path."""
    from src.api.services import _CANDIDATE_MIN_RELEVANCE, _candidate_relevance
    return any(_candidate_relevance(query, t) >= _CANDIDATE_MIN_RELEVANCE for t, _ in hits)


def search_candidates(query: str) -> list[tuple[str, str]]:
    """[(title, asin), ...] for `query`: cache -> Amazon.in search page over
    plain HTTP -> SearXNG -> browser search.

    OpenCliError from the browser fallback propagates, same as calling
    search_amazon_in directly, so /api/resolve's existing handling is
    unchanged. An empty result is never cached -- "nothing found" is more
    often a transient failure than a real answer.
    """
    key = _norm_query(query)
    cached = _get(SEARCH_CACHE_PATH, key, SEARCH_TTL_S)
    if cached:
        return [tuple(h) for h in cached]

    hits = [(c["title"], c["asin"]) for c in search_amazon_http(query)]
    if not hits:
        hits = search_searxng(query)
        # Web search often answers a niche model with a store page or a
        # sibling product ("oneplus 13s 5g" -> one unrelated listing, 2.8s).
        # Fast but wrong is worse than slow and right: with nothing relevant
        # the browser search still runs, and these hits are only the
        # fallback if it finds nothing.
        if hits and not _any_relevant(query, hits):
            web_hits, hits = hits, []
        else:
            web_hits = []
    else:
        web_hits = []
    if not hits:
        # Looked up on the module at call time, not imported by name, so a
        # monkeypatched search_amazon_in (tests) is the one that runs.
        from src.collect import amazon_in_opencli
        hits = amazon_in_opencli.search_amazon_in(query) or web_hits

    if hits:
        _put(SEARCH_CACHE_PATH, key, [list(h) for h in hits])
    return hits


def cached_preview(url: str, *, title_fallback: Optional[str] = None) -> dict:
    """link_preview.fetch_preview behind a 7-day cache of AVAILABLE previews."""
    from src.resolve import link_preview

    cached = _get(PREVIEW_CACHE_PATH, url, PREVIEW_TTL_S)
    if cached:
        return cached
    preview = link_preview.fetch_preview(url, title_fallback=title_fallback)
    if preview.get("available"):
        _put(PREVIEW_CACHE_PATH, url, preview)
    return preview


# --- candidate images and prices -------------------------------------------

_VALID_ASIN_RE = re.compile(r"^[A-Z0-9]{10}$")

# Measured 2026-09-26: ~2s per page; 8 in parallel all returned with no
# CAPTCHA. Kept at 4 so one search never looks like a burst.
LISTING_WORKERS = 4
LISTING_TIMEOUT_S = 8.0
LISTING_ATTEMPTS = 3
LISTING_MAX_BYTES = 1_200_000
_HTTP_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/128.0 Safari/537.36"),
    "Accept": "text/html,application/xhtml+xml",
    "Accept-Language": "en-IN,en;q=0.9",
}

# The page's main photo. data-old-hires is the full-size one; some layouts
# only carry the JSON "hiRes" key.
# Some listings serve it under an A/B-test prefix instead of plain /images/I/
# ("/images/W/BW_MEDIAX_.../images/I/...", confirmed live 2026-09-26).
_IMG_URL = r'https://m\.media-amazon\.com/images/(?:W/[^"/]+/images/)?I/[^"]+'
_HIRES_RE = re.compile(r'data-old-hires="(' + _IMG_URL + r')"')
_HIRES_JSON_RE = re.compile(r'"hiRes":"(' + _IMG_URL + r')"')
# The deal price is the a-price-whole inside corePriceDisplay (its
# a-offscreen values are the struck-through MRP -- confirmed live
# 2026-09-26: JBL Go 3 showed whole 2,714 next to a-offscreen ₹3,999).
_CORE_PRICE_ANCHORS = ('id="corePriceDisplay_desktop_feature_div', 'id="corePrice_feature_div')
_PRICE_WHOLE_RE = re.compile(r'a-price-whole">([0-9,]+)<')  # '<': never a number cut mid-chunk


# The listing's own full title -- search engines cut it ("...with 45H of").
_PRODUCT_TITLE_RE = re.compile(r'id="productTitle"[^>]*>\s*([^<]{4,400}?)\s*<')


def asin_image_url(asin: str) -> str:
    return f"https://images-na.ssl-images-amazon.com/images/P/{asin}.01._SCLZZZZZZZ_.jpg"


def parse_listing_html(page: str) -> dict:
    """{image_url, price, in_stock} from an Amazon.in product page; the
    first two may be None. An out-of-stock listing has no price block at
    all (confirmed live 2026-09-26, 3 of 5 "jbl tune 520bt" hits), so its
    price is None on purpose -- the frontend says "Currently unavailable"."""
    m = _HIRES_RE.search(page) or _HIRES_JSON_RE.search(page)
    image = m.group(1) if m else None
    in_stock = 'id="outOfStock"' not in page
    t = _PRODUCT_TITLE_RE.search(page)
    title = html.unescape(" ".join(t.group(1).split())) if t else None

    price = None
    for anchor in _CORE_PRICE_ANCHORS:
        i = page.find(anchor)
        if i < 0:
            continue
        pm = _PRICE_WHOLE_RE.search(page, i, i + 6000)
        if pm:
            price = "₹" + pm.group(1)
            break
    return {"image_url": image, "price": price if in_stock else None, "in_stock": in_stock,
            "title": title}


def _fetch_listing_http(asin: str) -> Optional[dict]:
    """{image_url, price} over plain HTTP, or None if the page could not be
    read as a product page (error, CAPTCHA, no image) -- the caller then
    tries the browser."""
    for attempt in range(LISTING_ATTEMPTS):
        try:
            page = _read_listing_page(asin)
            break
        except requests.ConnectionError:
            # Confirmed live 2026-09-26: with 4 fetches in flight, Amazon
            # resets some connections within ~1s; a retry right after
            # usually succeeds, far cheaper than the browser fallback.
            if attempt + 1 < LISTING_ATTEMPTS:
                time.sleep(0.5 * (attempt + 1))
        except requests.RequestException:
            return None
    else:
        return None
    if page is None or "validateCaptcha" in page:
        return None
    details = parse_listing_html(page)
    return details if details["image_url"] else None


def _read_listing_page(asin: str) -> Optional[str]:
    """The first LISTING_MAX_BYTES of the product page, or less once both
    the image and the price block have been read; None on a non-200.

    Pages are ~2.5MB, but measured 2026-09-26 on 8 listings the main image
    sits at 360-560KB and the price block at 220-810KB -- the rest is
    reviews, recommendations and scripts this never reads.
    """
    with requests.get(f"https://www.amazon.in/dp/{asin}", headers=_HTTP_HEADERS,
                      timeout=LISTING_TIMEOUT_S, stream=True) as resp:
        if resp.status_code != 200:
            return None
        buf = bytearray()
        for chunk in resp.iter_content(64 * 1024):
            buf.extend(chunk)
            if len(buf) >= LISTING_MAX_BYTES:
                break
            if len(buf) > 200_000:
                d = parse_listing_html(buf.decode("utf-8", "replace"))
                if d["image_url"] and (d["price"] or not d["in_stock"]):
                    break
        return buf.decode("utf-8", "replace")


def _listing(asin: str) -> Optional[dict]:
    """HTTP first, cached; None when HTTP could not read it."""
    cached = _get(LISTING_CACHE_PATH, asin, LISTING_TTL_S)
    if cached:
        return cached
    details = _fetch_listing_http(asin)
    if details:
        _put(LISTING_CACHE_PATH, asin, details)
    return details


def listing_details(asins: list[str], *, browser_fallback: bool = True) -> dict[str, dict]:
    """{asin: {image_url, price, available}} for each valid ASIN.

    HTTP fetches run in parallel; with `browser_fallback`, the ones that
    fail are then retried through the browser one at a time (it is a single
    shared browser -- see bridge_lock), so a blocked HTTP path costs
    latency, never the image. Without it, a failed ASIN comes back
    `available: False` straight away -- confirmed live 2026-09-26 that ONE
    browser fallback (~30s, behind a running assessment) otherwise held
    back three prices HTTP had already read in ~3s.
    """
    asins = [a for a in dict.fromkeys(asins) if _VALID_ASIN_RE.match(a)]
    with ThreadPoolExecutor(max_workers=LISTING_WORKERS) as pool:
        results = dict(zip(asins, pool.map(_listing, asins)))

    out: dict[str, dict] = {}
    for asin, details in results.items():
        if details is None and not browser_fallback:
            details = {"image_url": None, "price": None, "in_stock": None}
        elif details is None:
            preview = cached_preview(f"https://www.amazon.in/dp/{asin}")
            details = {"image_url": preview.get("image_url"), "price": preview.get("price"),
                       "in_stock": None}
            if preview.get("available"):
                # So the next search reads it from here instead of retrying
                # the HTTP fetch that just failed.
                _put(LISTING_CACHE_PATH, asin, details)
        out[asin] = {**details, "available": bool(details.get("image_url") or details.get("price"))}
    return out


def cached_listing(asin: str) -> Optional[dict]:
    """Whatever is already cached for `asin` (HTTP listing, else a browser
    preview) without fetching anything -- lets /api/resolve show a known
    price on the first paint."""
    hit = _get(LISTING_CACHE_PATH, asin, LISTING_TTL_S)
    if hit:
        return hit
    prev = _get(PREVIEW_CACHE_PATH, f"https://www.amazon.in/dp/{asin}", PREVIEW_TTL_S)
    return {"image_url": prev.get("image_url"), "price": prev.get("price")} if prev else None
