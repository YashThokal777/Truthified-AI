"""
Expert (editorial) reviews for the dashboard's Research tab.

WHAT IT DOES
    For one product: search the web for its reviews, keep only single-product
    review pages from the editorial sites in src/collect/expert_sources.json (built
    from the flash.co crawl -- see src/collect/build_expert_sources.py and
    docs/flash_research_sources.md), fetch each article, and pull out what
    the reviewer actually wrote:
      - their own Pros / Cons lists, where the page has them;
      - their verdict paragraph;
      - up to MAX_QUOTES_PER_ARTICLE sentences that talk about one of this
        product category's aspects (src/intelligence/aspect_taxonomy.py),
        each labelled positive / negative / neutral by the same sentiment
        model the rest of the pipeline uses.
    Then build product-level highlights: which aspects several outlets
    praised, and which they criticised, each backed by the outlets' own
    words. Nothing here is generated -- every sentence shown is quoted from
    a named, linked article.

DISPLAY ONLY -- IT NEVER FEEDS THE TRUST SCORE
    Expert articles are not OpinionUnits and do not enter credibility,
    fabrication, sponsorship or any factor. That is deliberate:
    data/annotation_heldout/PROTOCOL_frozen_before_annotation.json (frozen
    2026-09-17) bans changing what the score is computed from until E19
    runs, and a new source would change f4/f6 for every product. The
    Research tab shows this evidence alongside the score, never inside it.

HOW PAGES ARE FOUND AND FETCHED
    Search (changed 2026-09-28): Tavily when TAVILY_API_KEY is set -- one
    search restricted to the allowlist via include_domains, free plan 1,000
    a month with no card; else the self-hosted SearXNG (SEARXNG_URL, see
    deploy/searxng/) first -- free, no key, ~3 s -- with both queries sent
    at once; the OpenCLI browser's Google search (web_specs.google_search,
    10-30 s and queued behind Reddit/Amazon.in for the one browser) only
    when SearXNG returns nothing. No paid search API: Brave's needs a card
    and Google's Custom Search JSON API is closed to new projects (a key
    made 2026-09-28 answered 403 "does not have the access"). SearXNG's
    free upstream engines rate-limit a BURST (~300 queries in 4 minutes got
    DuckDuckGo CAPTCHAs and Brave 429s the same day), not this rate: two
    queries per product, cached for days. Engines: EXPERT_ENGINES. Plain
    DuckDuckGo-HTML/Bing scraping was rejected on 2026-09-23 (a 202
    challenge page; brand homepages for "Raspberry Pi 5 review"); through
    SearXNG, with several engines merged, the results are review pages.
    Two queries at most: "<product> review", and the same restricted to the
    category's specialist sites (src/collect/expert_sources.json
    "specialists").
    Fetch: plain HTTP first, several articles in parallel -- measured on
    2026-09-23 against 14 real iPhone 17 review URLs, 12 returned the full
    article in 1-3 s. The two that answered 403 (cnn.com, gadgets360.com)
    are retried through web_specs._fetch_page, the real-browser tab, capped
    at MAX_BROWSER_FALLBACKS because each one costs several seconds.
    Reachability (expert_sources.json "reachability", measured 2026-09-28 on
    all 314 sites): 246 serve the page to a script, 39 block it (403 etc.),
    21 need JavaScript, 8 are dead. Dead sites are never tried -- a dead
    host only costs a timeout. Blocked and JavaScript sites are still tried
    over HTTP (a refusal takes under a second, in parallel) and then go to
    the browser fallback, HIGH tier first.

WHICH PAGES ARE ACCEPTED
    - the site is in src/collect/expert_sources.json (editorial, HIGH or MED);
    - the page looks like ONE product's review, not a "best under 2000"
      listicle or a comparison (looks_like_review);
    - the article's own title is about THIS product by
      src.resolve.matcher.similarity, including its model-number and tier
      vetoes: an "iPhone 17 Pro review" is not shown for the iPhone 17.
    At most one article per site, at most MAX_ARTICLES in total.

CACHED in data/expert_reviews_cache.jsonl: 7 days when something was found
(published reviews rarely change), 1 day for a miss. NEVER RAISES: every
failure degrades to {"available": False, "reason": ...}.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
# Tracked in git beside this module (data/ is git-ignored) -- built by
# src.collect.build_expert_sources.
SOURCES_PATH = Path(__file__).resolve().parent / "expert_sources.json"
CACHE_PATH = ROOT / "data" / "expert_reviews_cache.jsonl"
FOUND_TTL_S = 7 * 24 * 3600
MISS_TTL_S = 24 * 3600

MAX_ARTICLES = 6
MAX_CANDIDATES = 10        # search hits fetched before giving up on more
MAX_BROWSER_FALLBACKS = 2  # 403'd pages retried through the real browser
ENOUGH_WITHOUT_BROWSER = 3  # readable reviews over HTTP before the browser is skipped
HTTP_TIMEOUT_S = 8
HTTP_WORKERS = 8
SEARCH_TIMEOUT_S = 12
# Free SearXNG engines that answered a script reliably on 2026-09-28; the
# ones that were rate-limiting at the time (google, brave) are kept so they
# add results once they recover -- an unresponsive engine is simply skipped.
EXPERT_ENGINES = "bing,duckduckgo,yahoo,brave,google"
MAX_QUOTES_PER_ARTICLE = 5
MAX_QUOTES_PER_ASPECT = 2  # per article, so one aspect can't fill the card
MAX_LIST_ITEMS = 6
MIN_TITLE_SIMILARITY = 0.6
MAX_HIGHLIGHTS = 5

_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/140.0 Safari/537.36")


# ----------------------------------------------------------------- sources

@lru_cache(maxsize=1)
def load_sources() -> dict:
    """src/collect/expert_sources.json, or an empty catalogue if it is missing --
    in which case nothing is accepted and the tab says so."""
    try:
        return json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"tiers": {}, "specialists": {}}


def domain_of(url: str) -> str:
    try:
        host = urlparse(url or "").netloc.lower()
    except ValueError:
        return ""
    return re.sub(r"^(www\d?|m)\.", "", host.split("@")[-1].split(":")[0])


def reachability(domain: str) -> Optional[str]:
    """http / blocked / js / dead, as measured (see the module docstring)."""
    return (load_sources().get("reachability") or {}).get("sites", {}).get(domain)


def tier_of(domain: str) -> Optional[str]:
    """HIGH / MED for an allowlisted editorial site that is reachable at
    all, None for anything else (including the dead ones)."""
    if reachability(domain) == "dead":
        return None
    return load_sources().get("tiers", {}).get(domain)


# Title -> the flash.co Electronics group whose specialist sites get the
# second, targeted search. Checked in order, first match wins; the specific
# before the generic ("gaming headset" is Gaming, not Audio; "security
# camera" is Home Utility, not Cameras).
_GROUP_RULES: tuple[tuple[str, re.Pattern], ...] = tuple(
    (g, re.compile(p, re.I)) for g, p in (
        ("Gaming", r"\bgaming (mouse|keyboard|headset|chair|controller)|\b(controller|gamepad|dualsense|"
                   r"vr headset|meta quest|steam deck|rog ally|playstation|xbox|nintendo switch)\b"),
        ("Home Utility", r"\b(cctv|security camera|video doorbell|doorbell|smart lock|smart bulb|geyser|"
                         r"water heater|inverter|ups battery)\b"),
        ("Cameras", r"\b(mirrorless|dslr|camera lens|drone|gopro|action camera|insta360|"
                    r"(canon|nikon|sony|fujifilm) .*camera)\b"),
        ("Health Devices", r"\b(glucometer|bp monitor|blood pressure|body scale|smart scale|massage gun|"
                           r"oximeter)\b"),
        ("Cleaning Appliances", r"\b(vacuum|robot vac|mop)\b"),
        ("Laundry Appliances", r"\b(washing machine|washer|dryer|steam iron)\b"),
        ("Kitchen Appliances", r"\b(air fryer|microwave|otg|refrigerator|fridge|dishwasher|mixer|grinder|"
                               r"blender|juicer|kettle|induction|pressure cooker|rice cooker|coffee|espresso|"
                               r"water purifier|food processor)\b"),
        ("Cooling & Air Care", r"\b(air conditioner|split ac|window ac|\bac\b|ceiling fan|pedestal fan|"
                               r"cooler|air purifier|room heater)\b"),
        ("Networking", r"\b(router|mesh wi-?fi|wi-?fi system)\b"),
        ("TV & Entertainment", r"\b(tv|television|oled|qled|projector|fire tv|streaming stick|chromecast)\b"),
        ("Wearables", r"\b(smart ?watch|fitness band|fitness tracker|smart ring|watch)\b"),
        ("Tablets & E-Readers", r"\b(tablet|ipad|kindle|e-?reader|galaxy tab)\b"),
        ("Audio", r"\b(earbuds?|earphones?|headphones?|headset|neckband|tws|airdopes|airpods|buds|speaker|"
                  r"soundbar|home theat(re|er)|microphone|audio interface|studio monitor)\b"),
        ("Laptops & PCs", r"\b(laptop|notebook|macbook|chromebook|monitor|printer|ssd|nvme|hard drive|"
                          r"graphics card|gpu|rtx|radeon|motherboard|processor|ryzen|webcam|keyboard|mouse|"
                          r"desktop|power supply|psu|drawing tablet)\b"),
    ))


def research_group(title: str) -> Optional[str]:
    from src.collect.web_specs import is_phone_title

    for group, rx in _GROUP_RULES:
        if rx.search(title or ""):
            return group
    return "Smartphones" if is_phone_title(title or "") else None


_SPEC_TOKEN = re.compile(r"^\d+(gb|tb|mah|w|hz|mm|inch|hrs?|h)$", re.I)
_TIER_AFTER = frozenset({"pro", "pro+", "max", "plus", "ultra", "lite", "mini", "se", "neo", "fe", "air"})


def search_name(name: str) -> str:
    """The name a reviewer would title the page with: brand + product +
    model, stopping after the model number (and a tier word right after
    it). "Noise Buds VS104 Truly Wireless Earbuds" searched as is returns
    shops (2026-09-28); "Noise Buds VS104" returns reviews."""
    tokens = re.sub(r"[(),|:–—]", " ", name).split()
    for i, t in enumerate(tokens):
        if any(c.isdigit() for c in t) and not _SPEC_TOKEN.match(t):
            end = i + 1
            if end < len(tokens) and tokens[end].lower() in _TIER_AFTER:
                end += 1
            return " ".join(tokens[:end])
    return " ".join(tokens[:4])


def search_queries(name: str, group: Optional[str]) -> list[str]:
    name = search_name(name)
    queries = [f"{name} review"]
    specialists = load_sources().get("specialists", {}).get(group or "", [])
    if specialists:
        queries.append(f"{name} review " + " OR ".join(f"site:{d}" for d in specialists))
    return queries


# A single product's review, by what the page calls itself. Listicles and
# comparisons are about several products, and a sentence lifted from one
# can't be attributed to THIS product with any confidence.
_REVIEW_WORDS = re.compile(r"review|tested|hands[- ]on|verdict|long[- ]term|months? later|"
                           r"in[- ]depth|first look|impressions", re.I)
_NOT_A_REVIEW = re.compile(r"\bbest\b|\btop[- ]?\d+|\bvs\.?\b|versus|\bdeals?\b|price in india|"
                           r"buying guide|/compare|coupon|\bsale\b|alternatives|"
                           # catalogue pages: "Earphones: Specs, Reviews, Price" (gadgets360, 2026-09-28)
                           r"\bspecs\b|specifications", re.I)


def looks_like_review(title: str, url: str) -> bool:
    text = f"{title or ''} {urlparse(url or '').path}"
    return bool(_REVIEW_WORDS.search(text)) and not _NOT_A_REVIEW.search(text)


def searx_search(query: str, limit: int = 20) -> list[dict]:
    """[{title, url}] from the self-hosted SearXNG, [] if it isn't configured
    or answers nothing (all its engines rate-limited, a timeout)."""
    import requests
    from src.resolve.fast_search import _searxng_url

    base = _searxng_url()
    if not base:
        return []
    try:
        r = requests.get(f"{base}/search", timeout=SEARCH_TIMEOUT_S,
                         params={"q": query, "format": "json", "engines": EXPERT_ENGINES})
        results = (r.json().get("results") or []) if r.status_code == 200 else []
    except Exception:  # noqa: BLE001 -- a failed search is a miss
        return []
    return [{"title": x.get("title") or "", "url": x.get("url") or ""} for x in results[:limit]]


TAVILY_URL = "https://api.tavily.com/search"
TAVILY_MAX_DOMAINS = 300  # the API's own include_domains limit


def _tavily_key() -> Optional[str]:
    import os
    from src.resolve.fast_search import _searxng_url

    _searxng_url()  # loads .env once, the same way SEARXNG_URL is read
    return (os.environ.get("TAVILY_API_KEY") or "").strip() or None


def allowlist_domains(group: Optional[str]) -> list[str]:
    """The reachable allowlisted sites, the category's specialists first,
    then HIGH, then MED -- capped at TAVILY_MAX_DOMAINS."""
    src = load_sources()
    first = [d for d in src.get("specialists", {}).get(group or "", []) if tier_of(d)]
    rest = sorted((d for d in src.get("tiers", {}) if tier_of(d) and d not in first),
                  key=lambda d: (0 if tier_of(d) == "HIGH" else 1, d))
    return (first + rest)[:TAVILY_MAX_DOMAINS]


def tavily_search(query: str, include_domains: Optional[list[str]] = None) -> list[dict]:
    """[{title, url}] from Tavily (free plan: 1,000 searches a month, no
    card -- checked 2026-09-28), restricted to `include_domains`. [] when no
    TAVILY_API_KEY is set or the call fails, so the caller falls back to
    SearXNG."""
    key = _tavily_key()
    if not key:
        return []
    import requests

    body = {"query": query, "search_depth": "basic", "max_results": 20}
    if include_domains:
        body["include_domains"] = include_domains[:TAVILY_MAX_DOMAINS]
    try:
        r = requests.post(TAVILY_URL, json=body, timeout=SEARCH_TIMEOUT_S,
                          headers={"Authorization": f"Bearer {key}"})
        results = (r.json().get("results") or []) if r.status_code == 200 else []
    except Exception:  # noqa: BLE001 -- fall back to SearXNG
        return []
    return [{"title": x.get("title") or "", "url": x.get("url") or ""} for x in results]


def default_search(query: str) -> list[dict]:
    """SearXNG, else the browser's Google search -- see the module docstring."""
    hits = searx_search(query)
    if hits:
        return hits
    from src.collect.web_specs import google_search

    return google_search(query)


def find_review_urls(name: str, group: Optional[str],
                     search: Optional[Callable[[str], list[dict]]] = None) -> list[dict]:
    """[{url, domain, tier, search_title}] -- allowlisted, review-shaped,
    one per site, HIGH-tier sites first, then in search order. Both queries
    run at once; results are merged in query order."""
    results = []
    if search is None:
        # Tavily first when a key is set: ONE search already restricted to
        # the allowlist (1 credit), so the specialist query isn't needed.
        tv = tavily_search(f"{search_name(name)} review", allowlist_domains(group))
        if tv:
            results = [tv]
    if not results:
        search = search or default_search
        queries = search_queries(name, group)
        with ThreadPoolExecutor(max_workers=len(queries)) as pool:
            results = list(pool.map(lambda q: search(q) or [], queries))
    seen_domains, seen_urls, hits = set(), set(), []
    for rs in results:
        for r in rs:
            url = (r.get("url") or "").split("#")[0]
            d = domain_of(url)
            tier = tier_of(d)
            if not tier or d in seen_domains or url in seen_urls:
                continue
            if not looks_like_review(r.get("title") or "", url):
                continue
            seen_domains.add(d)
            seen_urls.add(url)
            hits.append({"url": url, "domain": d, "tier": tier, "search_title": r.get("title") or ""})
    hits.sort(key=lambda h: 0 if h["tier"] == "HIGH" else 1)  # stable: keeps search order within a tier
    return hits[:MAX_CANDIDATES]


# ------------------------------------------------------------- extraction

_BLOCK_TAGS = frozenset("p li h1 h2 h3 h4 h5 h6 div section ul ol dt dd blockquote td tr table "
                        "figure main br".split())
_SKIP_TAGS = frozenset("script style noscript svg nav footer header aside form button select "
                       "template iframe figcaption".split())


class _BlockParser(HTMLParser):
    """Flattens an HTML page into (kind, text, article_index, list_id)
    blocks, in document order, skipping navigation, scripts and other
    chrome. A block's kind is 'li' if it sits anywhere inside a list item (a
    pros list is often <li><p>...</p></li>), else its innermost block tag.
    list_id numbers each <ul>/<ol>, so two adjacent lists under one "Pros &
    Cons" heading (PCMag's layout) can still be told apart."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks: list[tuple[str, str, int, int]] = []
        self.meta: dict[str, str] = {}
        self.page_title = ""
        self._stack: list[str] = []
        self._buf: list[str] = []
        self._skip = 0
        self._article = -1
        self._article_depth = 0
        self._articles_seen = 0
        self._lists: list[int] = []
        self._lists_seen = 0
        self._in_title = False

    def _flush(self):
        text = " ".join(" ".join(self._buf).split())
        self._buf = []
        if not text:
            return
        blocks = [t for t in self._stack if t in _BLOCK_TAGS]
        kind = "li" if "li" in blocks else (blocks[-1] if blocks else "div")
        self.blocks.append((kind, text, self._article if self._article_depth else -1,
                            self._lists[-1] if self._lists else -1))

    def handle_starttag(self, tag, attrs):
        if tag == "meta":
            a = dict(attrs)
            key = a.get("property") or a.get("name")
            if key in ("og:site_name", "og:title") and a.get("content"):
                self.meta[key] = a["content"].strip()
            return
        if tag == "title":
            self._in_title = True
            return
        if tag in _SKIP_TAGS:
            self._skip += 1
            return
        if tag == "article":
            if not self._article_depth:
                self._article = self._articles_seen
                self._articles_seen += 1
            self._article_depth += 1
        if tag in _BLOCK_TAGS:
            self._flush()
        if tag in ("ul", "ol"):
            self._lists.append(self._lists_seen)
            self._lists_seen += 1
        if tag != "br":
            self._stack.append(tag)

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
            return
        if tag in _SKIP_TAGS:
            self._skip = max(0, self._skip - 1)
            return
        if tag in _BLOCK_TAGS:
            self._flush()
        if tag in ("ul", "ol") and self._lists:
            self._lists.pop()
        if tag in self._stack:
            while self._stack:
                if self._stack.pop() == tag:
                    break
        if tag == "article" and self._article_depth:
            self._article_depth -= 1

    def handle_data(self, data):
        if self._in_title:
            self.page_title += data
        elif not self._skip:
            self._buf.append(data)


Block = tuple[str, str, int]  # (kind, text, list_id)


def _main_blocks(blocks: list[tuple[str, str, int, int]]) -> list[Block]:
    """The <article> holding the most paragraph text, when the page has one
    holding a real amount of it; otherwise every block on the page. Used for
    QUOTES only -- a sidebar's related-article teasers must not be quoted as
    this review's words. Pros/cons and the verdict are read from the whole
    page, because some sites (PCMag, confirmed 2026-09-23) render them
    outside their <article> element."""
    by_article: dict[int, int] = {}
    for kind, text, art, _l in blocks:
        if art >= 0 and kind == "p":
            by_article[art] = by_article.get(art, 0) + len(text)
    if by_article:
        best, size = max(by_article.items(), key=lambda kv: kv[1])
        if size >= 1500:
            return [(k, t, l) for k, t, a, l in blocks if a == best]
    return [(k, t, l) for k, t, _a, l in blocks]


_MD_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")


def _markdown_blocks(md: str) -> tuple[list[Block], str]:
    """The same (kind, text, list_id) shape from the Markdown the browser
    fallback (web_specs._fetch_page) returns. A run of consecutive bullet
    lines is one list."""
    blocks, title, list_id, in_list = [], "", -1, False
    for raw in (md or "").splitlines():
        line = _MD_LINK.sub(r"\1", raw).strip()
        if not line:
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        bullet = re.match(r"^([-*+]|\d+\.)\s+", line)
        if bullet and not in_list:
            list_id += 1
        in_list = bool(bullet)
        if m:
            text = m.group(2).strip()
            if len(m.group(1)) == 1 and not title:
                title = text
            blocks.append((f"h{len(m.group(1))}", text, -1))
        elif bullet:
            blocks.append(("li", line[bullet.end():].strip(), list_id))
        else:
            blocks.append(("p", line, -1))
    return blocks, title


# Headings a review uses for its own pros and cons lists. "WIRED"/"TIRED"
# is wired.com's (confirmed 2026-09-23). A heading only counts when a short
# list actually follows it, so a stray "For" in body text can't start one.
_PROS_HEAD = re.compile(r"^(pros|the good|for|reasons to buy|what we like|what we liked|we like|likes|"
                        r"positives|advantages|what's good|plus(es)?|the ups|highs|wired)\s*[:.]?$", re.I)
_CONS_HEAD = re.compile(r"^(cons|the bad|against|reasons to avoid|what we don'?t like|what we disliked|"
                        r"we don'?t like|dislikes|negatives|disadvantages|what's bad|minus(es)?|the downs|"
                        r"lows|tired)\s*[:.]?$", re.I)
_BOTH_HEAD = re.compile(r"^pros\s*(&|and|/)\s*cons\s*[:.]?$", re.I)
_VERDICT_HEAD = re.compile(r"\b(verdict|should you buy|conclusion|final thoughts|bottom line|"
                           r"the takeaway|our take)\b", re.I)


def _clean_item(text: str) -> str:
    return text.lstrip("+-–•✓✔✗✘× ").strip()


def _lists_after(blocks: list[Block], i: int, n_lists: int = 1) -> list[list[str]]:
    """The first `n_lists` lists (grouped by list_id) that start right after
    heading i. Falls back, for a single list, to splitting ONE short block
    of sentences ("Great performance. Bright display. ...") -- wired.com's
    layout, which has no list markup at all."""
    lists: list[list[str]] = []
    current, current_id = [], None
    for kind, text, list_id in blocks[i + 1:]:
        if kind != "li":
            if current:
                lists.append(current)
                current, current_id = [], None
                if len(lists) >= n_lists:
                    break
            if not lists and n_lists == 1 and kind in ("div", "p", "dd") and len(text) <= 400:
                parts = [p.strip() for p in re.split(r"(?<=[.;])\s+", text) if p.strip()]
                if len(parts) >= 2 and all(len(p) <= 120 for p in parts):
                    return [[_clean_item(p).rstrip(".;") for p in parts][:MAX_LIST_ITEMS]]
                break
            continue
        if current and list_id != current_id:
            lists.append(current)
            current = []
            if len(lists) >= n_lists:
                break
        current_id = list_id
        if 4 <= len(text) <= 220 and len(current) < MAX_LIST_ITEMS:
            current.append(_clean_item(text))
    if current and len(lists) < n_lists:
        lists.append(current)
    return lists


def extract_pros_cons_verdict(blocks: list[Block]) -> tuple[list[str], list[str], str]:
    pros, cons, verdict = [], [], ""
    for i, (kind, text, _l) in enumerate(blocks):
        if len(text) <= 30 and kind != "li":
            if not pros and not cons and _BOTH_HEAD.match(text):
                both = _lists_after(blocks, i, n_lists=2)
                if len(both) == 2:
                    pros, cons = both
            elif not pros and _PROS_HEAD.match(text):
                pros = (_lists_after(blocks, i) or [[]])[0]
            elif not cons and _CONS_HEAD.match(text):
                cons = (_lists_after(blocks, i) or [[]])[0]
        if not verdict and kind.startswith("h") and _VERDICT_HEAD.search(text):
            nxt = next((t for k, t, _l in blocks[i + 1:i + 4] if k == "p" and len(t) >= 80), "")
            verdict = nxt[:600]
    return pros, cons, verdict


_SENT_SPLIT = re.compile(r"(?<=[.!?])[\"”’)]?\s+(?=[A-Z0-9\"“‘(])")
_BOILERPLATE = re.compile(
    r"subscribe|newsletter|affiliate|commission|sign up|cookie|click here|buy now|©|all rights reserved|"
    r"advertis|read more|related:|you might also like|follow us|our review policy|we may earn|"
    r"price drop|coupon|disclosure|sponsored|at the time of writing|check (the )?price|shop around|"
    r"discount|on sale|deal on", re.I)


def _sentences(paragraphs: list[str]) -> list[str]:
    out = []
    for p in paragraphs:
        for s in _SENT_SPLIT.split(p):
            s = s.strip()
            if 50 <= len(s) <= 280 and "http" not in s and not _BOILERPLATE.search(s):
                out.append(s)
    return out


_TIER_WORDS = ("pro", "max", "plus", "ultra", "mini", "air", "lite", "fe")
_EVALUATIVE = re.compile(
    r"\b(excellent|great|good|superb|fantastic|impressive|solid|strong|smooth|sharp|bright|vivid|reliable|"
    r"best|better|love|recommend|poor|bad|weak|worse|worst|disappoint\w*|lacks?|lacking|struggle\w*|"
    r"issue|problem|annoying|underwhelming|mediocre|sluggish|flimsy|cheap|noticeabl\w+|comfortable|"
    r"uncomfortable|loud|quiet|punchy|muddy|crisp|clear|laggy|hot|warm)\b", re.I)


def mentions_other_model(sentence: str, name: str) -> bool:
    """Does this sentence name a DIFFERENT model of the same line -- 'iPhone
    16', 'iPhone 17 Pro' or 'iPhone Air' in an iPhone 17 review, 'XM6' in a
    WH-1000XM5 one? Reviews compare constantly; a sentence about the
    comparison model must not be shown as a claim about this one (found on
    What Hi-Fi?'s real WH-1000XM5 page, 2026-09-23: "The XM6 offer the same
    codec support ... but are a step up")."""
    from src.resolve.matcher import model_number, squash, tier_markers, tokens

    low = sentence.lower()
    ours = model_number(name)
    our_tiers = tier_markers(name) | {w for w in _TIER_WORDS if re.search(rf"\b{w}\b", name.lower())}
    line_words = [t for t in tokens(name) if not any(c.isdigit() for c in t) and len(t) >= 2]
    for w in line_words:
        for m in re.finditer(rf"\b{re.escape(w)}(?:[\s-]*(\d+\w*))?(?:\s+({'|'.join(_TIER_WORDS)})\b)?", low):
            num, tier = m.group(1), m.group(2)
            if num and ours and squash(num) != ours.value and not ours.value.endswith(squash(num)):
                return True
            if tier and tier not in our_tiers:
                return True
    if ours and ours.strong:
        alpha = re.sub(r"\d", "", ours.value)
        for tok in re.findall(r"\b[a-z]+\d+[a-z0-9]*\b", low):
            t = squash(tok)
            if t != ours.value and not ours.value.endswith(t) and re.sub(r"\d", "", t) and \
                    re.sub(r"\d", "", t) in alpha:
                return True
    # Any OTHER brand's model: "Pixel 10", "Galaxy S25", "OnePlus 15" in an
    # iPhone review (PCMag, 2026-09-23: "The iPhone 17 buries the Pixel 10's
    # Tensor G5 processor" -- tagged Display by the 'pixel' keyword and read
    # as negative by the sentiment model; neither is true of the iPhone).
    name_words = set(re.findall(r"[a-z]+", name.lower()))
    for word, _num in re.findall(r"\b([A-Z][A-Za-z]{2,})\s?(\d{1,3}[A-Za-z]?)\b", sentence):
        w = word.lower()
        if w not in name_words and w not in _SPEC_WORDS:
            return True
    # Short model codes: "S25", "XM6". Ours ("XM5" inside "WH-1000XM5") is
    # recognised by substring of the squashed name; chip and spec codes
    # (A19, M4, G5, IP68, USB4, DDR5, ...) are not products.
    sq_name = squash(name)
    for code in re.findall(r"\b([A-Z]{1,3}\d{1,3}[A-Z]?)\b", sentence):
        c = code.lower()
        if c in sq_name or re.match(r"^(ip|usb|ddr|lpddr|ufs|hdr|lte|sd|pd|qi|wi|bt|[acghmnrvx]\d)", c):
            continue
        return True
    # Another brand, by name, even without a model number (What Hi-Fi?'s
    # WH-1000XM5 review, 2026-09-23: "Sennheiser's premium wireless ANC
    # over-ears undercut the Sonys on price and offer a whopping 60-hour
    # battery life" -- true of the Sennheiser, not of this product).
    for brand in _other_brands(name):
        if re.search(rf"\b{re.escape(brand)}(?:'s)?\b", sentence):
            return True
    # Contrast with THIS model means the sentence is about another one:
    # "... fold away completely (unlike XM5)".
    if ours and re.search(rf"\b(unlike|than(?: the)?|compared (?:to|with)|versus|vs\.?)\s+(?:the\s+)?"
                          rf"[\w-]*{re.escape(ours.value[-3:])}", low.replace("-", "")):
        return True
    return False


# Capitalised words that are followed by a number in normal spec talk and
# are NOT another product: 'iOS 26', 'USB 2', 'Bluetooth 6', 'Wi-Fi 7' ...
# Brand names that are also everyday words or platform/chip names a review
# of someone else's product uses routinely ("Google Assistant", "Intel Core",
# "Nothing beats...", "Noise cancellation") -- never treated as "another
# product" on their own.
_AMBIGUOUS_BRANDS = frozenset({"Nothing", "Ring", "Blink", "Google", "Apple", "Amazon", "Meta",
                               "Microsoft", "Intel", "AMD", "NVIDIA", "Prestige", "Honor", "Valve",
                               "Eureka", "Beats", "Pigeon", "Instant Brands", "Noise", "Lava"})
# Reviewed alongside this demo's products but missing from reddit_terms'
# subreddit-routing list.
_EXTRA_BRANDS = ("boAt", "Skullcandy", "Jabra", "Audio-Technica", "Soundcore", "Redmi", "iQOO",
                 "Tecno", "Infinix", "Garmin", "Fitbit", "Amazfit", "Oura", "Bang & Olufsen",
                 "Shure", "Rode", "Focusrite", "Sonos", "Bowers & Wilkins", "Denon", "Yamaha")


@lru_cache(maxsize=256)
def _other_brands(name: str) -> tuple[str, ...]:
    try:
        from src.collect.reddit_terms import BRAND_SUBREDDITS
        brands = set(BRAND_SUBREDDITS) | set(_EXTRA_BRANDS)
    except ImportError:
        brands = set(_EXTRA_BRANDS)
    low = name.lower()
    return tuple(b for b in sorted(brands - _AMBIGUOUS_BRANDS)
                 if b.lower() not in low and b.lower().replace(" ", "") not in low.replace(" ", ""))


_SPEC_WORDS = frozenset("""
ios android usb bluetooth wifi fi ip gen generation version series type class level qi hdr dolby atmos
ceramic shield glass gorilla snapdragon dimensity helio tensor exynos kirin bionic chip core cores
ryzen xeon celeron pentium athlon radeon geforce rtx gtx arc ultra intel amd nvidia qualcomm mediatek
windows macos linux ubuntu chrome chromeos office excel photoshop premiere
day days hour hours week weeks month months year years minute minutes percent inch inches watt watts
volt amp mah nits hz khz mhz ghz gb tb mb mp page chapter step top rank star stars out lpddr ddr ufs
""".split())


def select_quotes(paragraphs: list[str], patterns: dict, labels: dict, name: str = "",
                  limit: int = MAX_QUOTES_PER_ARTICLE) -> list[dict]:
    """Up to `limit` sentences that talk about one of this category's
    aspects, preferring evaluative ones ('excellent', 'lacks') and ones with
    a concrete number ('3,000 nits', '19 hours'), spreading across aspects,
    and skipping any that name a different model (mentions_other_model).
    Returned in article order."""
    compiled = {k: re.compile(p, re.I) for k, p in patterns.items()}
    scored = []
    for idx, s in enumerate(_sentences(paragraphs)):
        hits = [k for k, rx in compiled.items() if rx.search(s)]
        if not hits or (name and mentions_other_model(s, name)):
            continue
        score = (len(hits) + (1.5 if re.search(r"\d", s) else 0)
                 + (1.5 if _EVALUATIVE.search(s) else 0))
        scored.append((score, idx, s, hits[0]))
    scored.sort(key=lambda x: (-x[0], x[1]))
    picked, per_aspect = [], {}
    for score, idx, s, aspect in scored:
        if per_aspect.get(aspect, 0) >= MAX_QUOTES_PER_ASPECT:
            continue
        per_aspect[aspect] = per_aspect.get(aspect, 0) + 1
        picked.append((idx, {"text": s, "aspect": aspect, "aspect_label": labels.get(aspect, aspect)}))
        if len(picked) >= limit:
            break
    return [q for _i, q in sorted(picked, key=lambda x: x[0])]


HEAD_NOUN_MAX_WORDS = 8


def tag_aspect(text: str, patterns: dict, labels: dict) -> tuple[Optional[str], Optional[str]]:
    """
    The aspect `text` is about. A short pros/cons item is a noun phrase whose
    head noun comes LAST, so there the latest match wins: "Slow 25W
    charging" is Charging, not Performance (whose pattern also matches
    "slow"), and "Bright, smooth 120-Hz display" is Display. In a full
    sentence the head can sit anywhere ("The camera is slow to focus"), so
    there the taxonomy's own order decides.
    """
    hits = []
    for order, (k, p) in enumerate(patterns.items()):
        starts = [m.start() for m in re.finditer(p, text, re.I)]
        if starts:
            hits.append((max(starts), -order, k))
    if not hits:
        return None, None
    if len(text.split()) <= HEAD_NOUN_MAX_WORDS:
        k = max(hits)[2]
    else:
        k = max(hits, key=lambda h: h[1])[2]  # first in taxonomy order
    return k, labels.get(k, k)


# ------------------------------------------------------------------ fetch

def fetch_html(url: str) -> str:
    """The page's HTML over plain HTTP, "" on any failure or non-200."""
    try:
        import requests

        r = requests.get(url, timeout=HTTP_TIMEOUT_S,
                         headers={"User-Agent": _UA, "Accept-Language": "en-IN,en;q=0.9"})
        return r.text if r.status_code == 200 else ""
    except Exception:  # noqa: BLE001 -- any network failure is just a miss
        return ""


# ------------------------------------------------------------ expert rating
#
# Review sites publish their verdict score as schema.org JSON-LD
# (`Review.reviewRating`) for search engines -- checked 2026-09-24 on six
# real iPhone 17 reviews, all six had one: 91mobiles 8.3/10, PCMag 4.5/5,
# The Verge 8/10, TrustedReviews 4.5/5, What Hi-Fi? 5/5, WIRED 9/10. It is
# read from the page this module already downloads, so it costs nothing
# extra, and it is the reviewer's own number, not something inferred from
# their wording. Only a Review's `reviewRating` is read -- never an
# `aggregateRating`, which is the site's readers' average, not the review.

_LD_JSON_RE = re.compile(r"<script[^>]*type=[\"']?application/ld\+json[\"']?[^>]*>(.*?)</script>", re.I | re.S)


def _as_float(v) -> Optional[float]:
    try:
        return float(str(v).strip())
    except (TypeError, ValueError):
        return None


def _types(obj: dict) -> set[str]:
    t = obj.get("@type")
    return {x.lower() for x in (t if isinstance(t, list) else [t]) if isinstance(x, str)}


def extract_rating(html_text: str) -> Optional[dict]:
    """{value, best, score (0-100), item} from the page's JSON-LD Review, or
    None. `score` is value/best -- "8/10" reads as 80, the way a reader
    takes it, whatever the scale's floor. `item` is the reviewed product's
    name when the markup gives one, so the caller can check it's THIS
    product."""
    found: list[dict] = []

    def walk(obj):
        if isinstance(obj, list):
            for x in obj:
                walk(x)
        elif isinstance(obj, dict):
            rr = obj.get("reviewRating")
            if isinstance(rr, dict) and ("review" in _types(obj) or not _types(obj)):
                found.append(obj)
            for k, v in obj.items():
                if k != "aggregateRating":
                    walk(v)

    for block in _LD_JSON_RE.findall(html_text or ""):
        try:
            walk(json.loads(block.strip().removeprefix("<!--").removesuffix("-->")))
        except (json.JSONDecodeError, ValueError):
            continue
    for review in found:
        rr = review["reviewRating"]
        value = _as_float(rr.get("ratingValue"))
        best = _as_float(rr.get("bestRating"))
        if value is None:
            continue
        if best is None:  # no stated scale: the smallest common one that fits
            best = next((b for b in (5.0, 10.0, 100.0) if value <= b), None)
        if not best or best <= 0 or not 0 <= value <= best:
            continue
        item = review.get("itemReviewed")
        item = item.get("name") if isinstance(item, dict) else None
        return {"value": value, "best": best, "score": round(100 * value / best),
                "item": item if isinstance(item, str) else None}
    return None


def parse_article(html_text: str) -> dict:
    parser = _BlockParser()
    try:
        parser.feed(html_text or "")
        parser.close()
    except Exception:  # noqa: BLE001 -- malformed HTML degrades to what parsed
        pass
    parser._flush()
    main = _main_blocks(parser.blocks)
    every = [(k, t, l) for k, t, _a, l in parser.blocks]
    h1 = next((t for k, t, _l in every if k == "h1"), "")
    title = h1 or parser.meta.get("og:title") or parser.page_title.strip()
    pros, cons, verdict = extract_pros_cons_verdict(every)
    site = re.sub(r"[\s|:\-–]+$", "", parser.meta.get("og:site_name", "")).strip()
    return {"title": title, "site_name": site,
            "paragraphs": [t for k, t, _l in main if k == "p"],
            "pros": pros, "cons": cons, "verdict": verdict,
            "rating": extract_rating(html_text)}


def parse_markdown_article(md: str) -> dict:
    blocks, title = _markdown_blocks(md)
    pros, cons, verdict = extract_pros_cons_verdict(blocks)
    return {"title": title, "site_name": "", "paragraphs": [t for k, t, _l in blocks if k == "p"],
            "pros": pros, "cons": cons, "verdict": verdict, "rating": None}


def _is_about(article_title: str, name: str) -> bool:
    """Is this article about THIS product? matcher.similarity first. Its
    fallback exists because review titles carry numbers of their own that
    the matcher reads as a model number and vetoes on -- confirmed on real
    titles, 2026-09-23: "After Testing All 4 Models, I Can Say the iPhone
    17 Is the One to Buy" (PCMag; '4') and "Apple iPhone 17 Review - Pros
    and cons, Verdict | 91Mobiles" ('91mobiles'). So: accepted anyway if the
    product's own model token is in the title, most of its name is, and the
    title names no tier the product doesn't have (an 'iPhone 17 Pro review'
    is still rejected for the iPhone 17)."""
    from src.resolve.matcher import model_number, similarity, squash, tier_markers, tokens

    if not article_title:
        return False
    if similarity(name, article_title) >= MIN_TITLE_SIMILARITY:
        return True
    words = set(re.findall(r"[a-z0-9]+", article_title.lower()))
    ours = model_number(name)
    if ours:
        present = ours.value in squash(article_title) if ours.strong else ours.value in words
        if not present:
            return False
    want = tokens(name)
    if not want:
        return False
    share = sum(1 for t in want if t in words) / len(want)
    extra_tiers = tier_markers(article_title) - tier_markers(name)
    return share >= (0.6 if ours else 0.8) and not extra_tiers


def fetch_articles(name: str, hits: list[dict],
                   fetch: Callable[[str], str] = None,
                   browser_fetch: Callable[[str], str] = None) -> list[dict]:
    """Fetch and parse the candidate pages; keep the ones that are really
    about this product and have something to show. At most MAX_ARTICLES,
    in `hits` order."""
    fetch = fetch or fetch_html
    if browser_fetch is None:
        from src.collect.web_specs import _fetch_page as browser_fetch

    with ThreadPoolExecutor(max_workers=HTTP_WORKERS) as pool:
        pages = list(pool.map(lambda h: fetch(h["url"]), hits))

    parsed = [parse_article(page) if page else None for page in pages]
    # The browser is slow and capped: spend it on the HIGH-tier pages that
    # plain HTTP couldn't read, in search order.
    need = [i for i, a in enumerate(parsed) if (not a or not a["paragraphs"])
            and (not hits[i]["search_title"] or _is_about(hits[i]["search_title"], name))]
    need.sort(key=lambda i: 0 if hits[i]["tier"] == "HIGH" else 1)
    # ...and only when plain HTTP came back short: each browser page costs
    # ~10 s in series, which was most of a 23-30 s lookup for products that
    # already had 4-5 readable reviews (Sony WH-1000XM5, iPhone 15, 2026-09-28).
    usable = sum(1 for h, a in zip(hits, parsed)
                 if a and a["paragraphs"] and _is_about(a["title"] or h["search_title"], name))
    if usable >= ENOUGH_WITHOUT_BROWSER:
        need = []
    for i in need[:MAX_BROWSER_FALLBACKS]:
        md = browser_fetch(hits[i]["url"])
        parsed[i] = parse_markdown_article(md) if md else None

    articles = []
    for hit, art in zip(hits, parsed):
        if len(articles) >= MAX_ARTICLES:
            break
        if not art or not (art["paragraphs"] or art["pros"] or art["cons"]):
            continue
        if not _is_about(art["title"] or hit["search_title"], name):
            continue
        rating = art.get("rating")
        if rating and rating.get("item") and not _is_about(rating["item"], name):
            art = {**art, "rating": None}  # the markup rates some other product
        articles.append({**art, **hit})
    return articles


# --------------------------------------------------------------- assemble

def _default_sentiment(texts: list[str]) -> list[str]:
    from src.intelligence.sentiment import analyze_sentiment_batch

    return [r["label"] for r in analyze_sentiment_batch(texts)] if texts else []


def _outlet_name(article: dict) -> str:
    name = (article.get("site_name") or "").strip()
    return name if 2 <= len(name) <= 40 else article["domain"]


def build_highlights(articles: list[dict], patterns: dict, labels: dict) -> dict:
    """
    {liked: [...], disliked: [...], from_lists: bool, n_reviews}. Each item:
    {aspect, aspect_label, text, text_outlet, outlets, n_outlets}.

    `text` is ONE outlet's words (`text_outlet`); `outlets` are all the
    reviews that made a point on the same side about the same aspect, each
    in their own words. So "Pro-level display" is shown as PCMag's line,
    with "6 of 6 reviews" beside it -- never as if six outlets wrote it.

    Built from the reviewers' own Pros/Cons lists whenever any article has
    them: a reviewer's list is their own summary, where a lifted sentence
    needs an aspect regex AND a sentiment model to both be right. Real case
    that decided this (2026-09-23): a PCMag sentence praising the iPhone's
    chip against the Pixel 10 came out tagged Display and Negative. Only if
    no article has a list do the labelled quotes stand in.
    """
    from_lists = any(a.get("pros") or a.get("cons") for a in articles)
    out = {"from_lists": from_lists, "n_reviews": len(articles)}
    for side, list_key, sentiment in (("liked", "pros", "positive"), ("disliked", "cons", "negative")):
        by_aspect: dict[str, dict] = {}
        loose: list[dict] = []
        for a in articles:
            outlet = _outlet_name(a)
            if from_lists:
                candidates = a.get(list_key, [])
            else:
                candidates = [q["text"] for q in a.get("quotes", []) if q.get("sentiment") == sentiment]
            for text in candidates:
                key, label = tag_aspect(text, patterns, labels)
                if key is None:
                    loose.append({"aspect": None, "aspect_label": None, "text": text,
                                  "text_outlet": outlet, "outlets": [outlet], "n_outlets": 1})
                    continue
                e = by_aspect.setdefault(key, {"aspect": key, "aspect_label": label, "text": text,
                                               "text_outlet": outlet, "outlets": []})
                if outlet not in e["outlets"]:
                    e["outlets"].append(outlet)
                if len(text) < len(e["text"]):  # the most concise line says it best
                    e["text"], e["text_outlet"] = text, outlet
        ranked = sorted(by_aspect.values(), key=lambda e: -len(e["outlets"]))
        items = [{**e, "n_outlets": len(e["outlets"])} for e in ranked]
        items += loose[:max(0, MAX_HIGHLIGHTS - len(items))]
        out[side] = items[:MAX_HIGHLIGHTS]
    return out


def assemble(title: str, articles: list[dict],
             sentiment: Callable[[list[str]], list[str]] = None) -> dict:
    from src.intelligence.aspect_taxonomy import detect_category, taxonomy_for

    taxonomy = taxonomy_for(detect_category(title))
    patterns = {k: v["pattern"] for k, v in taxonomy.items()}
    labels = {k: v["label"] for k, v in taxonomy.items()}
    from src.collect.web_specs import short_title

    name = short_title(title or "")
    for a in articles:
        verdict = a.get("verdict") or ""
        # The verdict is shown on its own; don't quote it back underneath.
        a["quotes"] = [q for q in select_quotes(a.get("paragraphs", []), patterns, labels, name=name)
                       if q["text"] not in verdict]
    texts =[q["text"] for a in articles for q in a["quotes"]]
    try:
        labs = (sentiment or _default_sentiment)(texts)
    except Exception:  # noqa: BLE001 -- quotes still show, just unlabelled
        labs = [None] * len(texts)
    it = iter(labs)
    for a in articles:
        for q in a["quotes"]:
            q["sentiment"] = next(it, None)
    shown = [{"outlet": _outlet_name(a), "domain": a["domain"], "url": a["url"],
              "title": a.get("title") or a.get("search_title", ""), "tier": a["tier"],
              "verdict": a.get("verdict", ""), "pros": a.get("pros", []), "cons": a.get("cons", []),
              "quotes": a["quotes"],
              "rating": ({k: a["rating"][k] for k in ("value", "best", "score")} if a.get("rating") else None)}
             for a in articles]
    return {"available": bool(shown),
            "reason": None if shown else "No editorial review of this product was found.",
            "articles": shown,
            "highlights": build_highlights(articles, patterns, labels),
            "ratings": expert_ratings(shown)}


def expert_ratings(shown: list[dict]) -> dict:
    """{n, mean (0-100) or None, items: [{outlet, value, best, score}]} --
    the reviewers' own published scores, for the Product Score."""
    items = [{"outlet": a["outlet"], **a["rating"]} for a in shown if a.get("rating")]
    mean = round(sum(i["score"] for i in items) / len(items)) if items else None
    return {"n": len(items), "mean": mean, "items": items}


# ------------------------------------------------------------------ cache

def _cache_load() -> dict:
    try:
        with CACHE_PATH.open("r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        return {r["key"]: r for r in rows if isinstance(r, dict) and "key" in r}
    except (OSError, json.JSONDecodeError):
        return {}


def _cache_get(key: str) -> Optional[dict]:
    row = _cache_load().get(key)
    if not row:
        return None
    try:
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(row["cached_at"])).total_seconds()
    except (KeyError, TypeError, ValueError):
        return None
    data = row.get("data") or {}
    return data if age <= (FOUND_TTL_S if data.get("available") else MISS_TTL_S) else None


def _cache_put(key: str, data: dict) -> None:
    try:
        rows = _cache_load()
        rows[key] = {"key": key, "cached_at": datetime.now(timezone.utc).isoformat(), "data": data}
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with CACHE_PATH.open("w", encoding="utf-8") as f:
            for row in rows.values():
                f.write(json.dumps(row) + "\n")
    except OSError:
        pass


def _miss(reason: str) -> dict:
    return {"available": False, "reason": reason, "articles": [],
            "highlights": {"liked": [], "disliked": [], "from_lists": False, "n_reviews": 0},
            "ratings": {"n": 0, "mean": None, "items": []}}


# ----------------------------------------------------------------- public

# Bumped when the cached payload's shape changes, so an older entry is
# refetched instead of served without the new fields (v2, 2026-09-24:
# per-article `rating` and the `ratings` summary).
CACHE_VERSION = "v3"  # v3: SearXNG search (2026-09-28); re-look products a v2 miss skipped


def _cache_key(title: str) -> tuple[str, Optional[str]]:
    from src.collect.web_specs import _key, short_title

    name = short_title(title or "")
    key = _key(name)
    return name, (f"{CACHE_VERSION}:{key}" if key else None)


def cached_expert_reviews(title: str) -> Optional[dict]:
    """Whatever collect_expert_reviews has cached for this product, or None
    -- never searches or fetches. For callers that must stay instant (the
    Product Score) and just use expert data once it exists."""
    _name, key = _cache_key(title)
    return _cache_get(key) if key else None


def collect_expert_reviews(title: str) -> dict:
    """
    {available, reason, articles: [{outlet, domain, url, title, tier,
    verdict, pros, cons, rating, quotes: [{text, aspect, aspect_label,
    sentiment}]}], highlights: {liked, disliked}, ratings: {n, mean, items},
    group}. Cached; never raises.
    """
    name, key = _cache_key(title)
    if not key:
        return _miss("No product name to search for.")
    cached = _cache_get(key)
    if cached is not None:
        return cached
    try:
        group = research_group(title)
        hits = find_review_urls(name, group)
        if not hits:
            data = _miss("No editorial review of this product was found on the sites we read.")
        else:
            data = assemble(title, fetch_articles(name, hits))
        data["group"] = group
    except Exception as e:  # noqa: BLE001 -- the tab must render, whatever happened
        return _miss(f"Research lookup failed ({type(e).__name__}).")
    _cache_put(key, data)
    return data
