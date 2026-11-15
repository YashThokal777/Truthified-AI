"""
Amazon.in collection via OpenCLI (part of Agent Reach), browser-session
backend.

WHY THIS EXISTS
    The 2nd-review panel's feedback was that the system must scrape live,
    during a real pipeline run, for whatever product a viewer types -- not
    only serve the pre-built batch corpus (see REVIEW_GUIDE.md). Amazon.in
    is the natural first live source for that: real per-unit review dates
    (unlike Flipkart's month-only resolution) and this project's own primary
    India retail marketplace target.

WHY NO DEDICATED `amazon` ADAPTER
    `amazon_opencli.py` already drives OpenCLI's structured `amazon`
    adapter -- but confirmed live via `opencli amazon search --help`, that
    adapter is hardcoded to `Domain: amazon.com`, with no marketplace/region
    flag to point it at amazon.in.

EVERYTHING USES `opencli browser open`/`extract` -- `web read` WAS TRIED AND
DROPPED FOR SEARCH TOO
    `web read` never worked on an individual product or /product-reviews/
    page -- confirmed live 2026-08-20: `opencli web read --url
    https://www.amazon.in/product-reviews/B0CKRC958Z --stdout true` fails
    outright with "Cannot read properties of undefined (reading
    'parentNode')", an internal error in opencli's own readability-style
    extraction, not a real navigation or access problem -- the exact same URL
    opens and renders completely normally (title "Amazon.in:Customer
    reviews: boAt Rockerz 255 Pro+...") via the session-based `opencli
    browser <session> open <url>` + `opencli browser <session> extract` pair
    used below by `_fetch_reviews_page`.

    Search itself used `web read` for exactly this reason at first --
    confirmed live 2026-08-20 to return a full, clean Markdown dump of a real
    "boat rockerz 255 pro" search, one subprocess call instead of three. That
    stopped being reliable: confirmed live 2026-09-16 against "iphone 17",
    `web read` on the SAME search URL that still worked fine for other
    queries came back as the account's own shopping-cart mini-widget (a
    completely unrelated "Subtotal ... 4 items" panel, none of them phones)
    with the real result grid left unrendered behind a
    "来自 iframe: https://www.amazon.in/s?k=iphone+17" marker -- reproduced
    twice in a row, not a one-off flake. `_fetch_reviews_page`'s session-based
    open/extract against the identical URL returned the real result grid
    (iPhone 17, ASIN B0FQFYXCC4, confirmed against the live listing) both
    times. Likely cause: `web read`'s single-pass extraction is content this
    account's client-side cart/promo overlays can occasionally win a race
    against, the same class of DOM-timing problem that broke it for
    script-heavy product pages a month earlier; the session-based
    open/extract pair waits for the real page instead of racing it. Search
    now goes through `_fetch_reviews_page` like everything else in this
    module -- `_read_page` (the `web read` wrapper) was removed rather than
    left as unused, dead-but-tempting code for a future caller to reach for.

    One consequence worth knowing: the session-extracted search page's
    product links are amazon.in-RELATIVE (`/iPhone-17-.../dp/B0FQFYXCC4/...`),
    not the absolute `https://www.amazon.in/...` links `web read` returned --
    see _LINK_RE below.

THIS IS A DOCUMENTED ToS DEPARTURE, SAME CATEGORY AS THE OTHER THREE
    OpenCLI (github.com/jackwener/opencli) reaches amazon.in through the
    project owner's own logged-in Chrome session, not a sanctioned API.
    Amazon's Conditions of Use prohibit exactly this kind of automated
    access without written permission -- the same departure amazon_opencli.py
    and flipkart_opencli.py already record for amazon.com and Flipkart, and
    reddit_opencli.py records for Reddit. Decided by the project owner,
    recorded rather than laundered -- see write_provenance().

THE REVIEW-CARD PARSER BELOW IS VERIFIED, NOT GUESSED
    Confirmed live 2026-08-20 against a real amazon.in review page (boAt
    Rockerz 255 Pro+, ASIN B0CKRC958Z, 10 reviews on the first page): every
    field of every review parsed correctly, including a non-English
    (Tamil-language) review. Two things the naive "split on 'N out of 5
    stars'" strategy (flipkart_opencli.py's own technique, which THIS
    module's first draft copied) gets wrong on Amazon's actual markup, and
    why the anchor below is different:

      A review carrying a customer photo renders TWICE in the page's
      Markdown -- once as the real, visible card, and again immediately
      after as a duplicate block feeding an image-lightbox popup (their
      `ref=` query params end `_gw_btm` vs `_gw_pop` respectively). The
      duplicate's rating text is a BARE `_N.N out of 5 stars_`, with no
      surrounding `#####` heading or review-permalink -- so anchoring on
      `##### [_N.N out of 5 stars_ TITLE](/portal/customer-reviews/srp/-/
      REVIEW_ID/ref=cm_cr_arp_d_rvw_ttl...)` (see _REVIEW_HEADER_RE) matches
      only the real card and the duplicate is never even considered, with
      no separate dedup step needed. The bare-marker split flipkart_opencli's
      technique uses would have double-counted every reviewer who attached a
      photo.

      The author's name is not on the line directly above the rating (the
      pattern flipkart_opencli.py's own card layout has) -- it is wrapped in
      its own separate Markdown link a few lines earlier,
      `[NAME](/gp/profile/...)`. _AUTHOR_RE finds the LAST such link before
      each review's header, i.e. the one belonging to THIS card and not an
      earlier one.

    Re-verified 2026-08-20 against two more products spanning different
    categories and brands (Redmi Note 13, a phone; JBL Go 3, a speaker), on
    top of the boAt earbuds case above -- surfacing two more real bugs, both
    fixed and covered by _is_video_chrome_line / the label-stripping order
    below, not left as known limitations: a VIDEO-carrying review (as
    opposed to a photo one) renders its player widget's UI chrome
    ("Video Player is loading.", "Current Time", "1x", caption-menu items,
    ...) directly ahead of the real body, and search-result titles were
    never actually losing their "## " Markdown heading prefix in practice --
    the anchored heading-prefix pattern cannot match a label that starts
    with the blank lines the
    surrounding link syntax puts before the "##", so `.strip()` has to run
    first.

WHY product_id AND query ARE BOTH CALLER-SUPPLIED, NOT DERIVED FROM A CATALOGUE
    Unlike amazon_opencli.py (which walks phone_catalogue.PHONES, a fixed
    list), this module has no fixed product list to walk -- it exists so
    src/collect/amazon_in_live.py can call it for ANY product_id/query pair,
    including one just minted for a product that has never been seen before.
    `collect_for_query(product_id, query)` deliberately mirrors
    reddit_opencli.collect_for_product's and youtube_loader.collect_for_product's
    signature shape so all three drop into the same lazy-collection pattern.

MATCHING, AND WHY IT IS LOOSER THAN amazon_opencli.py's
    amazon_opencli.py validates every candidate against phone_catalogue's
    hand-tuned keyword/exclude rules. There is no such rule list for an
    arbitrary typed query, so this reuses src.resolve.matcher's own
    similarity primitives (trigram_containment, token_overlap) -- the same
    ones the search box's own product resolution already relies on -- as a
    loose relevance gate against Amazon's own top search result, rather than
    inventing a second, unvalidated matching scheme.

RUN IT
    python -m src.collect.amazon_in_opencli "boat rockerz 255 pro"
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.collect.bridge_lock import OPENCLI_WINDOW_ARGS, one_browser_job
from src.preprocess.schema import OpinionUnit
from src.resolve.matcher import (accessory_markers, model_number, tier_markers, token_overlap,
                                 trigram_containment)

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PROGRESS = DATA_DIR / "amazon_in_opencli_progress.json"
PROVENANCE = DATA_DIR / "amazon_in_opencli_PROVENANCE.md"

REQUEST_SLEEP = 2.0        # seconds after every `open` (page load); real browser, real account
CLI_TIMEOUT = 90           # seconds per opencli subprocess call
MAX_CANDIDATES = 6         # search results checked before giving up on a query
MIN_RELEVANCE = 0.3        # loose gate against Amazon's own top result -- see module docstring
REVIEW_LIMIT = 20          # review cards kept per product

# Fixed, reused across every call: opencli's own doc recommends this to keep
# a tab's state alive across a sequence of open/extract/close, and this
# collector's REQUEST_SLEEP throttle already serialises calls one at a time,
# so nothing here needs a fresh session name per product.
_SESSION = "truthified-amazon-in"


class OpenCliError(RuntimeError):
    """opencli failed, timed out, or returned something unparseable."""


_OPENCLI = shutil.which("opencli")

# Same Windows cmd.exe `&`-splitting hazard flipkart_opencli.py documents in
# detail: opencli's npm .cmd shim is executed VIA cmd.exe even with
# shell=False, so an unescaped `&` in a URL argument splits the command line
# in two. Every URL builder below (see search_amazon_in, _reviews_url)
# constructs single-query-param URLs so `&` never appears; this regex refuses
# anything that slips through rather than trying to escape it.
_UNSAFE_URL_CHARS = re.compile(r"[&|<>^\"'\r\n\t\x00]")


def _require_opencli() -> None:
    if _OPENCLI is None:
        raise OpenCliError(
            "opencli not found on PATH. Install: "
            "agent-reach install --system --channels web\n"
            "Then connect the browser extension; verify with `opencli doctor`."
        )


def _browser_cmd(*args: str) -> dict:
    """Run `opencli browser <_SESSION> <args...>` and parse its JSON stdout
    -- unlike `web read`, these subcommands print JSON by default, no
    `-f json` needed (confirmed live)."""
    _require_opencli()
    cmd = [_OPENCLI, "browser", _SESSION, *args, *OPENCLI_WINDOW_ARGS]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, timeout=CLI_TIMEOUT, shell=False,
            encoding="utf-8", errors="replace",
        )
    except FileNotFoundError as e:
        raise OpenCliError(f"could not execute {_OPENCLI!r}: {e}")
    except subprocess.TimeoutExpired:
        raise OpenCliError(f"opencli timed out after {CLI_TIMEOUT}s: browser {' '.join(args)}")
    finally:
        # Pace only the command that makes the SITE load something. `open`
        # navigates; `extract`/`eval`/`close` work on the page already in
        # the tab, so waiting after them only slowed every fetch by ~4s
        # without making us any gentler on the site: consecutive
        # navigations are still at least REQUEST_SLEEP apart.
        if args and args[0] == "open":
            time.sleep(REQUEST_SLEEP)

    if proc.returncode != 0:
        raise OpenCliError(f"opencli failed (browser {' '.join(args)}): "
                           f"{proc.stderr.strip()[:400]}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise OpenCliError(f"could not parse opencli output as JSON: {e}")


@one_browser_job(busy_error=OpenCliError)
def _fetch_reviews_page(url: str) -> str:
    """The review page's full Markdown, via a session-based open/extract/
    close rather than `web read` -- see module docstring for why. The tab is
    always released (`close`), even on failure; a failed close is logged to
    nowhere and swallowed rather than masking the real error, since leaking
    one tab is a far smaller problem than losing the actual failure reason."""
    if _UNSAFE_URL_CHARS.search(url):
        raise OpenCliError(
            f"refusing to pass a URL containing a shell metacharacter to "
            f"opencli (see _UNSAFE_URL_CHARS): {url!r}"
        )
    try:
        _browser_cmd("open", url)
        # 60000: comfortably above the ~23K chars a real 10-review first page
        # used (confirmed live) -- one call, no next_start_char pagination,
        # for the review volume this collector actually needs.
        data = _browser_cmd("extract", "--chunk-size", "60000")
        return data.get("content", "") or ""
    finally:
        try:
            _browser_cmd("close")
        except OpenCliError:
            pass


# --------------------------------------------------------------------- search

# Amazon search-result cards render as `[TITLE](.../dp/ASIN/...)`, confirmed
# live -- the ASIN is pulled from the href itself (_asin_from_url) rather
# than from the card body, since the URL is the one part of a product link
# every plausible Markdown rendering preserves intact. The href itself is
# amazon.in-RELATIVE from _fetch_reviews_page's session-based extraction
# (`/iPhone-17-.../dp/B0FQFYXCC4/...`), unlike the absolute
# `https://www.amazon.in/...` links the now-removed `web read` path used to
# return -- see module docstring's 2026-09-16 finding -- so this matches
# either an absolute amazon.in link or a bare leading-slash path; _ASIN_RE's
# own `/dp/` or `/gp/product/` requirement is what actually scopes it to a
# real product link either way.
# Sponsored cards' links are Amazon's own `/sspa/click?...&url=%2F...%2Fdp%2F
# ASIN%2F...` redirect wrapper -- URL-ENCODED, so `%2Fdp%2F` never matches
# _ASIN_RE's literal `/dp/` and sponsored results are skipped as a side
# effect of that, not a deliberate sponsored-flag check (there is none here,
# unlike amazon_opencli.py's structured `is_sponsored` field).
_LINK_RE = re.compile(r"\[([^\]]*)\]\(((?:https://www\.amazon\.in)?/[^)\s]+)\)")
_ASIN_RE = re.compile(r"/(?:dp|gp/product)/([A-Z0-9]{10})(?:[/?]|$)")
# Search-result titles are Markdown H2 headings ("## boAt Rockerz ..."),
# confirmed live -- stripped so the relevance gate scores the title text
# itself, not "## " plus the title.
_HEADING_PREFIX_RE = re.compile(r"^#+\s*")


def _asin_from_url(url: str) -> Optional[str]:
    m = _ASIN_RE.search(url)
    return m.group(1) if m else None


def search_amazon_in(query: str) -> list[tuple[str, str]]:
    """[(title, asin), ...] in Amazon.in's own relevance order, deduplicated
    on ASIN (the same product's image link and title link both match
    _LINK_RE in principle, though in practice the image link's alt text
    itself contains a `]` and never matches -- see _LINK_RE's own comment)."""
    url = "https://www.amazon.in/s?k=" + urllib.parse.quote(query)
    text = _fetch_reviews_page(url)
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for label, href in _LINK_RE.findall(text):
        asin = _asin_from_url(href)
        if not asin or asin in seen:
            continue
        # .strip() BEFORE the heading-prefix regex, not after: the raw label
        # is "\n\n## Title\n\n" (blank lines from the surrounding Markdown
        # link syntax), and ^#+ never matches a string that starts with
        # "\n" -- confirmed live 2026-08-20, a JBL Go 3 search returned every
        # title still carrying its "## " prefix before this fix.
        label = " ".join(_HEADING_PREFIX_RE.sub("", label.strip()).split())
        if not label or len(label) < 4:  # image alt text is often empty or ""
            continue
        seen.add(asin)
        out.append((label, asin))
    return out


def _reviews_url(asin: str) -> str:
    return f"https://www.amazon.in/product-reviews/{asin}"


def _identity_conflict(query: str, title: str) -> bool:
    """True when `title` is visibly a DIFFERENT product from `query`: the query
    names a tier ("pro", "max", ...) the title does not carry exactly, or both
    name a model number and they differ. The loose relevance gate below cannot
    see this -- CONFIRMED LIVE 2026-10-13: "iphone 17 pro" passed it for the
    first hit, an iPhone 16, and the whole product page (photos, specs,
    reviews) was that phone's. A query that names no tier or model is
    untouched, so a generic query still takes Amazon's top result. Judged on
    the head of the title, before the first ":" or ",": the spec list after
    it carries tokens ("IPX7", "A18") that are not the model."""
    head = re.split(r"[:|,]", title, maxsplit=1)[0]
    # An accessory is not the product it is made for ("Micro HDMI to HDMI
    # Cable ... for Raspberry Pi 4/400" for the query "raspberry pi 400").
    # Confirmed live 2026-10-16: the cable's page, photos and reviews were
    # shown as the Pi's. An accessory noun in the title's head that the query
    # lacks is a conflict, unless it is only bundled ("earbuds with charging
    # case"), or the query itself asks for the accessory.
    hw = re.findall(r"[a-z0-9]+", head.lower())
    bundled = {w for i, w in enumerate(hw)
               if {"with", "and", "plus"} & set(hw[max(0, i - 3):i])}
    foreign = ((accessory_markers(head) - {"kit"}) | ({"supply"} & set(hw))) - bundled
    if foreign - accessory_markers(query) - set(re.findall(r"[a-z0-9]+", query.lower())):
        return True
    qt = tier_markers(query)
    if qt and qt != tier_markers(head):
        return True
    qm, tm = model_number(query), model_number(head)
    return bool(qm and tm and qm.value != tm.value)


def find_listing(query: str) -> Optional[tuple[str, str, str]]:
    """Search Amazon.in for `query`; return (title, asin, reviews_url) of the
    first candidate whose title clears a loose relevance bar against the
    query, or None -- meaning the search RAN and nothing matched. See module
    docstring on why this gate is looser than amazon_opencli.py's
    keyword/exclude rules -- there is no hand-tuned rule list for an
    arbitrary typed query.

    OpenCliError from the search itself is DELIBERATELY NOT CAUGHT HERE --
    it propagates to collect_for_query's own try/except, which is what lets
    that caller tell "the search failed" (retry next view) apart from "the
    search ran and found nothing" (cached as a real empty result). A version
    of this function used to catch it and return None either way; confirmed
    live 2026-08-20 that this permanently marked a product "attempted" with
    zero evidence on a single transient opencli daemon hiccup -- the same
    failure mode reddit_opencli.collect_for_product's own docstring warns
    against, reintroduced here by accident and then caught by an end-to-end
    live re-test, not a unit test."""
    results = search_amazon_in(query)

    for title, asin in results[:MAX_CANDIDATES]:
        relevance = max(trigram_containment(query, title), token_overlap(query, title))
        if relevance < MIN_RELEVANCE or _identity_conflict(query, title):
            continue
        return title, asin, _reviews_url(asin)
    return None


# ------------------------------------------------------------------ reviews

# Anchors a REAL review card, and only a real one -- see module docstring on
# why a photo-carrying review's duplicate popup block (a bare
# "_N.N out of 5 stars_" with no heading or permalink) does NOT match this
# and is never even considered, no separate dedup step needed. Confirmed
# live 2026-08-20 against B0CKRC958Z's review page: 10/10 cards parsed
# correctly, including a Tamil-language one.
_REVIEW_HEADER_RE = re.compile(
    r"#####\s*\[_(\d(?:\.\d)?) out of 5 stars_\s+([^\]]*)\]"
    r"\(/portal/customer-reviews/srp/-/([A-Za-z0-9]+)/ref=cm_cr_arp_d_rvw_ttl"
)

# The reviewer's name is its own separate link, `[NAME](/gp/profile/...)`, a
# few lines above the header -- confirmed live, not on the line directly
# above the rating the way flipkart_opencli.py's cards are.
_AUTHOR_RE = re.compile(r"\[([^\]]*)\]\(/gp/profile/")

# "Reviewed in India on 29 October 2024" -- India's Amazon renders a day-
# month-year date with no comma, unlike amazon_opencli.py's US "June 27,
# 2026" (_INDIA_DATE_RE below reuses this same pattern for parsing).
_DATE_RE = re.compile(r"Reviewed in India on\s+(\d{1,2}\s+[A-Za-z]+\s+\d{4})")

# Where a card's real content ends and its footer (or a photo-review's
# duplicate popup block, which always opens with a customer-image line)
# begins. Confirmed live: every one of these appears verbatim.
_STOP_MARKERS = ("people found this helpful", "person found this helpful",
                  "Sending feedback...", "Report", "Images in this review")


def _is_stop_line(line: str) -> bool:
    return line.startswith("![") or any(m in line for m in _STOP_MARKERS)


# A review carrying a VIDEO (not a photo) renders that video's player widget
# -- its own UI chrome, not reviewer content -- directly ahead of the real
# body. Confirmed live 2026-08-20 (JBL Go 3, review "Review after 1yr of
# heavy usage"): without this filter, "The video showcases the product in
# use...", "Video Player is loading.", "Current Time", "Duration",
# "Loaded: 0%", playback-speed lines like "1x" and the player's caption/
# chapter menu items all landed IN the stored review text, ahead of what the
# reviewer actually wrote. Fixed Markdown Amazon's own player emits, not
# reviewer-authored text, so filtered out by content rather than position --
# unlike the metadata line, this can repeat an unknown number of lines.
_VIDEO_CHROME_MARKERS = (
    "Video Player is loading", "Current Time", "Duration", "Loaded:",
    "Stream Type", "Remaining Time", "Chapters", "descriptions off",
    "Captions off", "default, selected", "captions settings",
    "The video showcases the product",
)
_PLAYBACK_SPEED_RE = re.compile(r"^[\d.]+x$")


def _is_video_chrome_line(line: str) -> bool:
    return (line.startswith("[](javascript:void")
            or bool(_PLAYBACK_SPEED_RE.match(line))
            or any(m in line for m in _VIDEO_CHROME_MARKERS))


def _parse_reviews(text: str) -> list[dict]:
    """
    Splits the review page's Markdown on _REVIEW_HEADER_RE -- which captures
    rating, title and the review's own permalink id in one match -- then
    reads each card's author from the text BEFORE its header and its date/
    verified-purchase badge/body from the text AFTER, stopping body
    collection at the first footer or duplicate-popup marker.

    A card with no recognisable "Reviewed in India on ..." date line is
    skipped rather than guessed, same discipline flipkart_opencli.py and
    amazon_opencli.py both apply to their own unparseable cases -- though
    none were seen in the live page this was verified against.
    """
    matches = list(_REVIEW_HEADER_RE.finditer(text))
    reviews = []
    for i, m in enumerate(matches):
        pre = text[matches[i - 1].end() if i > 0 else 0:m.start()]
        seg_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        seg = text[m.end():seg_end]

        authors = _AUTHOR_RE.findall(pre)
        author = " ".join(authors[-1].split()) if authors else None

        lines = [l.strip() for l in seg.split("\n") if l.strip()]
        date_idx = next((j for j, l in enumerate(lines) if _DATE_RE.search(l)), None)
        if date_idx is None:
            continue
        date_text = _DATE_RE.search(lines[date_idx]).group(1)

        # The line right after the date is the "Colour: X Style: Y
        # [Verified Purchase]" metadata line, when present -- not part of
        # the review body. Skipped only when actually recognised as that
        # line, so a body that happens to start on the very next line isn't
        # eaten by mistake.
        verified = False
        body_start = date_idx + 1
        if body_start < len(lines):
            meta_line = lines[body_start]
            if "Verified Purchase" in meta_line or meta_line.startswith("[Colour"):
                verified = "Verified Purchase" in meta_line
                body_start += 1

        body_lines = []
        for l in lines[body_start:]:
            if _is_stop_line(l):
                break
            # Only skips LEADING chrome, before any real content has been
            # collected -- a legitimate body line mentioning "Duration" or
            # similar mid-review is never at risk once body_lines is non-empty.
            if not body_lines and _is_video_chrome_line(l):
                continue
            body_lines.append(l)
        body = " ".join(body_lines).strip()

        try:
            rating = float(m.group(1))
        except ValueError:
            rating = None

        reviews.append({
            "rating": rating, "title": " ".join(m.group(2).split()), "body": body,
            "author": author, "date_text": date_text, "verified": verified,
        })
    return reviews[:REVIEW_LIMIT]


_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11,
    "december": 12,
}
_INDIA_DATE_RE = re.compile(r"(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})")


def _review_timestamp(date_text: Optional[str]) -> Optional[datetime]:
    """'29 October 2024' -> UTC midnight that day. Day resolution only, same
    limitation amazon_opencli.py documents for amazon.com -- Amazon's review
    page never gives a clock time on either marketplace."""
    if not date_text:
        return None
    m = _INDIA_DATE_RE.search(date_text)
    if not m:
        return None
    day, month_name, year = m.groups()
    month = _MONTHS.get(month_name.lower())
    if month is None:
        return None
    try:
        return datetime(int(year), month, int(day), tzinfo=timezone.utc)
    except ValueError:
        return None


def _hash_author(author: Optional[str]) -> str:
    return hashlib.sha256((author or "Amazon Customer").encode("utf-8")).hexdigest()


def _to_opinion_unit(review: dict, product_id: str, source_url: str) -> Optional[OpinionUnit]:
    ts = _review_timestamp(review.get("date_text"))
    if ts is None:
        return None
    body = (review.get("body") or "").strip()
    title = (review.get("title") or "").strip()
    text = f"{title}\n{body}".strip() if body else title
    if not text:
        return None
    return OpinionUnit(
        text=text,
        source="amazon",
        timestamp=ts,
        author_hash=_hash_author(review.get("author")),
        rating=review.get("rating"),
        product_id=product_id,
        source_url=source_url,
        verified_purchase=review.get("verified"),
    )


def collect_for_query(product_id: str, query: str,
                       asin: Optional[str] = None) -> tuple[list[OpinionUnit], Optional[str]]:
    """
    Collect opinion units for one free-text query.

    `asin` -- pass this when the caller already knows the EXACT listing
    (e.g. the specific card a person picked from /api/resolve's candidate
    grid), skipping find_listing's own search-and-relevance-score entirely
    and going straight to that listing's review page. Added 2026-09-23:
    without it, two candidates the user can tell apart on screen -- "Pi 5
    8GB" and "Pi 5 4GB" -- were re-searched by their own title text and
    could still converge on the SAME top-ranked Amazon hit (a title that
    specific usually, not always, re-finds itself at rank 1), silently
    collecting one variant's reviews under the other's name with no way to
    tell from the result. Skips a whole redundant search too, not just
    fixing a risk. None (every OTHER caller: a typed query with no resolved
    listing yet) is unchanged -- falls through to find_listing exactly as
    before.

    Returns (units, error), same shape as reddit_opencli.collect_for_product
    and youtube_loader.collect_for_product. `error` is set only when the
    SEARCH or the review-page FETCH itself could not run (a dead browser
    session, a timeout) -- not when the query simply has no matching
    amazon.in listing, which is a normal empty result reported by the
    caller, not an error.
    """
    if asin:
        reviews_url = _reviews_url(asin)
    else:
        try:
            found = find_listing(query)
        except OpenCliError as e:
            return [], str(e)
        if found is None:
            return [], None
        _title, _asin, reviews_url = found

    try:
        page = _fetch_reviews_page(reviews_url)
    except OpenCliError as e:
        return [], str(e)
    if not page:
        return [], None

    units = []
    for review in _parse_reviews(page):
        unit = _to_opinion_unit(review, product_id, reviews_url)
        if unit is not None:
            units.append(unit)
    return units, None


# ----------------------------------------------------------------- product specs
#
# A SEPARATE page from reviews -- Amazon.in's spec table ("Product
# information") lives only on the listing page itself (/dp/<asin>), never
# on /product-reviews/<asin>. Added 2026-09-14 so the dashboard's Details
# tab can show real specs instead of leaving a category the review
# evidence never mentions (battery mAh, connectivity, ...) with nothing --
# see src.api.services._product_specs for the fallback this feeds.

def _product_url(asin: str) -> str:
    return f"https://www.amazon.in/dp/{asin}"


# The table renders as repeating (label paragraph, value paragraph) pairs,
# with a "[GroupName](javascript:void(0))" marker paragraph introducing each
# sub-group (Item details, Style, Controls, Audio, Connectivity, Design,
# Measurements, Battery, ...) -- confirmed live 2026-09-14 against a real
# listing (boAt Airdopes 141, B0F8BVSK21).
_SPEC_START_RE = re.compile(r"^#\s*Product information\s*$", re.MULTILINE)
_SPEC_GROUP_RE = re.compile(r"^\[([^\]]{1,40})\]\(javascript:void")
_MD_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
# How far past "# Product information" to scan for pairs -- a character
# CAP, not the primary stop condition, because a REAL heading ("### Feedback")
# sits IN BETWEEN the two disconnected regions the spec table actually
# renders in on this exact page (a "report a lower price" form and a Rufus
# AI widget interleave with it, a DOM-layout artefact of Amazon's
# two-column page, not a bug in this extraction) -- stopping at the FIRST
# heading would silently drop Audio/Connectivity/Design/Measurements/
# Battery. _SPEC_STOP_HEADINGS below is the real stop condition: headings
# confirmed live to appear only AFTER every spec group, never between two
# of them. This window is only the backstop for a listing where none of
# those headings show up at all.
_SPEC_WINDOW_CHARS = 10000
_SPEC_STOP_HEADINGS = re.compile(
    r"^#{1,6}\s*(what is in the box\??|product videos|compare with similar "
    r"items|frequently bought together|customer questions|customer reviews|"
    r"important information|warranty (&|and) support)\s*$",
    re.MULTILINE | re.IGNORECASE,
)
_SPEC_MAX_ITEMS = 60
_SPEC_EXCLUDE_LABELS = frozenset({"asin"})
# Paragraphs from the "report a lower price" form that sits between the two
# spec regions -- rejected as label candidates so the pairing walk isn't
# thrown off by them (see _SPEC_STOP_HEADINGS above for why the walk must
# pass through this form rather than stopping before it).
_SPEC_LABEL_JUNK = (
    "asterisk", "required", "sign in", "provide feedback", "lower price",
    "price incl", "price availability", "shipping cost", "date of the price",
    "store name", "town/city", "state:", "url \\*", "website (online)",
    "store (offline)",
)

_ABOUT_START_RE = re.compile(r"^##\s*About this item\s*$", re.MULTILINE)
_HEADING_RE = re.compile(r"^#{1,6}\s")
_BULLET_RE = re.compile(r"^-\s+(.*)$")
_ABOUT_MAX = 6


def _clean_spec_value(raw: str) -> str:
    text = _MD_LINK_RE.sub(r"\1", raw)
    return " ".join(text.split())


def _looks_like_spec_label(para: str) -> bool:
    if not para or len(para) > 60:
        return False
    if para.startswith("#") or para.startswith("["):
        return False
    if "javascript:void" in para:
        return False
    if not any(c.isalnum() for c in para):
        # Punctuation-only paragraphs ("* * *", a bare "/" from a date-of-
        # purchase form field) are never a real spec label.
        return False
    low = para.lower()
    return not any(j in low for j in _SPEC_LABEL_JUNK)


def _parse_product_specs(text: str) -> list[dict]:
    """[{"name": group, "items": [{"label", "value"}, ...]}, ...], in the
    order groups first appeared. Empty list when the page has no
    recognisable "Product information" table at all (a listing type this
    parser has not been verified against) -- the caller treats that as
    `available: False`, never as zero real groups."""
    m = _SPEC_START_RE.search(text)
    if not m:
        return []
    window = text[m.end():m.end() + _SPEC_WINDOW_CHARS]
    stop = _SPEC_STOP_HEADINGS.search(window)
    if stop:
        window = window[:stop.start()]
    paras = [p.strip() for p in re.split(r"\n{2,}", window) if p.strip()]

    groups: dict[str, list[dict]] = {}
    order: list[str] = []
    current = "General"
    n_items = 0
    i = 0
    while i < len(paras) and n_items < _SPEC_MAX_ITEMS:
        para = paras[i]
        gm = _SPEC_GROUP_RE.match(para)
        if gm:
            current = gm.group(1).strip()
            i += 1
            continue
        if not _looks_like_spec_label(para):
            i += 1
            continue
        if i + 1 >= len(paras):
            break
        value_para = paras[i + 1]
        if (not value_para or _SPEC_GROUP_RE.match(value_para)
                or "javascript:void" in value_para):
            # No real value follows -- an orphan label (or two labels in a
            # row), not a pair. Advance one paragraph only, so value_para is
            # reconsidered as the next potential label/group marker rather
            # than silently consumed as this one's value.
            i += 1
            continue
        if para.lower() not in _SPEC_EXCLUDE_LABELS:
            value = _clean_spec_value(value_para)
            if value:
                groups.setdefault(current, [])
                if current not in order:
                    order.append(current)
                groups[current].append({"label": para, "value": value})
                n_items += 1
        i += 2

    return [{"name": name, "items": groups[name]} for name in order if groups[name]]


def _parse_about_bullets(text: str) -> list[str]:
    """Up to _ABOUT_MAX bullet points from Amazon's own "About this item"
    list -- short, reviewer-independent highlights, useful even when the
    full spec table below doesn't parse for this listing type."""
    m = _ABOUT_START_RE.search(text)
    if not m:
        return []
    window = text[m.end():m.end() + 3000]
    end = _HEADING_RE.search(window[1:])
    if end:
        window = window[:end.start() + 1]
    bullets = []
    for line in window.splitlines():
        bm = _BULLET_RE.match(line.strip())
        if bm:
            bullets.append(_clean_spec_value(bm.group(1)))
    return bullets[:_ABOUT_MAX]


# The listing's own photo gallery, read in the page with `browser eval` (the
# Markdown `extract` gives no reliable image order -- see link_preview.py's
# docstring for the same finding on the landing image). Amazon's image
# block script carries every gallery photo as
# 'colorImages': { 'initial': [{hiRes, large, ...}, ...] }; the #altImages
# thumbnail strip is the fallback, skipping its video tiles.
_GALLERY_JS = (
    "(() => {"
    "const out = [];"
    "const add = (u) => { if (u && /\\/images\\/I\\//.test(u) && !out.includes(u)) out.push(u); };"
    "for (const s of document.querySelectorAll('script')) {"
    "const t = s.textContent || '';"
    "if (!t.includes('colorImages')) continue;"
    "const m = t.match(/'colorImages'\\s*:\\s*\\{\\s*'initial'\\s*:\\s*(\\[[\\s\\S]*?\\])\\s*\\}/);"
    "if (!m) continue;"
    "try { for (const im of JSON.parse(m[1])) add(im.hiRes || im.large); } catch (e) {}"
    "}"
    "if (!out.length) document.querySelectorAll('#altImages li.imageThumbnail img').forEach(i => add(i.src));"
    "const li = document.querySelector('#landingImage');"
    "if (!out.length && li) add(li.getAttribute('data-old-hires') || li.src);"
    "return { images: out };"
    "})()"
)

MAX_GALLERY_IMAGES = 10
GALLERY_IMAGE_SIZE = 800  # px, longest side -- Amazon's CDN resizes on the URL
_AMAZON_IMG_RE = re.compile(r"^(https://[^/]*media-amazon\.com/images/I/[^./]+)(?:\.[^/]*?)?\.(jpg|jpeg|png|webp)$", re.I)


def gallery_image_url(url: str, size: int = GALLERY_IMAGE_SIZE) -> Optional[str]:
    """One Amazon CDN photo at `size`px: the size/crop modifiers between the
    image id and the extension (._AC_US40_, ._SX679_, ...) are replaced by
    ._SL<size>_. Anything that isn't an Amazon product photo is dropped."""
    m = _AMAZON_IMG_RE.match((url or "").strip())
    if not m:
        return None
    return f"{m.group(1)}._SL{size}_.{m.group(2).lower()}"


def parse_gallery(result: dict) -> list[str]:
    out: list[str] = []
    for u in (result or {}).get("images") or []:
        u = gallery_image_url(u) if isinstance(u, str) else None
        if u and u not in out:
            out.append(u)
    return out[:MAX_GALLERY_IMAGES]


@one_browser_job(busy_error=OpenCliError)
def _fetch_listing_page(url: str) -> tuple[str, list[str]]:
    """The listing's Markdown and its photo gallery, from ONE open of the
    page -- same open/extract/close contract as _fetch_reviews_page, with a
    gallery eval before the close. A failed eval only loses the photos."""
    if _UNSAFE_URL_CHARS.search(url):
        raise OpenCliError(
            f"refusing to pass a URL containing a shell metacharacter to "
            f"opencli (see _UNSAFE_URL_CHARS): {url!r}"
        )
    try:
        _browser_cmd("open", url)
        data = _browser_cmd("extract", "--chunk-size", "60000")
        try:
            images = parse_gallery(_browser_cmd("eval", _GALLERY_JS))
        except OpenCliError:
            images = []
        return data.get("content", "") or "", images
    finally:
        try:
            _browser_cmd("close")
        except OpenCliError:
            pass


def fetch_product_details(asin: str) -> dict:
    """
    Live spec sheet for one ASIN's Amazon.in listing page.

    Reuses `_fetch_reviews_page`'s open/extract/close mechanism (it only
    ever cared about the URL it was given, never specifically about
    reviews) against /dp/<asin> instead of /product-reviews/<asin> -- the
    spec table lives only on the listing page itself.

    Also returns `images`, the listing's photo gallery (added 2026-09-24 for
    the product page's gallery), read on the same page visit -- present
    even when the spec table isn't, since a listing with no table still has
    photos.

    Never raises: {"available": False, "reason": ...} on any OpenCLI
    failure or on a page with no parseable spec table, matching every
    other external-call contract in this project (see product_specs.py,
    llm_summary.py).
    """
    url = _product_url(asin)
    base = {"asin": asin, "source_url": url, "groups": [], "about": [], "images": []}
    try:
        text, images = _fetch_listing_page(url)
    except OpenCliError as e:
        return {**base, "available": False, "reason": str(e)}
    base["images"] = images
    if not text:
        return {**base, "available": False, "reason": "Empty page."}
    groups = _parse_product_specs(text)
    about = _parse_about_bullets(text)
    if not groups and not about:
        return {**base, "available": False, "reason": "No parseable spec table on this listing."}
    return {**base, "available": True, "reason": None, "groups": groups, "about": about}


# --------------------------------------------------------------------- progress / provenance

def load_progress() -> set[str]:
    if not PROGRESS.exists():
        return set()
    try:
        return set(json.loads(PROGRESS.read_text(encoding="utf-8")).get("attempted", []))
    except (json.JSONDecodeError, AttributeError):
        return set()


def save_progress(attempted: set[str]) -> None:
    PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    PROGRESS.write_text(json.dumps({"attempted": sorted(attempted)}, indent=0),
                         encoding="utf-8")


def write_provenance() -> None:
    PROVENANCE.parent.mkdir(parents=True, exist_ok=True)
    PROVENANCE.write_text(
        "# Provenance -- Amazon.in OpenCLI live corpus\n\n"
        "Method: **browser-session scraper** (OpenCLI, github.com/jackwener/opencli),\n"
        "`web read` for search + a session-based `browser open`/`extract` for review\n"
        "pages (no dedicated amazon.in adapter exists -- OpenCLI's `amazon` adapter is\n"
        "hardcoded to amazon.com), driven through the project owner's own logged-in\n"
        "Chrome session, live during a pipeline run rather than as a batch sweep.\n\n"
        "This is NOT collected through any Amazon-sanctioned program. Amazon's\n"
        "Conditions of Use prohibit automated data collection without written\n"
        "permission; this corpus is a documented departure from that, same\n"
        "category and mechanism as amazon_opencli.py, flipkart_opencli.py and\n"
        "reddit_opencli.py's corpora. Report it as browser-session-scraped\n"
        "wherever it appears.\n\n"
        "## Known limitations\n\n"
        "- **Day resolution only.** Amazon's review page gives a date, never a\n"
        "  clock time -- every unit's timestamp is that day at 00:00 UTC.\n"
        "- **Author is a display name, not a stable id.** Hashed the same way\n"
        "  every other source's author identity is.\n"
        "- **`helpful_vote` is not parsed by this adapter** and is left unset.\n"
        "- **Only the first page of reviews (up to REVIEW_LIMIT, typically ~10)**,\n"
        "  not the full review history -- one `extract` call, no \"Show N more\n"
        "  reviews\" pagination followed.\n"
        "- **Relevance gate is loose** (trigram/token overlap against the typed\n"
        "  query, not a hand-tuned keyword/exclude list) -- an arbitrary query\n"
        "  has no such list to validate against, unlike amazon_opencli.py's\n"
        "  fixed phone catalogue.\n",
        encoding="utf-8",
    )


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        description="Look up one product on live amazon.in via OpenCLI "
                     "browser-session scraping and print what was found. "
                     "See module docstring for the ToS departure this "
                     "records.")
    ap.add_argument("query", help='e.g. "boat rockerz 255 pro"')
    args = ap.parse_args(argv)

    # Review text is arbitrary Unicode -- Hindi, Tamil, emoji, all seen live
    # -- and Windows' default console codepage cannot encode most of it. See
    # youtube_loader._console_safe's own docstring: a bare print() crashed a
    # 50-product run on the first non-cp1252 character. Reused rather than
    # duplicated -- this codebase already shares underscore-named collect/
    # helpers across modules (e.g. reddit_opencli.py imports
    # reddit_loader._hash_author, _dedup_key the same way).
    from src.collect.youtube_loader import _console_safe

    write_provenance()
    units, error = collect_for_query("CLI-CHECK", args.query)
    if error is not None:
        print(_console_safe(f"search failed: {error}"))
        return 1
    if not units:
        print("no listing found, or the listing had no parseable reviews")
        return 0
    print(f"{len(units)} review unit(s):\n")
    for u in units[:5]:
        print(_console_safe(f"  [{u.rating}] {u.text[:100]!r}  ({u.timestamp.date()})"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
