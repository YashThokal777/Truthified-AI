"""
Generic product-link preview -- given ANY url, return a best-effort
{title, image_url} so a human can confirm "is this the product?" before a
live assessment starts (FR: query-resolution confirmation).

WHY OPENCLI, NOT A PLAIN HTTP REQUEST
    Amazon.in is the platform this confirmation step MUST work reliably on
    (it's the app's own primary live source), and it actively blocks plain,
    unauthenticated HTTP requests -- confirmed live 2026-08-31: a bare GET
    with a real browser User-Agent to a real amazon.in product page came
    back HTTP 503, and a retry from the same host got the TLS connection
    reset outright, while the identical request to google.com succeeded
    (HTTP 200). This is the exact same class of blocking
    amazon_in_opencli.py's whole module exists to route around for review
    collection. Rather than a two-path "try plain HTTP, fall back to a
    browser" design -- fragile, and doubles the failure surface -- this
    module uses ONE mechanism for every url: the same session-based
    OpenCLI browser bridge already proven to work on this exact platform
    in this exact project.

WHY `browser eval`, NOT MARKDOWN EXTRACTION
    The first version of this module used `browser extract` (Markdown
    conversion) and guessed the title from the first heading and the image
    from the first `![]()`. Both guesses failed live, on the same real
    Amazon.in product page, in two different ways:
      - The first extracted image was Amazon's own nav-bar sprite icon
        (m.media-amazon.com/images/G/.../nav-sprite-...), not the product
        photo -- `extract`'s <body>-scoped Markdown includes header/nav
        chrome before the product image lower on the page.
      - The first "heading" Markdown found was a single stray "[" -- some
        UI element (a disclosure arrow, a breadcrumb separator) that
        opencli's readability-style extraction mis-detects as a heading.
        Even after filtering obviously-junk candidates, the next heading
        it found was a real, well-formed one that STILL wasn't the
        product's own title ("Add to your order", an upsell widget) --
        Markdown heading order does not reliably track visual/semantic
        importance, so no amount of better filtering on TOP of markdown
        guessing fixes this class of failure.
    `browser eval` runs real JavaScript in the live page and reads the
    same signals a link-preview/unfurling tool would: the `og:title` /
    `og:image` meta tags standard sites publish specifically so external
    tools can show an accurate preview, with Amazon's actual DOM
    (`#landingImage`, confirmed live to hold the true product photo) as a
    fallback for pages that don't populate `og:image`. Confirmed live: this
    returns the exact real title ("boAt Rockerz 255 Pro+ (Navy Blue)") and
    a genuine product photo, not a guess, on the same page that broke both
    ways above.

WHAT "ANY LINK FROM ANYWHERE" ACTUALLY MEANS HERE
    `og:title`/`og:image` are a near-universal standard for anything meant
    to be shared or linked to -- most e-commerce and product pages publish
    them for exactly this purpose, regardless of platform. `document.title`
    and a generic `<img>` fallback catch pages that don't. Quality still
    varies with how well a given site populates these; that is an
    accepted, disclosed limitation -- a page with neither tag and no
    landing image degrades to a best-effort title with `image_url: None`,
    never a crash and never a fabricated value. `fetch_preview` never
    raises: every failure mode (opencli missing, extension not connected,
    timeout, unparseable page) returns `available: False` with a usable
    title fallback, the same fail-soft contract every other live collector
    in this project follows.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess

from src.collect.bridge_lock import OPENCLI_WINDOW_ARGS
import time

from src.collect.bridge_lock import one_browser_job

REQUEST_SLEEP = 2.0        # seconds after every `open` (page load); real browser, real account
CLI_TIMEOUT = 90           # seconds per opencli subprocess call

# Fixed, dedicated session -- deliberately NOT amazon_in_opencli.py's own
# "truthified-amazon-in" session (or reddit_opencli.py's), even though a
# preview and a live assessment might both touch amazon.in: OpenCLI's
# Browser Bridge documents real races around concurrent session/tab-group
# creation (coalesced connects, serialized tab-group creation, a duplicate-
# tab-group fix, across several of its own changelog entries) when two
# independent operations converge on the SAME session name. A distinct name
# keeps this feature's tab group isolated from whatever a concurrent
# assessment's own collectors are doing.
_SESSION = "truthified-link-preview"

_OPENCLI = shutil.which("opencli")

# Same Windows cmd.exe `&`-splitting hazard amazon_in_opencli.py,
# amazon_opencli.py and flipkart_opencli.py each document and guard
# independently -- opencli's npm .cmd shim runs via cmd.exe even with
# shell=False, so an unescaped `&` in a URL argument splits the command
# line in two. Those modules control the shape of the URLs they build
# (single query param, so `&` never appears); a pasted product link is raw
# USER input with no such guarantee, so this is a hard refusal, not a
# best-effort filter.
_UNSAFE_URL_CHARS = re.compile(r"[&|<>^\"'\r\n\t\x00]")

# Links copied from ads, search results and shares carry tracking parameters
# (utm_*, gclid, gad_*, ...) joined by `&` -- which the hard refusal above
# rejects, so a perfectly good Croma/Amazon product link failed outright
# (2026-10-16). They never identify the product, so they are dropped first.
_TRACKING_PARAM = re.compile(
    r"^(utm_\w+|gclid|gbraid|wbraid|gad_\w+|fbclid|msclkid|igshid|ref|ref_|tag|"
    r"cmpid|cid|_ga|_gl|mc_\w+|spm|pf_rd_\w+|pd_rd_\w+|dib|dib_tag|crid|sprefix|qid|sr|th|psc)$", re.I)


_TITLE_NOISE_PREFIX = re.compile(r"^\s*buy\s+", re.I)
_TITLE_NOISE_SUFFIX = re.compile(
    r"\s*(?:online)?\s*(?:at (?:best )?price[^|\-:]*)?\s*[-|:]\s*"
    r"(?:croma|flipkart|amazon\.in|reliance digital|vijay sales|tata cliq)[^|]*$", re.I)


def clean_title(title: str) -> str:
    """'Buy Apple iPhone 17 (256GB, Black) Online - Croma' -> 'Apple iPhone 17
    (256GB, Black)': shop boilerplate is not part of the product's name and
    would otherwise be searched for verbatim."""
    t = _TITLE_NOISE_PREFIX.sub("", title)
    return _TITLE_NOISE_SUFFIX.sub("", t).strip() or title


def clean_url(url: str) -> str:
    """Drop tracking parameters and the fragment from a pasted product link.
    If more than one parameter is still left (a real multi-parameter query),
    drop the whole query string: product pages are identified by their path."""
    from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
    try:
        u = urlsplit(url.strip())
    except ValueError:
        return url
    keep = [(k, v) for k, v in parse_qsl(u.query, keep_blank_values=True)
            if not _TRACKING_PARAM.match(k)]
    if len(keep) > 1:
        keep = []
    return urlunsplit((u.scheme, u.netloc, u.path, urlencode(keep), ""))

# Run once in the live page (see module docstring for why eval, not
# Markdown extraction). Standard meta tags first (works on any site that
# publishes them), then Amazon's own real product-image element (confirmed
# live to hold the true photo, not a sprite), then a generic <img> as a
# last resort -- always something over nothing, never a fabricated value.
#
# PRICE added 2026-09-23, same call -- this eval already loads the page for
# the image, so reading price here costs nothing extra (no second opencli
# round trip). Returned as the RAW DISPLAY TEXT ('.a-offscreen' already
# renders as "₹4,499.00" on amazon.in), not parsed into a number: this
# project passes scraped strings through rather than reimplementing
# currency/locale parsing, and a raw string can never be silently wrong
# about what currency it's in. Amazon does not reliably publish a price
# `og:` meta tag (confirmed live: absent on multiple real amazon.in product
# pages), so the DOM selectors are the primary path there --
# '#corePrice_feature_div .a-price .a-offscreen' is the current buy-box
# price; the bare '.a-price .a-offscreen' and the older '#priceblock_*' ids
# are fallbacks for layout variants. `product:price:amount` (+ currency)
# covers non-Amazon sites that DO publish it. null, never a guess, if none
# of these are present.
_PREVIEW_JS = (
    "(() => {"
    "const meta = (sel) => { const el = document.querySelector(sel); return el ? el.content : null; };"
    "const img = (sel) => { const el = document.querySelector(sel); return el ? el.src : null; };"
    "const text = (sel) => { const el = document.querySelector(sel); "
    "const t = el ? el.textContent : null; return t ? t.trim() : null; };"
    "const title = meta('meta[property=\"og:title\"]') || meta('meta[name=\"twitter:title\"]')"
    " || document.title || null;"
    "const image = meta('meta[property=\"og:image\"]') || meta('meta[name=\"twitter:image\"]')"
    " || img('#landingImage') || img('#imgTagWrapperId img') || img('img') || null;"
    "const amount = meta('meta[property=\"product:price:amount\"]');"
    "const currency = meta('meta[property=\"product:price:currency\"]');"
    "const price = (amount ? (currency ? currency + ' ' + amount : amount) : null)"
    " || text('#corePrice_feature_div .a-price .a-offscreen')"
    " || text('.a-price .a-offscreen')"
    " || text('#priceblock_ourprice') || text('#priceblock_dealprice') || null;"
    "return { title, image, price };"
    "})()"
)

# Belt-and-suspenders on top of eval's own real-DOM preference order: if
# every specific selector above still lands on the generic `img('img')`
# catch-all, this rejects an obvious nav/logo/icon asset rather than
# showing it as "the product". `/images/g/` on Amazon's own media CDN is
# generic UI/sprite assets; `/images/i/` (capital I) is the product-image
# path -- a real, documented distinction on Amazon's CDN, not a guess.
_JUNK_IMAGE_HINTS = ("sprite", "nav-", "/nav_", "icon", "logo", "pixel.",
                     "1x1.", "spacer.", "/g/01/", "/images/g/")


def _looks_like_a_product_image(url: str) -> bool:
    u = url.lower()
    if "media-amazon.com" in u:
        return "/images/i/" in u
    return not any(hint in u for hint in _JUNK_IMAGE_HINTS)


class LinkPreviewError(RuntimeError):
    """opencli failed, timed out, or returned something unparseable."""


def _require_opencli() -> None:
    if _OPENCLI is None:
        raise LinkPreviewError(
            "opencli not found on PATH. Install: "
            "agent-reach install --system --channels web\n"
            "Then connect the browser extension; verify with `opencli doctor`."
        )


def _browser_cmd(*args: str) -> dict:
    """Run `opencli browser <_SESSION> <args...>` and parse its JSON stdout
    -- confirmed live (amazon_in_opencli.py) that these subcommands print
    JSON by default, no `-f json` needed."""
    _require_opencli()
    cmd = [_OPENCLI, "browser", _SESSION, *args, *OPENCLI_WINDOW_ARGS]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, timeout=CLI_TIMEOUT, shell=False,
            encoding="utf-8", errors="replace",
        )
    except FileNotFoundError as e:
        raise LinkPreviewError(f"could not execute {_OPENCLI!r}: {e}")
    except subprocess.TimeoutExpired:
        raise LinkPreviewError(f"opencli timed out after {CLI_TIMEOUT}s: browser {' '.join(args)}")
    finally:
        # Pace only the command that makes the SITE load something. `open`
        # navigates; `extract`/`eval`/`close` work on the page already in
        # the tab, so waiting after them only slowed every fetch by ~4s
        # without making us any gentler on the site: consecutive
        # navigations are still at least REQUEST_SLEEP apart.
        if args and args[0] == "open":
            time.sleep(REQUEST_SLEEP)

    if proc.returncode != 0:
        raise LinkPreviewError(f"opencli failed (browser {' '.join(args)}): "
                                f"{proc.stderr.strip()[:400]}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise LinkPreviewError(f"could not parse opencli output as JSON: {e}")


def _busy_preview(url: str, *, title_fallback: str | None = None) -> dict:
    return {"available": False, "reason": "the browser is busy with another page -- try again",
            "title": title_fallback or url, "image_url": None, "price": None, "source_url": url}


@one_browser_job(on_busy=_busy_preview)
def fetch_preview(url: str, *, title_fallback: str | None = None) -> dict:
    """
    Best-effort preview for ANY url: {available, title, image_url, price,
    source_url}. `title_fallback` is used only when the page itself yields
    no usable title (or the fetch fails outright) -- pass the caller's own
    already-known title (e.g. an Amazon.in search result's title) when
    there is one, since that is always better than reading the page a
    second time.

    `price` is the raw on-page display text (e.g. "₹4,499.00") or None --
    never required for `available`, unlike the image: a real product page
    with a temporarily out-of-stock or hidden price is still the product
    the user asked to confirm.
    """
    url = clean_url(url)
    url = clean_url(url)
    if _UNSAFE_URL_CHARS.search(url):
        return {"available": False, "reason": "unsupported characters in url",
                "title": title_fallback or url, "image_url": None, "price": None,
                "source_url": url}

    try:
        _browser_cmd("open", url)
        result = _browser_cmd("eval", _PREVIEW_JS)
        title = clean_title((result.get("title") or "").strip())
        image = result.get("image") or None
        if image and not _looks_like_a_product_image(image):
            image = None
        price = (result.get("price") or "").strip() or None

        # CONFIRMED LIVE 2026-08-31: a search-results/category page (not a
        # specific product page) still has a real <title> -- "Amazon.in :
        # wireless headphones" -- so `title` alone is not proof this is a
        # single product. It has no product image, though, because there
        # is no one product to have one. Requiring an image before calling
        # this "available" is a deliberate, disclosed limitation (a genuine
        # product page with truly no image would also be rejected), not a
        # missed case: this feature's whole point is showing the image to
        # confirm identity, and a confirmation with no image to confirm
        # against is exactly what led a user straight into a doomed
        # assessment of "wireless headphones" as if it were a product name.
        if not image:
            return {"available": False,
                    "reason": "no product image found -- this looks like a "
                              "search or category page, not a specific product",
                    "title": title_fallback or url, "image_url": None, "price": None,
                    "source_url": url}

        return {
            "available": True,
            "title": title or title_fallback or url,
            "image_url": image,
            "price": price,
            "source_url": url,
        }
    except LinkPreviewError as e:
        return {"available": False, "reason": str(e),
                "title": title_fallback or url, "image_url": None, "price": None,
                "source_url": url}
    finally:
        try:
            _browser_cmd("close")
        except LinkPreviewError:
            pass
