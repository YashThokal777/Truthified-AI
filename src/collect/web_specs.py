"""
Spec sheets for products the matched Amazon.in listing doesn't cover -- the
fallback chain behind the Specs tab and the chatbot's [S#] material.

ADDED 2026-09-15, requested directly: "if specs are not available on
amazon.in, use GSMArena for any phone, and for any other product just web
search". EXTENDED 2026-09-16, requested directly again after a phone still
came back from the Amazon.in listing instead: "take from gsm arena for all
the mobile phones, use this only" -- for a phone, GSMArena now runs BEFORE
the caller's own Amazon.in listing check (see services._product_specs'
`is_phone` ordering) and, on its own, without also querying the web-search
path. Order, all live through the same OpenCLI browser bridge the rest of
this project collects with:

  1. Phones: the full spec sheet from a REAL, live-fetched GSMArena page
     (gsmarena_full_specs / parse_gsmarena_page) -- not just the thin
     summary Google's search snippet carries. A GSMArena page fetched via
     `opencli web read` hits a Cloudflare Turnstile challenge (confirmed
     live 2026-09-15), but the session-based open/extract/close `_fetch_page`
     already used for every other site does NOT (confirmed live 2026-09-16
     against a real page) -- so gsmarena.com is reachable after all, just
     not through that one fetch path. Falls back to the search-snippet
     summary (gsmarena_key_specs) only if the full page can't be fetched or
     parses to too little; the generic web search below only runs if
     GSMArena gave NOTHING at all -- "use this only" means it is not merely
     tried first, it pre-empts Amazon.in and the web search both when it
     succeeds.
  2. (caller) the matched Amazon.in listing's own spec table -- for a
     phone, only reached if GSMArena came back with nothing; for anything
     else, still the first thing tried, unchanged from before.
  3. Any product: a Google search for "<product> specifications", then the
     first result that isn't a marketplace, a video/social site or a known
     bot-walled site, opened in a real browser tab and parsed for spec rows
     (parse_spec_page) -- in practice usually the manufacturer's own page
     (oneplus.in and boat-lifestyle.com, confirmed live).
  4. (caller) a labelled AI general-knowledge sheet, if all of the above
     came back empty.

A page is only accepted if it actually names the product near the top, and
a GSMArena result only if matcher.similarity says it is the same phone --
the tier veto keeps "Galaxy S24" from being given "Galaxy S24 Ultra" specs.

CACHED in data/web_specs_cache.jsonl: 7 days for a found sheet (specs don't
change) and 1 day for a miss, so a product with nothing findable doesn't
cost a minute of live searching on every view. NEVER RAISES: every failure
degrades to {"available": False, ...}.
"""

from __future__ import annotations

import html
import json
import re
import subprocess

from src.collect.bridge_lock import OPENCLI_WINDOW_ARGS
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from src.collect.bridge_lock import one_browser_job

CACHE_PATH = Path(__file__).resolve().parents[2] / "data" / "web_specs_cache.jsonl"
FOUND_TTL_S = 7 * 24 * 3600
MISS_TTL_S = 24 * 3600

# Its own browser session, so a spec lookup never shares a tab with a review
# collection (amazon_in_opencli's "truthified-amazon-in") running meanwhile.
SESSION = "truthified-web-specs"
MAX_PAGE_CANDIDATES = 3
MIN_PAGE_ITEMS = 4
MAX_ITEMS = 80
MAX_VALUE_CHARS = 200
# Longer lines are prose or legal boilerplate ("Marketed By <full address>"),
# never a spec row.
MAX_LINE_CHARS = 140
GSMA_MIN_SIMILARITY = 0.7

# Never opened as a spec page: marketplaces (Amazon is step 1 already;
# Flipkart rejects OpenCLI navigation outright, confirmed live), video and
# social sites (opinions, not spec tables), and GSMArena (Turnstile -- it is
# used through search results only, see module docstring).
_SKIP_DOMAINS = ("amazon.", "flipkart.", "gsmarena.", "youtube.", "youtu.be",
                 "reddit.", "facebook.", "instagram.", "twitter.", "x.com",
                 "quora.", "pinterest.", "meesho.", "myntra.", "snapdeal.", "jiomart.")

# cmd.exe metacharacters -- opencli's npm shim runs through cmd.exe even with
# shell=False (see amazon_in_opencli._UNSAFE_URL_CHARS), so a search query
# never carries them.
_UNSAFE_QUERY = re.compile(r"[&|<>^\"'%\r\n\t\x00]")


# ------------------------------------------------------------------ names

def short_title(title: str) -> str:
    """'OnePlus 13s (Black Velvet, 12GB RAM, 256GB Storage) | Snapdragon ...'
    -> 'OnePlus 13s'. A parenthetical holding a comma or a GB figure is a
    variant description and goes; one that is part of the name ('Nothing
    Phone (2)') stays."""
    s = re.sub(r"\([^)]*(?:,|\bGB\b)[^)]*\)", " ", title or "", flags=re.I)
    s = " ".join(s.split())
    cut = re.split(r"\s*[,|]\s*|\s+[-–—]\s+", s)[0].strip()
    return cut if 6 <= len(cut) < len(s) else s


# Model numbers run on past their first digit ("OnePlus 13s", "Galaxy S24",
# "Moto G84", "Z Fold5") -- hence \d+\w* rather than \d before the closing
# \b, which caught only the rare single-digit model (found by the test suite).
_PHONE_LINES = re.compile(
    r"\b(iphone|galaxy [asmzf]\d+\w*|galaxy z (?:fold|flip)\w*|galaxy note|pixel \d+\w*|"
    r"oneplus \d+\w*|oneplus nord(?! buds)|redmi|poco|realme|narzo|vivo|iqoo|"
    r"oppo (?:reno|find|[afk]\d+\w*)|moto (?:g|e|edge)\w*|motorola|nothing phone|cmf phone|"
    r"nokia|infinix|tecno|honor \d+\w*|lava|zenfone|rog phone|xperia|smartphone|"
    r"mobile phone)\b", re.I)
_NOT_PHONE = re.compile(
    r"\b(buds?|earbuds?|earphones?|headphones?|headset|neckband|watch|band|tab|pad|tablet|"
    r"laptop|book|speaker|tv|monitor|router|trimmer|charger|power ?bank|case|cover|"
    r"screen protector|screen guard|tempered glass|stand|holder|mount|cable|skin)\b", re.I)


def is_phone_title(title: str) -> bool:
    """A phone (the kind of product GSMArena covers), not a phone-brand
    accessory, wearable, tablet or audio product."""
    t = title or ""
    return bool(_PHONE_LINES.search(t)) and not _NOT_PHONE.search(t)


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (name or "").lower())


def _domain(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


# ---------------------------------------------------------------- network

@one_browser_job(on_busy=lambda *a, **k: [])
def google_search(query: str, limit: int = 8) -> list[dict]:
    """`opencli google search <query> -f json` -> [{title, url, snippet}].
    [] on any failure (no opencli, timeout, a consent/captcha page instead of
    results) -- a failed search is a miss, never an error."""
    from src.collect.amazon_in_opencli import CLI_TIMEOUT, _OPENCLI

    if _OPENCLI is None:
        return []
    q = " ".join(_UNSAFE_QUERY.sub(" ", query or "").split())
    if not q:
        return []
    try:
        proc = subprocess.run([_OPENCLI, "google", "search", q, "-f", "json", *OPENCLI_WINDOW_ARGS],
                              capture_output=True, timeout=CLI_TIMEOUT, shell=False,
                              encoding="utf-8", errors="replace")
        data = json.loads(proc.stdout)
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError, TypeError):
        return []
    if not isinstance(data, list):
        return []
    return [r for r in data if isinstance(r, dict) and r.get("url")][:limit]


def _browser(*args: str) -> dict:
    from src.collect.amazon_in_opencli import CLI_TIMEOUT, OpenCliError, _OPENCLI

    if _OPENCLI is None:
        raise OpenCliError("opencli not found on PATH")
    try:
        proc = subprocess.run([_OPENCLI, "browser", SESSION, *args, *OPENCLI_WINDOW_ARGS], capture_output=True,
                              timeout=CLI_TIMEOUT, shell=False, encoding="utf-8",
                              errors="replace")
    except (OSError, subprocess.TimeoutExpired) as e:
        raise OpenCliError(f"opencli browser {args[0]}: {e}")
    if proc.returncode != 0:
        raise OpenCliError(f"opencli browser {args[0]} failed: {proc.stderr.strip()[:300]}")
    try:
        return json.loads(proc.stdout) if proc.stdout.strip() else {}
    except json.JSONDecodeError:
        return {}  # `close` prints plain text, not JSON (confirmed live)


@one_browser_job(on_busy=lambda *a, **k: "")
def _fetch_page(url: str) -> str:
    """One page's Markdown through a real browser tab (open / extract /
    close) -- the mechanism amazon_in_opencli._fetch_reviews_page uses,
    because `opencli web read` rejects navigation to most sites (confirmed
    live on oneplus.in and boat-lifestyle.com) while a session open does
    not. "" on any failure; the tab is always released."""
    from src.collect.amazon_in_opencli import OpenCliError, _UNSAFE_URL_CHARS

    if not url or _UNSAFE_URL_CHARS.search(url):
        return ""
    try:
        _browser("open", url)
        return _browser("extract", "--chunk-size", "60000").get("content", "") or ""
    except OpenCliError:
        return ""
    finally:
        try:
            _browser("close")
        except OpenCliError:
            pass


# --------------------------------------------------------------- GSMArena

_GSMA_PAGE_RE = re.compile(r"^https?://(?:www\.|m\.)?gsmarena\.com/[a-z0-9_]+-\d+\.php$", re.I)
_GSMA_FEATURE_LABEL = {"display": "Display", "chipset": "Chipset", "battery": "Battery",
                       "storage": "Storage", "ram": "RAM"}


def parse_gsmarena_snippet(snippet: str) -> list[dict]:
    """GSMArena's search-result summary -> [{label, value}]. Two shapes seen
    live: 'Announced Jun 2025. Features 6.32″ display, Snapdragon 8 Elite
    chipset, 5850 mAh battery, ...' and '6.32" 1216x2640 pixels · 50MP 2160p
    · 12GB RAM Snapdragon 8 Elite · 5850mAh 80W. Released 2025, June 12
    185g, 8.2mm thickness Android 15'."""
    s = html.unescape(snippet or "").replace("″", '"').replace("\xa0", " ")
    items: dict[str, str] = {}

    def put(label: str, value: str) -> None:
        value = " ".join(value.split()).strip(" .,;")
        if value and label not in items:
            items[label] = value

    m = re.search(r"\bAnnounced\s+([A-Z][a-z]{2,8}\.?\s+\d{4})", s)
    if m:
        put("Announced", m.group(1))
    m = re.search(r"\bReleased\s+(\d{4},\s*[A-Z][a-z]+\s+\d{1,2})", s)
    if m:
        put("Released", m.group(1))
    m = re.search(r"\bFeatures\s+(.+?)(?:\.\.\.|…|$)", s)
    if m:
        for part in m.group(1).split(","):
            pm = re.match(r"(.+?)\s+(display|chipset|battery|storage|RAM)\b", part.strip())
            if pm:
                put(_GSMA_FEATURE_LABEL[pm.group(2).lower()], pm.group(1))
    if "·" in s:
        for part in s.split("·")[1:]:
            part = re.split(r"\.\s", part)[0].strip()
            low = part.lower()
            if "pixels" in low:
                put("Display", part)
            elif re.search(r"\d+\s?mp\b", low):
                put("Camera", part)
            elif "ram" in low:
                put("Memory and chipset", part)
            elif "mah" in low:
                put("Battery", part)
    m = re.search(r"\b\d{2,3}(?:\.\d)?\s?g\b", s)
    if m:
        put("Weight", m.group(0))
    m = re.search(r"\b(\d+(?:\.\d+)?\s?mm)\s+thickness", s)
    if m:
        put("Thickness", m.group(1))
    m = re.search(r"\b((?:Android|iOS|HarmonyOS)\s\d+(?:\.\d+)?)", s)
    if m:
        put("OS", m.group(1))
    return [{"label": k, "value": v} for k, v in items.items()]


def gsmarena_key_specs(name: str) -> Optional[dict]:
    """A 'Key specs' group from GSMArena's search listing for this phone, or
    None. Only a GSMArena PHONE page (not reviews/news) whose name the
    matcher accepts as the same product is used."""
    from src.resolve.matcher import similarity

    for r in google_search(f"site:gsmarena.com {name}"):
        url = r.get("url") or ""
        if not _GSMA_PAGE_RE.match(url):
            continue
        page_name = re.split(r"\s+-\s+", r.get("title") or "")[0].strip()
        if not page_name or similarity(name, page_name) < GSMA_MIN_SIMILARITY:
            continue
        items = parse_gsmarena_snippet(r.get("snippet") or "")
        if len(items) >= 2:
            return {"name": "Key specs", "items": items,
                    "source": {"name": "GSMArena", "url": url}}
    return None


# ---------------------------------------------------- full GSMArena page
#
# ADDED 2026-09-16, requested directly ("take from gsm arena for all the
# mobile phones, use this only"): GSMArena's search-result SNIPPET
# (parse_gsmarena_snippet above) only ever yields ~6 fields. The real page
# has the whole spec sheet -- and turns out to be fetchable after all:
# `opencli web read` hits a Cloudflare Turnstile challenge on gsmarena.com
# (confirmed live, see this module's own top docstring), but the SAME
# session-based open/extract/close `_fetch_page` already uses for every
# other site (oneplus.in, boat-lifestyle.com, ...) does NOT -- confirmed
# live 2026-09-16 against a real page (Xiaomi Poco X5 Pro). Whatever the
# Turnstile is keying off (headless-navigation fingerprint, request
# pattern), the persistent browser session doesn't trip it. gsmarena.com
# stays out of _SKIP_DOMAINS' generic web-search path regardless -- this
# function fetches a SPECIFIC page it already found via the `site:` search
# below, not an arbitrary search result.
#
# GSMArena's markup has no colons and no per-row structure parse_spec_page
# can lean on ("Type" then, two lines later, its value, with a fixed,
# well-known vocabulary of section names and field labels standing in for
# punctuation) -- closer to a fixed schema than "any site", so it gets its
# own parser rather than stretching the generic one to fit a shape it
# wasn't designed for.
_GSMA_SECTION_NAMES = (
    "Network", "Launch", "Body", "Display", "Platform", "Memory",
    "Main Camera", "Selfie Camera", "Sound", "Comms", "Features", "Battery", "Misc",
)
_GSMA_SECTIONS = {s.lower(): s for s in _GSMA_SECTION_NAMES}
# The field labels GSMArena actually uses, lower-cased for matching, real-
# cased for display -- the standard vocabulary shared by (almost) every
# phone page on the site, not tuned to one model.
_GSMA_LABEL_NAMES = (
    "Technology", "2G bands", "3G bands", "4G bands", "5G bands", "Speed",
    "Announced", "Status",
    "Dimensions", "Weight", "Build", "SIM",
    "Type", "Size", "Resolution", "Protection",
    "OS", "Chipset", "CPU", "GPU",
    "Card slot", "Internal",
    "Single", "Dual", "Triple", "Quad", "Features", "Video",
    "Loudspeaker", "3.5mm jack",
    "WLAN", "Bluetooth", "Positioning", "NFC", "Infrared port", "Radio", "USB",
    "Sensors",
    "Charging",
    "Colors", "Models", "SAR", "Price",
)
_GSMA_LABELS = {s.lower(): s for s in _GSMA_LABEL_NAMES}
# Where the real spec sheet ends -- lab-test benchmark results, the
# affiliate price-comparison table, and the review/opinions feed below it
# are not specs and are never included.
_GSMA_STOP = re.compile(
    r"^(our tests|disclaimer\.|pricing|similarly priced|"
    r"user opinions|post your opinion|total user opinions)", re.I)
_GSMA_SEPARATOR = re.compile(r"^[*\s]+$")


def parse_gsmarena_page(text: str) -> list[dict]:
    """[{"name": section, "items": [{"label", "value"}]}] from a real
    GSMArena phone page's Markdown. A line exactly matching a known SECTION
    name starts a new group; one matching a known LABEL opens a pending
    field, filled by the next non-separator line. A value line with no
    label open (GSMArena's multi-lens camera listings give '108 MP, ...',
    '8 MP, ... (ultrawide)', '2 MP (macro)' as bare, unlabelled entries
    separated by '* * *' rules) is appended to the previous field in the
    same group, or added as its own label-less item when it's the first
    thing in a fresh group -- never dropped, never guessed at as a
    different label than GSMArena actually gave it.
    """
    lines = []
    for raw in (text or "").splitlines():
        s = raw.strip()
        if not s or s.startswith("!") or _GSMA_SEPARATOR.match(s):
            continue
        c = _MD_LINK.sub(r"\1", s)
        c = " ".join(c.split())
        if c:
            lines.append(c)

    groups: dict[str, list[dict]] = {}
    order: list[str] = []
    current_group: Optional[str] = None
    pending_label: Optional[str] = None
    last_item: Optional[dict] = None
    n_items = 0

    for c in lines:
        if _GSMA_STOP.match(c):
            break
        low = c.lower()
        # "Features" is GSMArena's own name for BOTH a top-level section
        # (under Comms, holding Sensors) AND a Main/Selfie Camera FIELD
        # ("LED flash, HDR, panorama") -- the one label/section name
        # collision in GSMArena's schema. Inside a camera group, the field
        # reading always wins; nothing else in either vocabulary collides.
        in_camera = current_group in ("Main Camera", "Selfie Camera")
        if low in _GSMA_SECTIONS and len(c) < 30 and not (in_camera and low in _GSMA_LABELS):
            current_group = _GSMA_SECTIONS[low]
            pending_label = None
            last_item = None
            continue
        if current_group is None:
            continue  # the top summary block, before the first real section
        if low in _GSMA_LABELS and len(c) < 30:
            pending_label = _GSMA_LABELS[low]
            continue
        if len(c) > MAX_LINE_CHARS * 2:
            continue  # a stray long line (review teaser, disclaimer prose)

        value = c if len(c) <= MAX_VALUE_CHARS else c[:MAX_VALUE_CHARS - 1].rstrip() + "…"
        if pending_label is not None:
            item = {"label": pending_label, "value": value}
            groups.setdefault(current_group, []).append(item)
            if current_group not in order:
                order.append(current_group)
            last_item, pending_label = item, None
            n_items += 1
        elif last_item is not None:
            last_item["value"] = f"{last_item['value']}; {value}"
        else:
            item = {"label": None, "value": value}
            groups.setdefault(current_group, []).append(item)
            if current_group not in order:
                order.append(current_group)
            last_item = item
            n_items += 1
        if n_items >= MAX_ITEMS:
            break

    return [{"name": g, "items": groups[g]} for g in order if groups[g]]


def gsmarena_full_specs(name: str) -> Optional[dict]:
    """The full spec sheet from a real, live-fetched GSMArena phone page --
    not just the search-snippet summary gsmarena_key_specs falls back to.
    None if no matching GSMArena page is found, the page can't be fetched
    (an occasional Turnstile challenge, a network error), or it parses to
    fewer than MIN_PAGE_ITEMS fields."""
    from src.resolve.matcher import similarity

    for r in google_search(f"site:gsmarena.com {name}"):
        url = r.get("url") or ""
        if not _GSMA_PAGE_RE.match(url):
            continue
        page_name = re.split(r"\s+-\s+", r.get("title") or "")[0].strip()
        if not page_name or similarity(name, page_name) < GSMA_MIN_SIMILARITY:
            continue
        text = _fetch_page(url)
        if not text:
            continue
        groups = parse_gsmarena_page(text)
        if sum(len(g["items"]) for g in groups) >= MIN_PAGE_ITEMS:
            src = {"name": "GSMArena", "url": url}
            return {"groups": [{**g, "source": src} for g in groups], "source": src}
    return None


# ------------------------------------------------------ generic spec pages

_MD_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")  # [^)]* spans newlines on purpose
_STOP_LINE = re.compile(
    r"^(verified reviews|customer reviews|ratings (?:and|&) reviews|reviews|faqs?\b|"
    r"frequently asked|related products|you may also like|similar products|"
    r"recently viewed|compare\b)", re.I)
_NAV_LINE = re.compile(r"^\d+\.\s")
# "9.The highest reported SAR value..." -- a page footnote (seen live on
# oneplus.in), not a spec row. A letter right after the dot keeps values
# like "2.5 Hrs" clear of it.
_FOOTNOTE = re.compile(r"^\d+\.[A-Za-z]")
_LABEL_VALUE = re.compile(r"^([^:]{1,40}):\s*(.+)$")
_GENERIC_SUBHEADS = frozenset({"parameters", "general", "details", "specifications",
                               "specs", "overview"})
_BAD_LABEL_START = frozenset({"up", "upto", "with", "and", "for", "the", "a", "an", "get",
                              "enjoy", "only", "over", "about", "just", "all", "our"})
# Labels a colon-less "Label Value" row (boAt's layout, confirmed live) is
# split on when its value doesn't start with a number.
_LABEL_VOCAB = frozenset("""
name|model|model name|model number|category|type|brand|colour|color|net content|
net quantity|product dimensions|dimensions|weight|country of origin|warranty|mrp|ipx|
water resistance|bluetooth|bluetooth version|connectivity|driver size|charging time|
playback|playtime|battery|battery life|battery capacity|noise cancellation|microphone|
mic|range|frequency response|impedance|sensitivity|charging port|display|resolution|
processor|chipset|ram|storage|os|operating system|camera|rear camera|front camera|
refresh rate|screen size|material|compatibility|in the box|box contents
""".replace("\n", "").split("|"))


def _clean(line: str) -> str:
    line = _MD_LINK.sub(r"\1", line)
    line = line.replace("**", "").replace("\\*", "*").replace("\\", "")
    line = re.sub(r"^#{1,6}\s*", "", line)
    return " ".join(line.split())


def _is_labelish(c: str) -> bool:
    return (c.startswith("|") or bool(_LABEL_VALUE.match(c))
            or (c.endswith(":") and len(c) <= 41))


def _is_heading_candidate(c: str) -> bool:
    return (2 <= len(c) <= 30 and len(c.split()) <= 4 and ":" not in c
            and not any(ch.isdigit() for ch in c) and c[0].isalpha() and c[0].isupper())


def _table_row(c: str):
    """(label, value) for a Markdown table row, True for a separator/unusable
    row (consumed, nothing added), None for a line that isn't a table row."""
    if not c.startswith("|"):
        return None
    cells = [x.strip() for x in c.strip("|").split("|")]
    if all(set(x) <= set("-: ") for x in cells):
        return True
    cells = [x for x in cells if x]
    if len(cells) >= 2 and len(cells[0]) <= 40:
        return cells[0], " / ".join(cells[1:])
    return True


def _split_label_value(c: str):
    toks = c.split()
    if not 2 <= len(toks) <= 20:
        return None
    low = [t.lower().strip("™®:;,") for t in toks]
    for n in (4, 3, 2, 1):
        if len(toks) > n and " ".join(low[:n]) in _LABEL_VOCAB:
            return " ".join(toks[:n]), " ".join(toks[n:])
    for k in range(1, min(len(toks), 5)):
        if any(ch.isdigit() for ch in toks[k]) or low[k] in ("yes", "no"):
            label = toks[:k]
            if any(ch.isdigit() for ch in " ".join(label)) or low[0] in _BAD_LABEL_START:
                return None
            return " ".join(label), " ".join(toks[k:])
    return None


def parse_spec_page(text: str, product_name: str = "") -> list[dict]:
    """[{"name": group, "items": [{"label", "value"}]}] from a spec page's
    Markdown. Handles the layouts seen live: 'Label: value' lines and
    'Label:' / value line pairs under short group headings (oneplus.in),
    colon-less 'Label Value' rows under a 'Product Specifications' heading
    (boat-lifestyle.com), and Markdown tables. Starts at the first heading
    that mentions specs (else the top), stops at the reviews/FAQ section."""
    lines: list[tuple[str, bool]] = []
    # Images are removed from the WHOLE text first: an image's URL can wrap
    # onto the next line (seen live on oneplus.in), leaving a ")![](/...jpg"
    # line that no per-line rule recognises as an image.
    for raw in _MD_IMAGE.sub(" ", text or "").splitlines():
        s = raw.strip()
        if not s:
            continue
        c = _clean(s)
        if c and any(ch.isalnum() for ch in c):
            lines.append((c, s.startswith("#")))

    start = next((i for i, (c, h) in enumerate(lines) if h and re.search(r"spec", c, re.I)), None)
    if start is None:
        start = next((i for i, (c, _) in enumerate(lines)
                      if len(c) <= 40 and re.search(r"spec", c, re.I)), -1)
    body = [c for c, _ in lines[start + 1:]]
    name_key = _key(product_name)

    groups: dict[str, list[dict]] = {}
    order: list[str] = []
    current = "Specifications"
    n_items = 0

    def add(label: Optional[str], value: str) -> None:
        nonlocal n_items
        value = value.strip()
        if len(value) > MAX_VALUE_CHARS:
            value = value[:MAX_VALUE_CHARS - 1].rstrip() + "…"
        if not value or n_items >= MAX_ITEMS or (label or "").lower() == "asin":
            return
        items = groups.setdefault(current, [])
        if any(it["label"] == label and it["value"] == value for it in items):
            return
        if current not in order:
            order.append(current)
        items.append({"label": label, "value": value})
        n_items += 1

    pending: Optional[str] = None
    i = 0
    while i < len(body):
        c = body[i]
        nxt = body[i + 1] if i + 1 < len(body) else ""
        if _STOP_LINE.match(c):
            break
        if len(c) > MAX_LINE_CHARS or _NAV_LINE.match(c) or _FOOTNOTE.match(c) or (
                name_key and len(c) <= 40 and _key(c) and _key(c) in name_key):
            pending = None
            i += 1
            continue
        if pending is not None:
            label, pending = pending, None
            if not _is_labelish(c) and not _is_heading_candidate(c):
                add(label, c)
                i += 1
                continue
        row = _table_row(c)
        if row is not None:
            if row is not True:
                add(*row)
            i += 1
            continue
        m = _LABEL_VALUE.match(c)
        if m:
            add(m.group(1).strip(), m.group(2))
            i += 1
            continue
        if c.endswith(":") and len(c) <= 41:
            pending = c[:-1].strip()
            i += 1
            continue
        if _is_heading_candidate(c):
            if _is_labelish(nxt):
                current = c
                i += 1
                continue
            after = body[i + 2] if i + 2 < len(body) else ""
            if nxt.lower() in _GENERIC_SUBHEADS and _is_labelish(after):
                current = c
                i += 2
                continue
        split = _split_label_value(c)
        if split:
            add(*split)
        elif any(ch.isdigit() for ch in c) and len(c.split()) <= 8:
            add(None, c)
        i += 1

    return [{"name": g, "items": groups[g]} for g in order if groups[g]]


def _page_candidates(results: list[dict]) -> list[str]:
    out: list[str] = []
    for r in results:
        url = (r.get("url") or "").split("#")[0].split("?")[0]
        d = _domain(url)
        if not d or any(s in d for s in _SKIP_DOMAINS) or url in out:
            continue
        out.append(url)
    return out[:MAX_PAGE_CANDIDATES]


def _names_product(text: str, name: str) -> bool:
    from src.resolve.matcher import tokens

    want = set(tokens(name))
    if not want:
        return False
    return len(want & set(tokens(text[:6000]))) / len(want) >= 0.6


def web_page_specs(name: str) -> Optional[dict]:
    """The first web-searched page that names this product and yields at
    least MIN_PAGE_ITEMS spec rows, as groups tagged with that page's site."""
    for url in _page_candidates(google_search(f"{name} specifications")):
        text = _fetch_page(url)
        if not text or not _names_product(text, name):
            continue
        groups = parse_spec_page(text, name)
        if sum(len(g["items"]) for g in groups) >= MIN_PAGE_ITEMS:
            src = {"name": _domain(url), "url": url}
            return {"groups": [{**g, "source": src} for g in groups], "source": src}
    return None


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
    sheet = row.get("sheet") or {}
    return sheet if age <= (FOUND_TTL_S if sheet.get("available") else MISS_TTL_S) else None


def _cache_put(key: str, sheet: dict) -> None:
    try:
        rows = _cache_load()
        rows[key] = {"key": key, "cached_at": datetime.now(timezone.utc).isoformat(),
                     "sheet": sheet}
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with CACHE_PATH.open("w", encoding="utf-8") as f:
            for row in rows.values():
                f.write(json.dumps(row) + "\n")
    except OSError:
        pass


# ----------------------------------------------------------------- public

def _miss(reason: str) -> dict:
    return {"available": False, "reason": reason, "source": None,
            "groups": [], "about": [], "sources": []}


def fetch_fallback_specs(title: str) -> dict:
    """
    {available, reason, source ('gsmarena' | 'web_search' | None), groups
    [{name, items, source: {name, url}}], about, sources [{name, url}]}.
    For a phone: the full GSMArena page, alone, if it has one -- the
    generic web search is not also run on top of it (see module docstring).
    Only falls through to the web search if GSMArena has nothing at all.
    For anything else: the best spec page a web search finds.
    """
    name = short_title(title)
    key = _key(name)
    if not key:
        return _miss("No product name to search for.")
    cached = _cache_get(key)
    if cached is not None:
        return cached

    groups: list[dict] = []
    sources: list[dict] = []
    try:
        if is_phone_title(title):
            full = gsmarena_full_specs(name)
            if full:
                groups.extend(full["groups"])
                sources.append(full["source"])
            else:
                key_specs = gsmarena_key_specs(name)
                if key_specs:
                    groups.append(key_specs)
                    sources.append(key_specs["source"])
            if not groups:
                page = web_page_specs(name)
                if page:
                    groups.extend(page["groups"])
                    sources.append(page["source"])
        else:
            page = web_page_specs(name)
            if page:
                groups.extend(page["groups"])
                sources.append(page["source"])
    except Exception as e:  # noqa: BLE001 -- never break the Specs tab or a chat reply
        return _miss(f"{type(e).__name__}: {e}")

    if groups:
        sheet = {"available": True, "reason": None,
                 "source": "gsmarena" if sources[0]["name"] == "GSMArena" else "web_search",
                 "groups": groups, "about": [], "sources": sources}
    else:
        sheet = _miss("No spec sheet found by web search.")
    _cache_put(key, sheet)
    return sheet
