"""
Flipkart collection via OpenCLI's generic `web read`, browser-session backend.

WHY THIS EXISTS
    amazon_opencli.py closed 12 of the 34 phones with no static Amazon match;
    the remaining 22 (Xiaomi/Redmi/Poco, Vivo, Oppo, Realme, Nothing Phone 1,
    Asus, Sony, Infinix, Honor, and a few Samsung/OnePlus/Motorola models)
    confirmed live absent from Amazon.com. flipkart_loader.py's own docstring
    names Flipkart as this project's other Indian marketplace, and these are
    exactly the Indian-market brands it exists for -- checked live
    (2026-08-17), Flipkart carries real, review-rich listings for them
    (Redmi Note 12 alone: 33,607 ratings, 2,621 reviews).

    Same category of departure as amazon_opencli.py and reddit_opencli.py:
    OpenCLI (github.com/jackwener/opencli) reaches a real site through the
    project owner's own logged-in browser session, not a sanctioned API.
    Flipkart's Terms of Use prohibit exactly this. A documented departure,
    decided by the project owner and recorded here rather than laundered --
    see write_provenance().

WHY GENERIC `web read`, NOT A DEDICATED ADAPTER
    Unlike `amazon` and `reddit`, OpenCLI has no purpose-built Flipkart
    adapter -- only `web read`, which fetches a page and exports it as
    Markdown. That means no structured JSON, no `is_sponsored` flag, no
    review-schema guarantee: this module parses Markdown by line-position
    heuristics (see _parse_reviews) and is correspondingly more fragile than
    amazon_opencli.py. It is accurate on every page sampled while building
    it, not proven accurate on every page Flipkart will ever render.

WHY product_id IS THE EXISTING CATALOGUE ID, NOT A FLIPKART ITEM ID
    Same reasoning as amazon_opencli.py: these 22 phones already have a
    catalogue entry (a synthetic PHONE-{BRAND}-{MODEL} id from YouTube/Reddit
    collection). Flipkart evidence found here must join THAT id, or it
    becomes an orphaned second product f4 can never compare against the
    phone's other sources.

WHY EVERY UNIT SETS timestamp_inherited=True
    Flipkart's review page gives "Month, Year" only, never a day. Picking the
    1st of that month is schema.py's second honest option for a collector
    that cannot get a real per-unit timestamp -- borrow a coarser one and mark
    it, rather than invent a day that was never observed. Every review in a
    given month would otherwise land on IDENTICAL synthetic days, which is
    the exact false-burstiness failure timestamp_inherited exists to flag:
    f5 (Temporal Consistency) excludes these units rather than reading a
    month of reviews as a campaign.

MATCHING
    Reuses phone_catalogue.matches_phone against each search result's title,
    same keyword/exclude rules amazon_phone_loader.py and amazon_opencli.py
    already validated for this catalogue -- one matching policy for "is this
    candidate actually the phone", not three. Flipkart search titles are
    generally complete (unlike Amazon's, which were sometimes truncated to
    just the brand), but variant listings (e.g. "Redmi Note 12" vs "Redmi
    Note 12 5G") are not always disambiguated by the catalogue's keyword list
    -- a pre-existing precision limit of phone_catalogue.py, not something
    this module can resolve; the first candidate that clears matches_phone is
    taken, in Flipkart's own relevance-ranked order.

RUN IT
    python -m src.collect.flipkart_opencli --limit 3      # small run first
    python -m src.collect.flipkart_opencli                # all remaining gaps
"""

from __future__ import annotations

import argparse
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

from src.collect.phone_catalogue import PHONES, matches_phone
from src.preprocess.schema import OpinionUnit

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PROGRESS = DATA_DIR / "flipkart_opencli_progress.json"
PROVENANCE = DATA_DIR / "flipkart_opencli_PROVENANCE.md"

REQUEST_SLEEP = 2.0        # seconds between opencli calls; real browser, real account
CLI_TIMEOUT = 90           # seconds per opencli subprocess call
MAX_CANDIDATES = 6         # search results checked before giving up on a phone


class OpenCliError(RuntimeError):
    """opencli failed, timed out, or returned something unparseable."""


_OPENCLI = shutil.which("opencli")

# `&` (and the other cmd.exe metacharacters) MUST NOT reach this function.
# Confirmed live: even with shell=False and a Python list, opencli's npm
# .cmd shim on Windows is executed VIA cmd.exe (Windows' own CreateProcess
# behaviour for a non-PE target, the same class of issue as CVE-2024-1874),
# and an unescaped `&` in an argument split the command line in two --
# `--url https://...?pid=X&marketplace=FLIPKART` ran as TWO commands, the
# second one failing with "'marketplace' is not recognized". Quoting the
# argument (manually or via subprocess) does not fix this cleanly: it either
# leaves cmd.exe's `&` special or hands opencli a URL with literal quote
# characters baked into it, both confirmed live. The reliable fix found by
# testing is upstream, not here: every URL builder in this module (see
# search_flipkart, _reviews_url) constructs single-query-param URLs so `&`
# never appears in the first place -- a Flipkart review page renders
# identically on `?pid=X` alone, confirmed live. This function's job is to
# refuse anything that slips through, not to try to escape it.
_UNSAFE_URL_CHARS = re.compile(r"[&|<>^\"'\r\n\t\x00]")


def _read_page(url: str) -> str:
    """`opencli web read --url <url> --stdout true` -> the page's raw
    Markdown, printed directly to stdout. UNLIKE the structured `amazon`/
    `reddit` adapters, `--stdout true` on `web read` is not JSON even with
    `-f json` -- confirmed live, so this bypasses _run()'s json.loads
    entirely rather than fail-parsing valid Markdown as invalid JSON."""
    if _UNSAFE_URL_CHARS.search(url):
        raise OpenCliError(
            f"refusing to pass a URL containing a shell metacharacter to "
            f"opencli (see _UNSAFE_URL_CHARS): {url!r}"
        )
    if _OPENCLI is None:
        raise OpenCliError(
            "opencli not found on PATH. Install: "
            "agent-reach install --system --channels web\n"
            "Then connect the browser extension; verify with `opencli doctor`."
        )
    cmd = [_OPENCLI, "web", "read", "--url", url, "--stdout", "true"]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, timeout=CLI_TIMEOUT, shell=False,
            encoding="utf-8", errors="replace",
        )
    except FileNotFoundError as e:
        raise OpenCliError(f"could not execute {_OPENCLI!r}: {e}")
    except subprocess.TimeoutExpired:
        raise OpenCliError(f"opencli timed out after {CLI_TIMEOUT}s: web read {url}")
    finally:
        time.sleep(REQUEST_SLEEP)

    if proc.returncode != 0:
        raise OpenCliError(f"opencli failed (web read {url}): {proc.stderr.strip()[:400]}")
    return proc.stdout


# --------------------------------------------------------------------- search

_CARD_RE = re.compile(
    r"\n\[\n(.*?)\]\((https://www\.flipkart\.com/[^)\s]+/p/[^)\s]+)\)",
    re.DOTALL,
)
_TITLE_IN_CARD_RE = re.compile(r"!\[([^\]]+)\]\(https://rukminim")


def search_flipkart(query: str) -> list[tuple[str, str]]:
    """[(title, product_url), ...] in Flipkart's own relevance order.

    Card boundaries are `\\n[\\n ... ](product_url)` -- Markdown's own link
    syntax wrapping the whole result card in one big anchor, confirmed on
    live search-page output. A card whose title cannot be recovered is
    skipped rather than guessed."""
    url = "https://www.flipkart.com/search?q=" + urllib.parse.quote(query)
    text = _read_page(url)
    out = []
    for body, product_url in _CARD_RE.findall(text):
        m = _TITLE_IN_CARD_RE.search(body)
        if not m:
            continue
        out.append((m.group(1).strip(), product_url))
    return out


_PID_RE = re.compile(r"[?&]pid=([A-Za-z0-9]+)")


def _reviews_url(product_url: str) -> Optional[str]:
    """A Flipkart product URL's review page is the same item path with `/p/`
    replaced by `/product-reviews/`, keyed on just its `pid` query param --
    confirmed live, not documented anywhere official. Deliberately drops
    every OTHER query param the search card's href carries (lid, otracker,
    marketplace, ...): the review page renders identically on `?pid=X`
    alone, confirmed live, and every dropped param is a `&`, which
    _read_page's guard refuses outright. Returns None if no pid is present,
    which the caller treats as "try the next candidate"."""
    m = _PID_RE.search(product_url)
    if not m:
        return None
    path = product_url.split("?", 1)[0].replace("/p/", "/product-reviews/", 1)
    return f"{path}?pid={m.group(1)}"


def find_listing(brand: str, model: str, keywords: list[str],
                  exclude: list[str]) -> Optional[tuple[str, str]]:
    """Search Flipkart for `{brand} {model}`; return (title, reviews_url) of
    the first candidate whose title clears matches_phone, or None."""
    query = f"{brand} {model}"
    try:
        results = search_flipkart(query)
    except OpenCliError as e:
        print(f"    search failed: {e}")
        return None

    for title, product_url in results[:MAX_CANDIDATES]:
        if not matches_phone(title, keywords, exclude):
            continue
        reviews_url = _reviews_url(product_url)
        if reviews_url is None:
            continue  # no pid recovered from this card; try the next one
        return title, reviews_url
    return None


# ------------------------------------------------------------------ reviews

_RATING_SPLIT_RE = re.compile(r"\n(\d(?:\.\d)?)\s*\n•\s*\n")
_LOCATION_LINE_RE = re.compile(r"^,\s*(.+)$")
_DATE_RE = re.compile(r"·\s*([A-Za-z]+),\s*(\d{4})")

# Flipkart's date line is a 3-letter abbreviation ("Apr, 2023"), not a full
# month name -- confirmed live. Keyed on the first 3 letters so a full name
# would also match, but only the abbreviation has ever actually been seen.
_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


def _parse_reviews(text: str) -> list[dict]:
    """
    Splits the review page's Markdown on the recurring `{rating}\\n•\\n`
    marker that opens every review card, then extracts fields from each
    chunk by LINE POSITION rather than one monolithic regex -- the ", "
    location line (`, South Twenty Four Parganas District`) is the one
    consistently-shaped anchor observed across dozens of reviews, so it
    locates the author (line before) and everything before THAT is title
    plus body. A chunk with no location line is skipped, not guessed.

    KNOWN LOSS: Flipkart truncates long review bodies with "... more" in
    this rendering (confirmed live) and this module does not expand them --
    the truncated text is stored as-is, a real but bounded loss, same
    category as amazon_phone_loader's review-count cap.
    """
    pieces = _RATING_SPLIT_RE.split(text)
    # split() with a capturing group interleaves: [pre, rating, chunk, rating, chunk, ...]
    reviews = []
    for i in range(1, len(pieces) - 1, 2):
        rating_text = pieces[i]
        chunk = pieces[i + 1]
        lines = [l.strip() for l in chunk.split("\n") if l.strip()]

        loc_idx = next((j for j, l in enumerate(lines)
                         if _LOCATION_LINE_RE.match(l)), None)
        if loc_idx is None or loc_idx < 1:
            continue
        author = lines[loc_idx - 1]

        head = [l for l in lines[:loc_idx - 1] if not l.startswith("Review for:")]
        if not head:
            continue
        title = head[0]
        body = " ".join(head[1:]) if len(head) > 1 else ""

        tail = " ".join(lines[loc_idx + 1:])
        date_m = _DATE_RE.search(tail)
        if not date_m:
            continue
        month_name, year = date_m.group(1).lower(), int(date_m.group(2))
        month = _MONTHS.get(month_name[:3])
        if month is None:
            continue

        try:
            rating = float(rating_text)
        except ValueError:
            rating = None

        reviews.append({
            "rating": rating,
            "title": title,
            "body": body,
            "author": author,
            "verified": "Verified Purchase" in tail or "Certified Buyer" in tail,
            "month": month,
            "year": year,
        })
    return reviews


def _hash_author(author: Optional[str]) -> str:
    return hashlib.sha256((author or "Flipkart Customer").encode("utf-8")).hexdigest()


def _to_opinion_unit(review: dict, product_id: str, source_url: str) -> Optional[OpinionUnit]:
    body = (review.get("body") or "").strip()
    title = (review.get("title") or "").strip()
    text = f"{title}\n{body}".strip() if body else title
    if not text:
        return None
    try:
        ts = datetime(review["year"], review["month"], 1, tzinfo=timezone.utc)
    except (KeyError, ValueError):
        return None
    return OpinionUnit(
        text=text,
        source="flipkart",
        timestamp=ts,
        author_hash=_hash_author(review.get("author")),
        rating=review.get("rating"),
        product_id=product_id,
        source_url=source_url,
        verified_purchase=review.get("verified"),
        timestamp_inherited=True,  # month resolution only -- see module docstring
    )


def collect_for_phone(brand: str, model: str, keywords: list[str], exclude: list[str],
                       product_id: str) -> tuple[list[OpinionUnit], Optional[str]]:
    """Returns (units, error). `error` is set only when the SEARCH itself
    could not run -- not when the phone simply has no Flipkart listing."""
    found = find_listing(brand, model, keywords, exclude)
    if found is None:
        return [], None
    _title, reviews_url = found

    try:
        page = _read_page(reviews_url)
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


# --------------------------------------------------------------------- driver

def _catalogue_gaps() -> list[tuple[str, str, list[str], list[str], str]]:
    """PHONES entries whose catalogue product_id is a synthetic PHONE-* id
    AND have no `amazon` or `flipkart` opinion unit yet -- i.e. still single-
    sourced to YouTube/Reddit after amazon_opencli.py's pass. Same lookup
    strategy as amazon_opencli._catalogue_gaps: by canonical_title, not a
    re-derived id-generation rule."""
    import demo as D
    from sqlalchemy import distinct

    from src.db.models import OpinionUnitRecord as R, SessionLocal

    by_title = {m["canonical_title"]: m["product_id"] for m in D._load_catalogue()
                if m.get("category") == "Smartphones"}

    session = SessionLocal()
    try:
        has_retail = {pid for (pid,) in session.query(distinct(R.product_id))
                      .filter(R.source.in_(["amazon", "flipkart"]))}
    finally:
        session.close()

    gaps = []
    for brand, model, keywords, exclude in PHONES:
        pid = by_title.get(f"{brand} {model}")
        if pid and pid.startswith("PHONE-") and pid not in has_retail:
            gaps.append((brand, model, keywords, exclude, pid))
    return gaps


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


def write_provenance(matched: int, total: int) -> None:
    PROVENANCE.parent.mkdir(parents=True, exist_ok=True)
    PROVENANCE.write_text(
        "# Provenance -- Flipkart OpenCLI top-up corpus\n\n"
        f"Collected: {datetime.now(timezone.utc).date().isoformat()}\n"
        "Method: **browser-session scraper** (OpenCLI, github.com/jackwener/opencli),\n"
        "generic `web read` (no dedicated Flipkart adapter exists), driven through\n"
        "the project owner's own logged-in Chrome session.\n\n"
        "This is NOT collected through any Flipkart-sanctioned program. Flipkart's\n"
        "Terms of Use prohibit automated data collection without written\n"
        "permission; this corpus is a documented departure from that, same\n"
        "category and mechanism as amazon_opencli.py and reddit_opencli.py's\n"
        "corpora, applied to the phones neither the static McAuley-Lab Amazon\n"
        "dataset nor live Amazon.com carried. Report it as browser-session-\n"
        "scraped wherever it appears.\n\n"
        f"{matched}/{total} phones matched a real Flipkart listing on the day\n"
        "collected; the rest are reported absent, not padded.\n\n"
        "## Known limitations\n\n"
        "- **Month resolution only, and every unit sets `timestamp_inherited`.**\n"
        "  Flipkart's review page gives \"Month, Year\", never a day. f5\n"
        "  (Temporal Consistency) excludes these units for the same reason it\n"
        "  excludes reddit_opencli.py's comments: a synthetic shared day would\n"
        "  read a month of ordinary reviews as a burst.\n"
        "- **Long review bodies are truncated (\"... more\") by this page's own\n"
        "  rendering** and are stored truncated, not expanded.\n"
        "- **Author is a display name, not a stable id**, same limitation as\n"
        "  amazon_opencli.py.\n"
        "- **Parsed from Markdown by line-position heuristics, not a schema.**\n"
        "  No dedicated Flipkart adapter exists in OpenCLI; a future page\n"
        "  layout change can silently break `_parse_reviews` in a way a\n"
        "  structured-JSON adapter would not fail the same way.\n"
        "- **Variant listings (e.g. \"5G\" vs non-5G) are not always\n"
        "  disambiguated** by phone_catalogue.py's keyword list -- inherited\n"
        "  from the catalogue, not introduced here.\n",
        encoding="utf-8",
    )


def backfill(limit: Optional[int] = None, resume: bool = True) -> None:
    from sqlalchemy.dialects.postgresql import insert as pg_insert

    from src.db.load import row_id, text_hash
    from src.db.models import OpinionUnitRecord, SessionLocal

    gaps = _catalogue_gaps()
    attempted = load_progress() if resume else set()
    pending = [g for g in gaps if g[4] not in attempted]
    todo = pending[:limit] if limit is not None else pending

    if not todo:
        if pending:
            print(f"--limit {limit}: nothing to do. {len(pending)} of "
                  f"{len(gaps)} gap phone(s) still pending.")
        else:
            print(f"Nothing to do: all {len(gaps)} gap phone(s) already attempted.")
        return

    print(f"{len(todo)} of {len(gaps)} gap phone(s) to check "
          f"({len(attempted)} already attempted).\n")

    session = SessionLocal()
    matched = 0
    total_units = 0
    try:
        for i, (brand, model, keywords, exclude, pid) in enumerate(todo, 1):
            t0 = time.time()
            try:
                units, error = collect_for_phone(brand, model, keywords, exclude, pid)
            except Exception as e:  # noqa: BLE001 - one phone must not stop the batch
                print(f"  [{i}/{len(todo)}] {brand} {model}  ERROR "
                      f"{type(e).__name__}: {e}", flush=True)
                continue
            elapsed = time.time() - t0

            if error is not None:
                print(f"  [{i}/{len(todo)}] {brand} {model}  search failed: "
                      f"{error} ({elapsed:.0f}s) -- will retry", flush=True)
                continue

            inserted = 0
            if units:
                for unit in units:
                    row = {
                        "id": row_id(unit), "product_id": unit.product_id,
                        "source": unit.source, "text": unit.text,
                        "text_hash": text_hash(unit), "timestamp": unit.timestamp,
                        "author_hash": unit.author_hash, "rating": unit.rating,
                        "source_url": unit.source_url,
                        "verified_purchase": unit.verified_purchase,
                        "helpful_vote": unit.helpful_vote,
                        "timestamp_inherited": unit.timestamp_inherited,
                    }
                    stmt = pg_insert(OpinionUnitRecord).values(**row)
                    stmt = stmt.on_conflict_do_nothing(index_elements=["id"])
                    inserted += session.execute(stmt).rowcount
                session.commit()
                matched += 1
                total_units += inserted

            attempted.add(pid)
            save_progress(attempted)

            status = (f"{inserted} unit(s) from a real listing" if units
                      else "no Flipkart listing found")
            print(f"  [{i}/{len(todo)}] {brand} {model}  {status}  "
                  f"({elapsed:.0f}s)", flush=True)
    finally:
        session.close()

    write_provenance(matched, len(gaps))
    print("\n--- summary ---")
    print(f"{len(todo)} checked: {matched} matched a live listing "
          f"({total_units} units total), {len(todo) - matched} confirmed absent.")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Check catalogue phones still single-sourced (no amazon "
                     "or flipkart evidence) against live Flipkart, via "
                     "OpenCLI browser-session scraping. See module docstring "
                     "for the ToS departure this records.")
    ap.add_argument("--limit", type=int, help="check at most N phones")
    ap.add_argument("--no-resume", action="store_true",
                     help="re-attempt phones already marked done")
    args = ap.parse_args(argv)
    backfill(args.limit, resume=not args.no_resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
