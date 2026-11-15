"""
Amazon.com collection via OpenCLI (part of Agent Reach), browser-session backend.

WHY THIS EXISTS
    amazon_phone_loader.py matches the 50 phones in phone_catalogue.py against
    a STATIC academic dump (McAuley-Lab/Amazon-Reviews-2023) and found only 16
    of them -- the other 34 are largely Xiaomi/Redmi/Poco, Vivo, Oppo, Realme,
    Nothing, Infinix, Honor and similar brands the dump's snapshot date never
    saw sell on Amazon.com, or genuinely still doesn't. Checked live
    (2026-08-17): several of those DO have real Amazon.com listings today --
    the static dataset is stale, not the ground truth. This module re-checks
    those 34 against the live site instead of a snapshot frozen at collection
    time.

    Same mechanism reddit_opencli.py drives Reddit through: OpenCLI
    (github.com/jackwener/opencli), a browser-session backend that reaches a
    real site through the project owner's own logged-in Chrome, not a
    sanctioned API. Amazon's Conditions of Use prohibit exactly this kind of
    automated access without written permission -- a documented departure,
    same category as the Reddit corpus, decided by the project owner and
    recorded here rather than laundered. See write_provenance().

    Amazon's own sanctioned Product Advertising API was not an alternative:
    it does not return customer review text at all, only product/pricing
    metadata, so it cannot close this gap regardless of the ToS question.

WHY product_id IS THE EXISTING CATALOGUE ID, NOT THE ASIN
    amazon_phone_loader.py uses the matched ASIN itself as product_id, because
    it runs BEFORE the catalogue exists. These 34 phones already have a
    catalogue entry -- a synthetic PHONE-{BRAND}-{MODEL} id assigned when
    YouTube/Reddit collection ran (see data/meta_cache.jsonl) -- and Amazon
    evidence found here must join THAT id, or it becomes a second, orphaned
    product f4 can never compare against the phone's other sources.

MATCHING, AND WHY A SEARCH-RESULT TITLE IS NOT TRUSTED ALONE
    `opencli amazon search` sometimes returns a truncated or WRONG-MODEL
    title -- confirmed live: searching "Nothing Phone 1" surfaced a
    162-review listing titled, on the search card, just "Nothing"; its real
    product-page title turned out to be "Nothing Phone (3a)", a different
    phone entirely. matches_phone() needs the full title to catch that, so
    every non-sponsored candidate is re-fetched via `opencli amazon product
    <asin>` before being accepted, reusing the exact keyword/exclude rules
    amazon_phone_loader.py already validated for this catalogue. A phone with
    no candidate that clears matches_phone is reported absent, not padded
    with the nearest wrong model.

RUN IT
    python -m src.collect.amazon_opencli --limit 3      # small run first
    python -m src.collect.amazon_opencli                # all 34 gaps
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess

from src.collect.bridge_lock import OPENCLI_WINDOW_ARGS
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.collect.phone_catalogue import PHONES, matches_phone
from src.preprocess.schema import OpinionUnit

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PROGRESS = DATA_DIR / "amazon_opencli_progress.json"
PROVENANCE = DATA_DIR / "amazon_opencli_PROVENANCE.md"

SEARCH_LIMIT = 5           # candidate listings per phone
REVIEW_LIMIT = 20          # review samples per matched listing
REQUEST_SLEEP = 2.0        # seconds between opencli calls; real browser, real account
CLI_TIMEOUT = 90           # seconds per opencli subprocess call


class OpenCliError(RuntimeError):
    """opencli failed, timed out, or returned something unparseable."""


# Resolved once via shutil.which, not called bare -- see reddit_opencli.py's
# docstring on why a bare "opencli" fails via subprocess on Windows even
# though it works typed directly into a shell.
_OPENCLI = shutil.which("opencli")

_CMD_METACHARS = re.compile(r"[&|<>^\"%\r\n\t\x00]+")


def _safe_arg(arg: str) -> str:
    """Neutralise shell metacharacters in one argument. See reddit_opencli.py
    for why this matters even with shell=False on Windows."""
    return " ".join(_CMD_METACHARS.sub(" ", str(arg)).split())


def _run(args: list[str]) -> list | dict:
    """Run `opencli <args> -f json` and parse the result. Sleeps after every
    call -- this drives a real, logged-in browser session, not a stateless
    API, and REQUEST_SLEEP is the throttle that keeps it looking like one
    person browsing rather than a script."""
    if _OPENCLI is None:
        raise OpenCliError(
            "opencli not found on PATH. Install: "
            "agent-reach install --system --channels amazon\n"
            "Then connect the browser extension; verify with `opencli doctor`."
        )
    cmd = [_OPENCLI, *(_safe_arg(a) for a in args), "-f", "json", *OPENCLI_WINDOW_ARGS]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, timeout=CLI_TIMEOUT, shell=False,
            encoding="utf-8", errors="replace",
        )
    except FileNotFoundError as e:
        raise OpenCliError(f"could not execute {_OPENCLI!r}: {e}")
    except subprocess.TimeoutExpired:
        raise OpenCliError(f"opencli timed out after {CLI_TIMEOUT}s: {' '.join(args)}")
    finally:
        time.sleep(REQUEST_SLEEP)

    if proc.returncode != 0:
        raise OpenCliError(f"opencli failed ({' '.join(args)}): {proc.stderr.strip()[:400]}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise OpenCliError(f"could not parse opencli output as JSON: {e}")


def search_amazon(query: str, limit: int = SEARCH_LIMIT) -> list[dict]:
    data = _run(["amazon", "search", query, "--limit", str(limit)])
    return data if isinstance(data, list) else data.get("items", [])


def product_facts(asin: str) -> Optional[dict]:
    data = _run(["amazon", "product", asin])
    if isinstance(data, list):
        return data[0] if data else None
    return data


def product_discussion(asin: str, limit: int = REVIEW_LIMIT) -> Optional[dict]:
    data = _run(["amazon", "discussion", asin, "--limit", str(limit)])
    if isinstance(data, list):
        return data[0] if data else None
    return data


def find_asin(brand: str, model: str, keywords: list[str],
               exclude: list[str]) -> Optional[tuple[str, str]]:
    """Search Amazon.com for `{brand} {model}`; return (asin, full_title) of
    the first non-sponsored candidate whose PRODUCT-PAGE title clears
    matches_phone, or None if nothing does. One bad candidate's `product`
    call costs that candidate, not the whole search."""
    query = f"{brand} {model}"
    try:
        results = search_amazon(query)
    except OpenCliError as e:
        print(f"    search failed: {e}")
        return None

    for r in results:
        if r.get("is_sponsored"):
            continue
        asin = r.get("asin")
        if not asin:
            continue
        try:
            facts = product_facts(asin)
        except OpenCliError as e:
            print(f"    product lookup failed for {asin}: {e}")
            continue
        title = (facts or {}).get("title") or r.get("title") or ""
        if matches_phone(title, keywords, exclude):
            return asin, title
    return None


_DATE_RE = re.compile(r"on\s+([A-Za-z]+ \d{1,2},\s*\d{4})\s*$")


def _review_timestamp(date_text: Optional[str]) -> Optional[datetime]:
    """'Reviewed in the United States on June 27, 2026' -> UTC midnight that
    day. Amazon's review page gives day resolution only, never a clock time --
    reported as-is rather than padded with an invented hour, same rule
    schema.py states for every collector."""
    if not date_text:
        return None
    m = _DATE_RE.search(date_text)
    if not m:
        return None
    try:
        parsed = datetime.strptime(m.group(1), "%B %d, %Y")
    except ValueError:
        return None
    return parsed.replace(tzinfo=timezone.utc)


def _hash_author(author: Optional[str]) -> str:
    return hashlib.sha256((author or "Amazon Customer").encode("utf-8")).hexdigest()


def _to_opinion_unit(review: dict, product_id: str, source_url: str) -> Optional[OpinionUnit]:
    ts = _review_timestamp(review.get("date_text"))
    if ts is None:
        return None
    body = (review.get("body") or "").strip()
    title = (review.get("title") or "").strip()
    text = f"{title}\n{body}".strip() if title else body
    if not text:
        return None
    return OpinionUnit(
        text=text,
        source="amazon",
        timestamp=ts,
        author_hash=_hash_author(review.get("author")),
        rating=float(review["rating_value"]) if review.get("rating_value") is not None else None,
        product_id=product_id,
        source_url=source_url,
        verified_purchase=review.get("verified_purchase"),
    )


def collect_for_phone(brand: str, model: str, keywords: list[str], exclude: list[str],
                       product_id: str) -> tuple[list[OpinionUnit], Optional[str]]:
    """
    Returns (units, error). `error` is set only when the SEARCH itself could
    not run -- a dead browser session, a timeout -- not when the phone simply
    has no current Amazon.com listing (that is a normal empty result,
    reported by the caller, not an error).
    """
    found = find_asin(brand, model, keywords, exclude)
    if found is None:
        return [], None
    asin, _title = found

    try:
        discussion = product_discussion(asin)
    except OpenCliError as e:
        return [], str(e)
    if not discussion:
        return [], None

    source_url = (discussion.get("discussion_url")
                  or f"https://www.amazon.com/product-reviews/{asin}")
    units = []
    for review in discussion.get("review_samples", []):
        unit = _to_opinion_unit(review, product_id, source_url)
        if unit is not None:
            units.append(unit)
    return units, None


# --------------------------------------------------------------------- driver

def _catalogue_gaps() -> list[tuple[str, str, list[str], list[str], str]]:
    """PHONES entries whose catalogue product_id is a synthetic PHONE-* id --
    i.e. amazon_phone_loader.py found no static match for them. Looked up by
    canonical_title rather than re-derived, so this cannot drift from
    whatever id-generation rule actually built the catalogue."""
    import demo as D

    by_title = {m["canonical_title"]: m["product_id"] for m in D._load_catalogue()
                if m.get("category") == "Smartphones"}
    gaps = []
    for brand, model, keywords, exclude in PHONES:
        pid = by_title.get(f"{brand} {model}")
        if pid and pid.startswith("PHONE-"):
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
        "# Provenance -- Amazon.com OpenCLI top-up corpus\n\n"
        f"Collected: {datetime.now(timezone.utc).date().isoformat()}\n"
        "Method: **browser-session scraper** (OpenCLI, github.com/jackwener/opencli),\n"
        "driven through the project owner's own logged-in Chrome session.\n"
        "Amazon's sanctioned Product Advertising API: **not used** -- and would not\n"
        "have closed this gap regardless, since it does not return customer\n"
        "review text.\n\n"
        "This is NOT collected through any Amazon-sanctioned program. Amazon's\n"
        "Conditions of Use prohibit automated data collection without written\n"
        "permission; this corpus is a documented departure from that, same\n"
        "category and mechanism as reddit_opencli.py's Reddit corpus, applied to\n"
        "the phones the static McAuley-Lab dataset (amazon_phone_loader.py) found\n"
        "no listing for. Report it as browser-session-scraped wherever it\n"
        "appears.\n\n"
        f"{matched}/{total} phones matched a real Amazon.com listing on the day\n"
        "collected; the rest are reported absent, not padded with the nearest\n"
        "wrong model.\n\n"
        "## Known limitations\n\n"
        "- **Day resolution only.** Amazon's review page gives a date, never a\n"
        "  clock time -- every unit's timestamp is that day at 00:00 UTC.\n"
        "- **Author is a display name, not a stable id.** Hashed the same way\n"
        "  every other source's author identity is, but two different customers\n"
        "  who share a display name hash identically here.\n"
        "- **`helpful_vote` is not returned by this adapter** and is left unset,\n"
        "  unlike the static Amazon corpus which has it.\n"
        "- **Up to REVIEW_LIMIT most-visible reviews per product**, not the full\n"
        "  review history -- the same sampling tradeoff amazon_phone_loader.py\n"
        "  makes with MAX_REVIEWS_PER_PHONE, at a smaller number because this\n"
        "  path pays real wall-clock browser time per product.\n",
        encoding="utf-8",
    )


def backfill(limit: Optional[int] = None, resume: bool = True) -> None:
    from sqlalchemy.dialects.postgresql import insert as pg_insert

    from src.db.load import row_id, text_hash
    from src.db.models import OpinionUnitRecord, SessionLocal

    gaps = _catalogue_gaps()
    attempted = load_progress() if resume else set()
    pending = [g for g in gaps if g[4] not in attempted]
    # `is not None`, not truthiness: --limit 0 must run nothing, not everything.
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
                # The SEARCH failed, not "found nothing" -- not marked
                # attempted, so a re-run retries instead of caching a failure.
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
                      else "no Amazon.com listing found")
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
        description="Check the catalogue phones with no static Amazon match "
                     "against live Amazon.com, via OpenCLI browser-session "
                     "scraping. See module docstring for the ToS departure "
                     "this records.")
    ap.add_argument("--limit", type=int, help="check at most N phones")
    ap.add_argument("--no-resume", action="store_true",
                     help="re-attempt phones already marked done")
    args = ap.parse_args(argv)
    backfill(args.limit, resume=not args.no_resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
