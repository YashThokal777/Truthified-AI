"""
Collect Reddit for the 60 E5 annotation products specifically, and PERSIST it.

WHY A THIRD REDDIT ENTRY POINT EXISTS
    There were two, and neither does this job:

      reddit_opencli.collect()   sweeps the whole catalogue in catalogue
                                 order, driven by its own progress file. It
                                 writes the cache, but there is no way to
                                 say "these 60 products, in this order".
      reddit_live.ensure_reddit_collected()  runs for exactly one product on
                                 demand and returns units IN MEMORY. It does
                                 not write the cache at all.

    That second fact is why the corpus showed zero Reddit units for every
    annotation product even though Reddit has been a live source for weeks:
    live collection feeds the dashboard and the database, and nothing on
    that path ever reaches data/reddit_opencli_cache.jsonl, which is what
    src/data/audit.SOURCE_CACHES reads. (The cache pointer was ALSO wrong --
    it named a reddit_cache.jsonl that has never existed. Fixed 2026-08-29;
    see that constant's comment.)

    So this module targets a named product list and appends what it finds to
    the same cache reddit_opencli.collect() writes, using the same dedup
    rule, so the two cannot disagree about what is on disk.

WHAT IT DOES NOT DO
    It does not invent Reddit coverage. A dash-kit bezel or a novelty keycap
    genuinely has no Reddit discussion, and a product that comes back empty
    is recorded as attempted-and-empty, not retried forever. Absence of
    discussion is itself evidence about a product and must not be papered
    over -- the E5 sample deliberately contains thin and obscure products
    (13 of the 60 sit below N_MIN) because the refusal gate is what they
    test.

RESUMABLE, AND SAFE TO INTERRUPT
    Progress is written per product, and a product whose SEARCH FAILED is
    deliberately not marked done -- only a search that completed, whether it
    found units or not. Re-running picks up exactly what was never actually
    searched. Same rule reddit_backfill.py documents from a live run where a
    browser disconnect mid-batch left 51 of 93 correctly un-marked.

Run:
    python -m src.collect.reddit_for_annotation
    python -m src.collect.reddit_for_annotation --limit 5
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Optional

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
ANNOTATION_SHEET = DATA_DIR / "annotation" / "annotation_a.csv"
META_CACHE = DATA_DIR / "meta_cache.jsonl"
OUT_CACHE = DATA_DIR / "reddit_opencli_cache.jsonl"
PROGRESS = DATA_DIR / "reddit_for_annotation_progress.json"

# Between products. The collector itself throttles between threads; this is
# the gap between whole searches, and it exists because this drives a real
# logged-in browser session, not an API.
BETWEEN_PRODUCTS_S = 2.0

# Stop after this many consecutive failures. A dead browser bridge fails every
# remaining product identically, and grinding through 50 more of them wastes
# ten minutes and teaches nothing.
MAX_CONSECUTIVE_FAILURES = 5


def annotation_product_ids(sheet: Optional[Path] = None) -> list[str]:
    """The 60 product ids in the E5 set, in sheet order.

    Read from annotation_a.csv rather than re-running the sampler: the
    sampler is seeded but the sheet is the artefact the annotators are
    actually rating, and those two must not be allowed to drift.
    """
    sheet = sheet or ANNOTATION_SHEET
    if not sheet.exists():
        return []
    with sheet.open(encoding="utf-8") as f:
        return [r["product_id"] for r in csv.DictReader(f) if r.get("product_id")]


def load_titles() -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not META_CACHE.exists():
        return out
    with META_CACHE.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                out[rec["product_id"]] = rec
    return out


def load_progress() -> set[str]:
    if not PROGRESS.exists():
        return set()
    try:
        return set(json.loads(PROGRESS.read_text(encoding="utf-8")).get("attempted", []))
    except (ValueError, OSError):
        return set()


def save_progress(attempted: set[str]) -> None:
    PROGRESS.write_text(json.dumps({"attempted": sorted(attempted)}, indent=2),
                        encoding="utf-8")


def _existing_dedup_keys() -> set[str]:
    """Dedup against what is ALREADY in the cache, using the collector's own
    key. Appending without this check is how a re-run double-counts evidence
    against N_MIN and inflates f6 -- reddit_opencli.collect()'s own comment
    records that exact incident."""
    from src.collect.reddit_loader import _dedup_key

    keys: set[str] = set()
    if not OUT_CACHE.exists():
        return keys
    with OUT_CACHE.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    keys.add(_dedup_key(json.loads(line).get("text") or ""))
                except ValueError:
                    continue
    return keys


def _unit_to_row(u) -> dict:
    return {
        "text": u.text,
        "source": "reddit",
        "timestamp": u.timestamp.isoformat() if u.timestamp else None,
        "author_hash": u.author_hash,
        "rating": u.rating,
        "product_id": u.product_id,
        "source_url": u.source_url,
        "account_age_days": getattr(u, "account_age_days", None),
        "author_karma": getattr(u, "author_karma", None),
        "timestamp_inherited": bool(getattr(u, "timestamp_inherited", False)),
    }


def run(limit: Optional[int] = None) -> dict:
    from src.collect.reddit_loader import _dedup_key, build_query
    from src.collect.reddit_opencli import collect_for_product

    ids = annotation_product_ids()
    if not ids:
        print(f"  No annotation sheet at {ANNOTATION_SHEET}.")
        return {}
    meta = load_titles()
    attempted = load_progress()

    todo = [p for p in ids if p not in attempted]
    if limit is not None:
        todo = todo[:limit]
    if not todo:
        print(f"  Nothing to do: all {len(ids)} annotation products attempted.")
        return {"attempted": 0}

    seen = _existing_dedup_keys()
    print(f"{len(todo)} of {len(ids)} annotation products to search "
          f"({len(attempted)} already attempted).")
    print("Real browser session, throttled -- expect 15-90s each.\n")

    found_units = 0
    with_units = empty = failed = 0
    consecutive_failures = 0

    with OUT_CACHE.open("a", encoding="utf-8") as sink:
        for i, pid in enumerate(todo, 1):
            entry = meta.get(pid) or {}
            title = entry.get("canonical_title") or ""
            if not title:
                print(f"  [{i}/{len(todo)}] {pid}  SKIP (no title in meta_cache)")
                attempted.add(pid)
                save_progress(attempted)
                continue

            query = build_query(title, entry.get("brand"))
            t0 = time.time()
            try:
                units, error = collect_for_product(pid, query, author_names={})
            except Exception as e:  # noqa: BLE001 - one product must not stop the run
                units, error = [], f"{type(e).__name__}: {e}"

            elapsed = time.time() - t0
            if error is not None:
                # NOT marked attempted -- a failed search is not an answer.
                failed += 1
                consecutive_failures += 1
                print(f"  [{i}/{len(todo)}] {pid}  FAILED after {elapsed:.0f}s: {error}",
                      flush=True)
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    print(f"\n  [!] {MAX_CONSECUTIVE_FAILURES} consecutive failures -- "
                          "the browser bridge is probably down. Stopping; re-run "
                          "to resume.")
                    break
                continue

            consecutive_failures = 0
            new = 0
            for u in units:
                key = _dedup_key(u.text or "")
                if key in seen:
                    continue
                seen.add(key)
                sink.write(json.dumps(_unit_to_row(u), ensure_ascii=False) + "\n")
                new += 1
            sink.flush()
            found_units += new
            if new:
                with_units += 1
            else:
                empty += 1
            attempted.add(pid)
            save_progress(attempted)
            print(f"  [{i}/{len(todo)}] {pid}  {new} new unit(s) in {elapsed:.0f}s",
                  flush=True)
            time.sleep(BETWEEN_PRODUCTS_S)

    print(f"\n  products with Reddit evidence : {with_units}")
    print(f"  products with none found      : {empty}")
    print(f"  searches that failed          : {failed}")
    print(f"  new units written             : {found_units}")
    return {"with_units": with_units, "empty": empty, "failed": failed,
            "new_units": found_units}


def main(argv: Optional[list[str]] = None) -> int:
    import io
    import sys

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    run(limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
