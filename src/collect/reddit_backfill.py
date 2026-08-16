"""
Backfill live Reddit collection for the products that need it most.

WHAT "NEED IT MOST" MEANS
    --refused       products below N_MIN (< 20 total credible units) --
                     currently return INSUFFICIENT EVIDENCE outright.
    --single-source products AT or above N_MIN but with only ONE platform,
                     so f4 Cross-Platform Agreement can never compute for
                     them regardless of how much evidence they have.

    Both are real, measurable gaps -- not "more data in general". Reddit is
    the only source that can close either one without a full re-collection:
    Amazon and Flipkart are fixed snapshots (see their loaders' own
    docstrings), and YouTube has no per-product top-up path, only a full
    resweep of all 330 products.

HOW THIS RELATES TO THE OTHER TWO REDDIT ENTRY POINTS
    `python -m src.collect.reddit_opencli` sweeps the WHOLE catalogue, blind
    to which products actually need it. `src/collect/reddit_live.py`'s
    ensure_reddit_collected() runs for exactly one product, on demand, the
    first time it is viewed (CLI or dashboard). This module is a third
    caller of that SAME function -- not a second collection implementation
    -- scoped to a targeted list instead of "everything" or "whatever
    someone happens to click on".

RESUMABLE BY CONSTRUCTION
    ensure_reddit_collected's own progress file
    (data/reddit_opencli_progress.json) is what skips products already
    attempted, and a product whose SEARCH failed (a dropped browser session,
    not "found nothing") is deliberately left off that list. Confirmed live:
    a run of 93 products had the browser extension disconnect partway
    through, and a plain re-run picked up exactly the 51 that had not
    actually been searched, with nothing falsely marked done. Interrupting
    and re-running this script is always safe.

RUN IT
    python -m src.collect.reddit_backfill --refused
    python -m src.collect.reddit_backfill --single-source
    python -m src.collect.reddit_backfill --refused --single-source
    python -m src.collect.reddit_backfill --single-source --limit 10
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from typing import Optional

import demo as D
from src.collect.reddit_live import ensure_reddit_collected
from src.db.models import OpinionUnitRecord, SessionLocal
from src.trust.constants import N_MIN


def _source_sets(session) -> dict[str, set[str]]:
    """{product_id: {sources with at least one unit}}, one query."""
    rows = session.query(OpinionUnitRecord.product_id, OpinionUnitRecord.source).all()
    out: dict[str, set[str]] = defaultdict(set)
    for pid, source in rows:
        out[pid].add(source)
    return out


def select_products(
    counts: list[tuple[str, int]], sources: dict[str, set[str]],
    refused: bool, single_source: bool,
) -> list[str]:
    """
    Pure selection logic over pre-fetched data -- no session here, so this
    is testable without a live database.

    A product below N_MIN is only ever "refused", never "single-source":
    the gap that matters for it is evidence volume, not source diversity,
    and a product needing more of everything should not be silently
    reclassified as needing a second platform specifically.
    """
    out = []
    for pid, n in counts:
        is_refused = n < N_MIN
        is_single = n >= N_MIN and len(sources.get(pid, set())) == 1
        if (refused and is_refused) or (single_source and is_single):
            out.append(pid)
    return out


def backfill(refused: bool, single_source: bool, limit: Optional[int] = None) -> None:
    if not refused and not single_source:
        raise SystemExit("Nothing to do: pass --refused and/or --single-source.")

    catalogue = {p["product_id"]: p for p in D._load_catalogue()}
    session = SessionLocal()
    try:
        counts = D._product_counts(session)
        sources = _source_sets(session)
        ids = select_products(counts, sources, refused, single_source)
        if limit is not None:
            ids = ids[:limit]
        print(f"{len(ids)} product(s) to process")

        count_by_id = dict(counts)
        newly_scorable = gained_source = unchanged = errored = 0
        for i, pid in enumerate(ids, 1):
            entry = catalogue.get(pid, {})
            before = count_by_id.get(pid, 0)
            before_sources = sources.get(pid, set())
            t0 = time.time()
            try:
                n_new = ensure_reddit_collected(
                    session, pid, entry.get("canonical_title", ""), entry.get("brand"))
            except Exception as e:  # noqa: BLE001 - one product must not stop the batch
                print(f"  [{i}/{len(ids)}] {pid}  ERROR {type(e).__name__}: {e}", flush=True)
                errored += 1
                continue
            elapsed = time.time() - t0
            after = before + n_new

            if before < N_MIN <= after:
                status = "SCORABLE NOW"
                newly_scorable += 1
            elif n_new > 0 and len(before_sources) <= 1:
                status = "SECOND SOURCE GAINED"
                gained_source += 1
            elif n_new > 0:
                status = f"+{n_new} units"
            else:
                status = "unchanged"
                unchanged += 1

            print(f"  [{i}/{len(ids)}] {pid}  had {sorted(before_sources) or ['nothing']}  "
                  f"+{n_new} reddit  ({before} -> {after})  {elapsed:.0f}s  {status}",
                  flush=True)
    finally:
        session.close()

    print("\n--- summary ---")
    print(f"{len(ids)} processed: {newly_scorable} newly scorable, "
          f"{gained_source} gained a second source, "
          f"{unchanged} unchanged, {errored} errored")
    if errored:
        print(f"{errored} product(s) hit an unexpected error (not a search "
              f"failure -- those are silently retryable). Re-running this "
              f"command will retry everything not yet attempted.")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Backfill live Reddit collection for refused and/or "
                     "single-source products.")
    ap.add_argument("--refused", action="store_true",
                     help="target products below N_MIN (currently unscored)")
    ap.add_argument("--single-source", action="store_true",
                     help="target scorable products with only one source "
                          "(f4 Cross-Platform Agreement unavailable)")
    ap.add_argument("--limit", type=int,
                     help="process at most N products (most-evidence-first order)")
    args = ap.parse_args(argv)
    backfill(args.refused, args.single_source, args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
