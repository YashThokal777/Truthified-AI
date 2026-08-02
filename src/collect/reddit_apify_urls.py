"""
Download the already-collected Apify datasets for the hand-picked Reddit threads.

WHY THIS FILE EXISTS
    `reddit_apify.py` collects by *search term* -- it asks Reddit's search for
    "Sony WH-1000XM5" and takes whatever comes back. That works, but recall is
    Reddit's and the tail of a search is padded with loosely-related hits.

    This module is the other half: the threads were chosen **by hand**, one or
    more per product, and scraped directly by URL. Two consequences worth being
    explicit about:

      * Relevance is much higher. Every record comes from a thread a human
        picked as being about that product.
      * **Attribution is exact, not guessed.** `reddit_apify.term_for()` exists
        because batched search runs lose track of which query produced a record;
        that whole problem disappears here. A post carries its own id, a comment
        carries `postId`, and `link_attribution.json` maps post id -> product.
        Nothing is inferred from text. See `attribute()`.

    Selection bias is the trade: a hand-picked "is X worth it?" thread is not a
    random sample of discussion about X, and these threads skew toward
    verdict-shaped posts. Say so in the methodology rather than presenting this
    as a census. It is a curated corpus and that is a legitimate thing to have,
    as long as it is labelled as one.

THE SCRAPE IS ALREADY DONE AND ALREADY PAID FOR
    The dataset ids in `DATASET_IDS` are finished Apify runs. This script only
    *downloads* them, so re-running it costs nothing -- Apify bills the run,
    not the read. If a dataset has been garbage-collected by Apify's retention
    policy the download will 404 and the script says which one, rather than
    silently producing a short corpus.

INCREMENTAL RUNS
    Every dataset id this script has ever successfully downloaded is recorded
    in `PROCESSED_LOG` (one id per line). On each run, any id in `DATASET_IDS`
    that is already in that log is skipped -- so adding a new dataset id to
    the list and rerunning the script picks up only the new batch instead of
    re-appending everything already in `reddit_apify_raw.jsonl`. This matters
    because the old in-memory `seen` dedup set does not persist across runs;
    without this log, a second run of the same ten original ids would have
    silently doubled the first 5,241 records. Use `--force` to ignore the log
    (re-download everything) if a raw file ever needs to be rebuilt.

PROVENANCE -- unchanged from the rest of this corpus
    Third-party scraper, not Reddit's official API. Every record written carries
    `collection_method: "third_party_scraper"` and, additionally,
    `collection_mode: "hand_picked_thread"` so this half stays separable from
    the search-collected half in any later analysis.

RUN
    python -m src.collect.reddit_apify_urls              # download + normalise
    python -m src.collect.reddit_apify_urls --dry-run    # check token/ids only
    python -m src.intelligence.reddit_product_intel      # then analyse

    Needs APIFY_TOKEN in .env (already there if you ran the other collector).
    Output appends to the same `reddit_apify_raw.jsonl` the analyser reads, so
    the two collection modes end up in one corpus on purpose.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Iterator, Optional

import requests

from src.collect.reddit_apify import (
    API_BASE,
    OUT_DIR,
    RAW_CACHE,
    ApifyError,
    _token,
    normalise,
)

# Finished runs from 2026-08-01. Order is the order they were launched; it has
# no meaning beyond making a partial failure easier to talk about.
#
# To add a new batch: run the scrape, append the new dataset id here with a
# comment saying what it covers, and rerun this script. PROCESSED_LOG makes
# that safe -- see INCREMENTAL RUNS above.
DATASET_IDS: list[str] = [
    "WahrAr4Lz6wL4dR2i",   # Apple, Samsung, early Google
    "b0uBSnrUiGMJMFqA3",   # Google, OnePlus, Nothing, early Xiaomi
    "ZDoONB5YNg7uyqY1j",   # Xiaomi, POCO, Realme, Motorola
    "DyIapHwUW8jg3bHZ7",   # Oppo, Vivo, Honor, Huawei, Asus
    "ri9fqIjkqLTPe4Edg",   # Asus, Lenovo, Dell
    "Hn6nmmpIcm5agA1X8",   # HP, Acer, MSI, Gigabyte, Razer, Logitech
    "UtSCt3fZgxTSqrwQg",   # Logitech, Corsair, cameras, kitchen, vacuums
    "QLngPdNqPK97wjSLq",   # appliances, TVs, storage, CPUs/GPUs, consoles
    "tyhioGfAaRhSC9L9K",   # consoles, drones, cameras, routers, cases, audio
    "lWNv11lJKmishQCul",   # Sony, peripherals tail
    # -- 2026-08 batch 2: Indian budget/regional brands + fitness wearables --
    # (Lava, Infinix, Tecno, itel, Honor Magic extra, Micromax, boAt, Noise,
    # Boult, Mivi, Wings, Crossbeats, pTron, Portronics, Skullcandy, JBL
    # Quantum, Sennheiser, Amazfit, Suunto, Polar, COROS, Whoop, Oura -- 39
    # threads). Add the dataset id here once that run finishes; blocked as of
    # 2026-08-01 on an Apify monthly usage hard limit, so there is nothing to
    # add yet.
]

ATTRIBUTION = OUT_DIR.parent / "reddit_apify_direct" / "link_attribution.json"
PROCESSED_LOG = OUT_DIR.parent / "reddit_apify_direct" / "processed_datasets.txt"

PAGE = 1000


def _load_processed(path: Path = PROCESSED_LOG) -> set[str]:
    if not path.exists():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def _mark_processed(dataset_id: str, path: Path = PROCESSED_LOG) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(dataset_id + "\n")


def load_attribution(path: Path = ATTRIBUTION) -> tuple[dict[str, list[str]], dict[str, dict]]:
    """post id -> [product terms], and term -> {brand, category}."""
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}.\n"
            "It is written alongside this module and maps Reddit post ids to "
            "product terms. Without it every record would be unattributable."
        )
    blob = json.loads(path.read_text(encoding="utf-8"))
    return blob["pid_to_terms"], blob["term_meta"]


def attribute(record: dict, pid_to_terms: dict[str, list[str]]) -> list[str]:
    """
    Which product(s) this record belongs to.

    A post is keyed by its own id; a comment by the post it hangs off. Both are
    looked up in a table built from the URLs that were actually submitted to the
    scraper, so this is a lookup, not a guess -- contrast `reddit_apify.term_for`,
    which has to guess and gets it wrong often enough to carry a warning.

    Returns a list because one thread was supplied for two products (a general
    "are Redmi phones good?" thread covers both `Xiaomi Redmi` and
    `Xiaomi Redmi Note`). Such a record is emitted once per product and is
    therefore double-counted in corpus totals; `shared_thread` marks it so that
    is visible rather than buried.
    """
    kind = record.get("type")
    if kind == "post":
        pid = record.get("id")
    elif kind == "comment":
        pid = record.get("postId")
    else:
        return []
    return pid_to_terms.get(pid or "", [])


def iter_dataset(dataset_id: str, session: requests.Session) -> Iterator[dict]:
    """Page a dataset. Raises ApifyError with the id on failure, not a bare 404."""
    offset = 0
    while True:
        resp = session.get(
            f"{API_BASE}/datasets/{dataset_id}/items",
            params={"token": _token(), "offset": offset, "limit": PAGE, "clean": "true"},
            timeout=180,
        )
        if resp.status_code == 404:
            raise ApifyError(
                f"dataset {dataset_id} not found (404). Apify retention may have "
                f"expired it; that batch of threads would need re-scraping."
            )
        if resp.status_code >= 300:
            raise ApifyError(f"dataset {dataset_id}: HTTP {resp.status_code} {resp.text[:200]}")
        batch = resp.json()
        if not batch:
            return
        yield from batch
        offset += len(batch)
        if len(batch) < PAGE:
            return


def collect(dry_run: bool = False, out: Path = RAW_CACHE, force: bool = False) -> int:
    pid_to_terms, term_meta = load_attribution()
    expected_terms = set(term_meta)
    print(f"{len(pid_to_terms)} threads -> {len(expected_terms)} products")

    try:
        _token()
    except ApifyError as e:
        print(f"\n{e}", file=sys.stderr)
        return 1

    processed = set() if force else _load_processed()
    todo = [ds for ds in DATASET_IDS if ds not in processed]
    already = len(DATASET_IDS) - len(todo)

    if dry_run:
        print(f"{len(DATASET_IDS)} datasets total, {already} already downloaded, "
              f"{len(todo)} to fetch. Token found. Nothing written.")
        return 0

    if not todo:
        print("Nothing new -- every dataset id in DATASET_IDS is already in "
              f"{PROCESSED_LOG.name}. Add a new id there (or pass --force) to "
              "re-fetch.")
        return 0

    session = requests.Session()
    out.parent.mkdir(parents=True, exist_ok=True)

    seen: set[tuple[str, str]] = set()      # (record id, term) -- dedupe, keep both sides of a shared thread
    per_term = Counter()
    posts = comments = skipped = unattributed = 0
    failed: list[str] = []

    with out.open("a", encoding="utf-8") as sink:
        for n, ds in enumerate(todo, 1):
            print(f"  [{n}/{len(todo)}] {ds} …", end="", flush=True)
            got = 0
            try:
                for raw in iter_dataset(ds, session):
                    terms = attribute(raw, pid_to_terms)
                    if not terms:
                        unattributed += 1
                        continue
                    for term in terms:
                        key = (str(raw.get("id")), term)
                        if key in seen:
                            continue
                        seen.add(key)
                        rec = normalise(raw, term)
                        if rec is None:
                            skipped += 1          # deleted author, bot, too short
                            continue
                        rec["collection_mode"] = "hand_picked_thread"
                        if len(terms) > 1:
                            rec["shared_thread"] = True
                        sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        per_term[term] += 1
                        if rec["kind"] == "post":
                            posts += 1
                        else:
                            comments += 1
                        got += 1
            except ApifyError as e:
                print(f" FAILED\n      {e}")
                failed.append(ds)
                continue
            print(f" {got} records")
            _mark_processed(ds)

    print(f"\n{posts} posts, {comments} comments written this run -> {out}")
    print(f"{len(per_term)}/{len(expected_terms)} products got at least one record in this run")
    if skipped:
        print(f"{skipped} records dropped by the noise/deleted-author filter")
    if unattributed:
        # Reddit sometimes returns a record from a thread we did not ask for
        # (crossposts, redirects). Counting them is more honest than filing them
        # under a product they may not be about.
        print(f"{unattributed} records could not be attributed to a submitted "
              f"thread and were dropped")

    # "Missing" has to be checked against every term ever written to `out`, not
    # just this run's `per_term` -- otherwise an incremental run (one new
    # dataset id, most already processed) would wrongly report every
    # previously-collected product as missing, since this run never touched
    # them. `out` is append-only, so a full scan is the authoritative record.
    have_terms: set[str] = set()
    if out.exists():
        with out.open(encoding="utf-8") as f:
            for line in f:
                try:
                    have_terms.add(json.loads(line)["search_term"])
                except (json.JSONDecodeError, KeyError):
                    continue
    missing = sorted(expected_terms - have_terms)
    if missing:
        print(f"\n{len(missing)} products have no record in {out.name} at all "
              f"(thread deleted, private, all comments filtered, or not yet scraped):")
        for m in missing:
            print(f"    - {m}")
    if failed:
        print(f"\n{len(failed)} datasets failed: {', '.join(failed)}")
        return 1

    print("\nNext: python -m src.intelligence.reddit_product_intel")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    ap.add_argument("--dry-run", action="store_true",
                    help="verify token and attribution table, download nothing")
    ap.add_argument("--out", type=Path, default=RAW_CACHE)
    ap.add_argument("--force", action="store_true",
                    help="ignore processed_datasets.txt and re-download every id in "
                         "DATASET_IDS (will duplicate records unless the raw file "
                         "is cleared first)")
    args = ap.parse_args(argv)
    try:
        return collect(dry_run=args.dry_run, out=args.out, force=args.force)
    except (ApifyError, FileNotFoundError) as e:
        print(f"\n{e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
