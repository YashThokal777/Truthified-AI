"""
Collects Amazon product metadata (raw_meta_Electronics) for the products already
in the review cache.

Why this is required, not a nice-to-have:

  1. IDENTITY RESOLUTION. Reddit and YouTube refer to products by NAME ("Sony
     WH-1000XM5"), never by parent_asin. Without titles there is nothing to
     match against, so the second and third sources can never be attached to a
     product -- which means f4, the project's headline factor, can never be
     computed on real data.

  2. BASELINE B1 for E6. `average_rating` is the "just show the star rating"
     baseline the Trust Score must be shown to beat. Without it, the central
     comparison in the evaluation cannot be run.

  3. The dashboard needs titles, brands and prices to display anything.

Streams and filters rather than downloading: only metadata for parent_asins
already present in the review cache is kept.

Run:  python -m src.collect.amazon_meta
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable, Optional

DATASET_NAME = "McAuley-Lab/Amazon-Reviews-2023"
DATASET_CONFIG = "raw_meta_Electronics"

# `raw_meta_Electronics` is not sharded parquet -- it is ONE 5.25 GB .jsonl file.
# That detail decides the whole strategy here. `datasets` streaming reads it as a
# single HTTP response, so when the Hub resets the connection (which it does
# repeatedly on a domestic link) the read cannot resume: the next attempt starts
# again at byte 0, and `datasets` then misreports the failure as a local
# FileNotFoundError for 'raw/meta_categories/meta_Electronics.jsonl'.
#
# The Hub serves this file with `accept-ranges: bytes`, so a plain resumable
# download does not have that problem. Download once (resuming across resets),
# then scan the local copy at disk speed -- and every later re-scan is free.
# Streaming is kept as a fallback for environments where the disk is the
# constraint rather than the network.
META_FILE_IN_REPO = "raw/meta_categories/meta_Electronics.jsonl"

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
REVIEW_CACHE = DATA_DIR / "raw_cache.jsonl"
META_CACHE = DATA_DIR / "meta_cache.jsonl"

# Streaming the whole 1.6M-product config to find a few hundred asins is slow.
# Stop once every wanted asin is found or this many records have been scanned.
MAX_SCAN = 2_000_000

# The HuggingFace Hub drops streaming connections mid-scan often enough that a
# 30-minute run failing at record 1.5M is a routine outcome, not an edge case.
# Two defences, both necessary:
#   * every hit is flushed to META_CACHE the moment it is found, so a crash
#     costs scan time but never costs results;
#   * the scan is retried, and on each retry the already-found asins are
#     dropped from the target set, so progress is strictly monotonic.
# Streaming datasets cannot seek, so a retry does re-scan from record 0 --
# `.skip()` still pulls and discards every row, so it buys nothing.
# Backoff is deliberately in minutes, not seconds. The failure that actually
# happens is not a single dropped packet -- it is huggingface.co refusing every
# connection from this IP for a while after a burst of aborted range requests
# (ConnectionReset on all endpoints, including ones that answered a minute
# earlier, while other hosts stay reachable). That clears on its own timescale,
# and retrying every 20s neither helps nor is polite. 10 attempts at 2-minute
# increments waits about 90 minutes in total before giving up.
MAX_ATTEMPTS = 10
RETRY_BACKOFF_SEC = 120


def wanted_asins(review_cache: Path = REVIEW_CACHE) -> set[str]:
    """parent_asins present in the review cache -- the only ones worth keeping."""
    if not review_cache.exists():
        raise FileNotFoundError(
            f"No review cache at {review_cache}. "
            "Run `python -m src.collect.amazon_loader` first: metadata is "
            "filtered against the products you actually collected."
        )
    asins = set()
    for line in review_cache.open(encoding="utf-8"):
        line = line.strip()
        if line:
            pid = json.loads(line).get("product_id")
            if pid:
                asins.add(pid)
    return asins


def _clean_price(raw) -> Optional[float]:
    """
    Price arrives as a string, sometimes 'None', sometimes '$29.99', sometimes
    a range like '$19.99 - $24.99'. Parse defensively and give up quietly.
    """
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    text = str(raw).strip()
    if not text or text.lower() == "none":
        return None
    text = text.split("-")[0].strip().lstrip("$").replace(",", "")
    try:
        return float(text)
    except ValueError:
        return None


def _to_product(record: dict) -> dict:
    """Normalise one raw metadata record into the `products` table shape."""
    categories = record.get("categories") or []
    return {
        "product_id": record.get("parent_asin"),
        "canonical_title": (record.get("title") or "").strip(),
        "brand": (record.get("store") or None),  # `store` is the brand field here
        "category": categories[-1] if categories else record.get("main_category"),
        "price": _clean_price(record.get("price")),
        "avg_rating": record.get("average_rating"),
        "rating_number": record.get("rating_number"),
        # `features` and `description` are the richest text for embedding-based
        # identity resolution -- a title alone is often ambiguous across variants.
        "features": record.get("features") or [],
        "description": record.get("description") or [],
    }


def load_from_cache(path: Path = META_CACHE) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def download_metadata_file() -> Path:
    """
    Fetch the metadata .jsonl to the local HuggingFace cache, resuming a partial
    download rather than restarting it. Returns the local path.
    """
    from huggingface_hub import hf_hub_download

    print(f"Downloading {META_FILE_IN_REPO} (~5.2 GB, resumable)...")
    print("  One-off cost. Interrupted downloads resume from where they stopped,")
    print("  and every later re-scan reads the local copy instead of the network.")
    path = hf_hub_download(
        repo_id=DATASET_NAME,
        filename=META_FILE_IN_REPO,
        repo_type="dataset",
    )
    size_gb = Path(path).stat().st_size / 1e9
    print(f"  local copy: {path} ({size_gb:.2f} GB)")
    return Path(path)


def _scan_local_file(path: Path, targets: set[str], sink,
                     found: dict[str, dict], max_scan: int) -> None:
    """Scan the downloaded .jsonl. Same contract as _scan_once, no network."""
    scanned = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            scanned += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            asin = record.get("parent_asin")
            if asin in targets and asin not in found:
                product = _to_product(record)
                found[asin] = product
                sink.write(json.dumps(product) + "\n")
                sink.flush()
                print(f"  [{len(found)}/{len(targets)}] {product['canonical_title'][:58]}")
                if len(found) == len(targets):
                    return
            if scanned >= max_scan:
                print(f"  Stopped after scanning {scanned:,} records.")
                return
            if scanned % 200_000 == 0:
                print(f"  ...scanned {scanned:,}, found {len(found)}/{len(targets)}")


def _scan_once(targets: set[str], sink, found: dict[str, dict], max_scan: int) -> None:
    """
    One streaming pass. Appends each hit to `sink` (an open, line-buffered file)
    the instant it is found, so an exception mid-pass leaves the results on disk.
    Mutates `found` in place for the same reason -- the caller needs to know what
    survived a failed attempt.
    """
    from datasets import load_dataset  # lazy: heavy import, only needed here

    print(f"Streaming '{DATASET_CONFIG}' from {DATASET_NAME}...")
    stream = load_dataset(DATASET_NAME, DATASET_CONFIG, split="full",
                          streaming=True, trust_remote_code=True)

    scanned = 0
    for record in stream:
        scanned += 1
        asin = record.get("parent_asin")
        if asin in targets and asin not in found:
            product = _to_product(record)
            found[asin] = product
            sink.write(json.dumps(product) + "\n")
            sink.flush()  # checkpoint: survive a hard kill, not just an exception
            print(f"  [{len(found)}/{len(targets)}] {product['canonical_title'][:58]}")
            if len(found) == len(targets):
                return
        if scanned >= max_scan:
            print(f"  Stopped after scanning {scanned:,} records.")
            return
        if scanned % 200_000 == 0:
            print(f"  ...scanned {scanned:,}, found {len(found)}/{len(targets)}")


def collect_product_metadata(
    asins: Optional[Iterable[str]] = None,
    use_cache: bool = True,
    max_scan: int = MAX_SCAN,
    max_attempts: int = MAX_ATTEMPTS,
    download: bool = True,
) -> list[dict]:
    targets = set(asins) if asins is not None else wanted_asins()
    print(f"Looking for metadata on {len(targets)} products.")

    # Anything already on disk counts as done -- this is both the cache-hit path
    # and the resume-after-crash path. They are the same operation.
    found: dict[str, dict] = {}
    if use_cache and META_CACHE.exists():
        for p in load_from_cache():
            if p.get("product_id") in targets:
                found[p["product_id"]] = p
        if targets <= set(found):
            print(f"Cache hit: {META_CACHE.name} already covers all of them.")
            return list(found.values())
        if found:
            print(f"Resuming: {len(found)}/{len(targets)} already cached, "
                  f"scanning for the remaining {len(targets) - len(found)}.")

    META_CACHE.parent.mkdir(parents=True, exist_ok=True)
    # Append, never truncate: the file IS the checkpoint.
    with META_CACHE.open("a", encoding="utf-8") as sink:
        for attempt in range(1, max_attempts + 1):
            before = len(found)
            try:
                if download:
                    local = download_metadata_file()
                    print(f"Scanning local copy for {len(targets) - len(found)} products...")
                    _scan_local_file(local, targets, sink, found, max_scan)
                else:
                    _scan_once(targets, sink, found, max_scan)
                break
            except Exception as exc:  # noqa: BLE001 -- Hub failures are many-shaped
                gained = len(found) - before
                print(f"\n  Attempt {attempt}/{max_attempts} failed after "
                      f"{gained} new product(s): {type(exc).__name__}: {exc}")
                if len(found) == len(targets):
                    break
                if attempt == max_attempts:
                    print(f"  Giving up after {max_attempts} attempts. "
                          f"{len(found)}/{len(targets)} collected and saved -- "
                          f"re-run to continue from here.")
                    break
                wait = RETRY_BACKOFF_SEC * attempt
                print(f"  Retrying in {wait}s (already-found products are kept).")
                time.sleep(wait)

    products = list(found.values())
    missing = targets - set(found)
    if missing:
        print(f"\n  {len(missing)} product(s) had no metadata record. This is normal:")
        print("  delisted items keep their reviews but lose their catalogue entry.")
        print("  They can still be scored; they just cannot be name-matched to")
        print("  Reddit or YouTube mentions.")

    print(f"\n{len(products)} products in {META_CACHE.name}")
    return products


def summarise(products: list[dict]) -> None:
    if not products:
        print("No metadata collected.")
        return
    titled = sum(1 for p in products if p["canonical_title"])
    branded = sum(1 for p in products if p["brand"])
    priced = sum(1 for p in products if p["price"] is not None)
    rated = sum(1 for p in products if p["avg_rating"] is not None)
    print("\n--- Metadata summary ---")
    print(f"  products      {len(products)}")
    print(f"  with title    {titled}  <- required for identity resolution")
    print(f"  with brand    {branded}")
    print(f"  with price    {priced}")
    print(f"  with rating   {rated}  <- baseline B1 for E6")
    if rated:
        avg = sum(p["avg_rating"] for p in products if p["avg_rating"]) / rated
        print(f"  mean rating   {avg:.2f}")
        print("\n  Note how compressed that is -- almost every product sits")
        print("  between 3.9 and 4.6 stars. That compression is precisely why")
        print("  the star rating is a weak trust signal, and the argument this")
        print("  project is built on.")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Collect Amazon product metadata")
    ap.add_argument("--stream", action="store_true",
                    help="stream from the Hub instead of downloading the .jsonl "
                         "first (saves ~5.2 GB of disk, but cannot resume a "
                         "dropped connection -- see the note at the top)")
    args = ap.parse_args()
    summarise(collect_product_metadata(download=not args.stream))
