"""
Amazon phone data for the 50 models in phone_catalogue.py -- reviews and
metadata from the Cell_Phones_and_Accessories category, which the rest of
this project has never touched (amazon_loader.py / amazon_meta.py are
pinned to Electronics).

WHY A SEPARATE MODULE RATHER THAN PARAMETERISING amazon_loader/amazon_meta
    Those two modules' resumable-download retry logic (MAX_ATTEMPTS,
    RETRY_BACKOFF_SEC, the local-file-scan strategy) is hard-won operational
    knowledge about how the Hub actually fails on this connection -- see
    amazon_meta.py's own docstring. Refactoring shared constants into
    parameters risks that working, already-relied-on code path for the sake
    of a one-time phone backfill. This module copies the same STRATEGY
    (download once, resumably; scan the local copy; retry with backoff) for
    a different category and a different selection rule, rather than a
    different code path bolted onto the existing one.

WHY META AND REVIEWS ARE BOTH DOWNLOADED-THEN-SCANNED, UNLIKE amazon_loader
    amazon_loader.py STREAMS reviews with early stopping once it has
    max_products x max_reviews_per_product -- correct for "give me the N
    most-reviewed products", where scanning stops as soon as N products are
    full. This module targets 50 SPECIFIC asins scattered arbitrarily
    through a 9.3 GB file; there is no way to stop early, so a full local
    scan is unavoidable regardless of strategy, and re-streaming from byte 0
    on every one of the connection resets this Hub is documented to produce
    would be far worse than paying for one resumable download up front.

TWO-PASS, BECAUSE THE MATCH HAS TO HAPPEN ON METADATA, NOT REVIEW TEXT
    A review's own text rarely states the phone model. Pass 1 scans
    meta_Cell_Phones_and_Accessories.jsonl (~4 GB) for TITLES matching one of
    the 50 phones (phone_catalogue.matches_phone, which also excludes
    accessory titles -- see that module for why the exclusion list is not
    optional). For each phone, the matching asin with the most ratings is
    kept as that phone's canonical product_id: one real Amazon ASIN can
    fragment into many listings (colour, storage, carrier lock), and picking
    the most-rated variant maximises the odds of clearing N_MIN=20 later.
    Pass 2 then scans Cell_Phones_and_Accessories.jsonl (~9.3 GB, reviews)
    for exactly those 50 asins.

RUN IT
    python -m src.collect.amazon_phone_loader --meta      # pass 1 only
    python -m src.collect.amazon_phone_loader --reviews    # pass 2 only
    python -m src.collect.amazon_phone_loader              # both, in order
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.collect.phone_catalogue import PHONES, matches_phone
from src.preprocess.schema import OpinionUnit

DATASET_NAME = "McAuley-Lab/Amazon-Reviews-2023"
META_FILE_IN_REPO = "raw/meta_categories/meta_Cell_Phones_and_Accessories.jsonl"
REVIEW_FILE_IN_REPO = "raw/review_categories/Cell_Phones_and_Accessories.jsonl"

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PHONE_META_CACHE = DATA_DIR / "phone_meta_cache.jsonl"     # {phone_key: product record}
PHONE_ASIN_MAP = DATA_DIR / "phone_asin_map.json"           # {phone_key: asin}, pass 1 -> pass 2
PHONE_REVIEW_CACHE = DATA_DIR / "phone_review_cache.jsonl"

MAX_REVIEWS_PER_PHONE = 300

# Same numbers amazon_meta.py arrived at for this exact failure mode -- see
# that module's docstring for the reasoning (this is not a single dropped
# packet, it is the Hub refusing connections from this IP for a while).
MAX_ATTEMPTS = 10
RETRY_BACKOFF_SEC = 120


def _phone_key(brand: str, model: str) -> str:
    return f"{brand}|{model}"


def _download(file_in_repo: str, label: str) -> Path:
    from huggingface_hub import hf_hub_download

    print(f"Downloading {file_in_repo} ({label}, resumable)...")
    path = hf_hub_download(repo_id=DATASET_NAME, filename=file_in_repo, repo_type="dataset")
    size_gb = Path(path).stat().st_size / 1e9
    print(f"  local copy: {path} ({size_gb:.2f} GB)")
    return Path(path)


def _download_with_retries(file_in_repo: str, label: str) -> Path:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return _download(file_in_repo, label)
        except Exception as exc:  # noqa: BLE001 - Hub failures are many-shaped
            if attempt == MAX_ATTEMPTS:
                raise
            wait = RETRY_BACKOFF_SEC * attempt
            print(f"  Attempt {attempt}/{MAX_ATTEMPTS} failed: "
                  f"{type(exc).__name__}: {exc}\n  Retrying in {wait}s "
                  f"(the partial download is kept and resumed).")
            time.sleep(wait)


# --------------------------------------------------------------------- pass 1

def _clean_price(raw) -> Optional[float]:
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


def _is_real_phone_listing(record: dict) -> bool:
    """
    The signal that actually separates a phone from an accessory whose title
    happens to name one. Verified against the first (title-only) pass of
    this collector, which matched "iPhone 15" to a USB charging station,
    "iPhone 14" to a camera gimbal, and two different Galaxy models to the
    SAME sim-card-tray removal tool -- all because their titles legitimately
    contain the model name ("Charging Station... for iPhone 15 Pro").

    Every one of those had a `categories` list WITHOUT the literal element
    "Cell Phones" -- e.g. [..., "Accessories", "Chargers & Power Adapters",
    "Charging Stations"]. Every genuine phone listing checked had
    ["Cell Phones & Accessories", "Cell Phones"]. This is Amazon's own
    catalogue placement, not a heuristic guess at the title's meaning, and
    it is required IN ADDITION to the title keyword match, not instead of
    it -- category alone would still let an unrelated phone model through.
    """
    return "Cell Phones" in (record.get("categories") or [])


def collect_phone_metadata(use_cache: bool = True) -> dict[str, dict]:
    """
    Pass 1: {phone_key: product record}, product_id = the best-matching real
    Amazon ASIN. Phones with no matching listing at all are simply absent --
    reported, not padded with a synthetic id (an Amazon-market gap is real
    information, matching how this project already treats a delisted asin
    with no metadata: reported as missing, not invented around).
    """
    if use_cache and PHONE_META_CACHE.exists() and PHONE_ASIN_MAP.exists():
        found = {json.loads(l)["phone_key"]: json.loads(l)
                 for l in PHONE_META_CACHE.open(encoding="utf-8") if l.strip()}
        if len(found) >= len(PHONES):
            print(f"Cache hit: {PHONE_META_CACHE.name} already covers all {len(PHONES)} phones.")
            return found
        print(f"Resuming: {len(found)}/{len(PHONES)} phones already matched.")
    else:
        found = {}

    remaining = {_phone_key(b, m): (b, m, kw, ex) for b, m, kw, ex in PHONES
                 if _phone_key(b, m) not in found}
    if not remaining:
        return found

    local = _download_with_retries(META_FILE_IN_REPO, "phone metadata, ~4GB")
    print(f"Scanning local copy for {len(remaining)} phone(s)...")

    # {phone_key: (best_rating_number, record)}
    best: dict[str, tuple[int, dict]] = {}
    scanned = 0
    with local.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            scanned += 1
            if scanned % 500_000 == 0:
                print(f"  ...scanned {scanned:,} meta records, "
                      f"{len(best)}/{len(remaining)} phones have a candidate")
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            title = (record.get("title") or "").strip()
            if not title:
                continue
            if not _is_real_phone_listing(record):
                continue
            for phone_key, (brand, model, keywords, exclude) in remaining.items():
                if not matches_phone(title, keywords, exclude):
                    continue
                rn = record.get("rating_number") or 0
                if phone_key not in best or rn > best[phone_key][0]:
                    best[phone_key] = (rn, record)

    PHONE_META_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with PHONE_META_CACHE.open("a", encoding="utf-8") as sink:
        for phone_key, (brand, model, _kw, _ex) in remaining.items():
            hit = best.get(phone_key)
            if hit is None:
                print(f"  NO MATCH: {brand} {model}")
                continue
            rn, record = hit
            asin = record.get("parent_asin")
            product = {
                "phone_key": phone_key,
                "product_id": asin,
                "canonical_title": (record.get("title") or "").strip(),
                "brand": brand,
                "category": "Smartphones",
                "price": _clean_price(record.get("price")),
                "avg_rating": record.get("average_rating"),
                "rating_number": rn,
            }
            sink.write(json.dumps(product) + "\n")
            found[phone_key] = product
            print(f"  MATCHED: {brand} {model} -> {asin} "
                  f"({product['canonical_title'][:60]}, {rn} ratings)")

    matched = sum(1 for k in found if found[k].get("product_id"))
    print(f"\n{matched}/{len(PHONES)} phones matched to a real Amazon ASIN.")
    return found


# --------------------------------------------------------------------- pass 2

def _hash_author(user_id: str) -> str:
    import hashlib
    return hashlib.sha256(user_id.encode("utf-8")).hexdigest()


def _to_opinion_unit(record: dict) -> OpinionUnit:
    ts_ms = record.get("timestamp")
    timestamp = (datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
                 if ts_ms is not None else datetime.now(tz=timezone.utc))
    text = (record.get("title") or "").strip()
    body = (record.get("text") or "").strip()
    if body:
        text = f"{text}\n{body}".strip() if text else body
    product_id = record.get("parent_asin") or record.get("asin")
    return OpinionUnit(
        text=text, source="amazon", timestamp=timestamp,
        author_hash=_hash_author(record.get("user_id", "")),
        rating=float(record["rating"]) if record.get("rating") is not None else None,
        product_id=product_id,
        source_url=f"https://www.amazon.com/dp/{product_id}" if product_id else None,
        verified_purchase=record.get("verified_purchase"),
        helpful_vote=record.get("helpful_vote"),
    )


def collect_phone_reviews(use_cache: bool = True) -> list[OpinionUnit]:
    """Pass 2: reviews for exactly the asins pass 1 matched."""
    if not PHONE_META_CACHE.exists():
        raise SystemExit("No phone metadata cache -- run --meta first "
                          "(collect_phone_metadata must produce the target asins).")
    meta = [json.loads(l) for l in PHONE_META_CACHE.open(encoding="utf-8") if l.strip()]
    targets = {m["product_id"] for m in meta if m.get("product_id")}
    if not targets:
        raise SystemExit("Phone metadata cache has no matched asins to collect reviews for.")

    per_product: dict[str, int] = {a: 0 for a in targets}
    units: list[OpinionUnit] = []
    if use_cache and PHONE_REVIEW_CACHE.exists():
        for line in PHONE_REVIEW_CACHE.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d["product_id"] in targets:
                units.append(OpinionUnit(
                    text=d["text"], source="amazon",
                    timestamp=datetime.fromisoformat(d["timestamp"]),
                    author_hash=d["author_hash"], rating=d["rating"],
                    product_id=d["product_id"], source_url=d.get("source_url"),
                    verified_purchase=d.get("verified_purchase"),
                    helpful_vote=d.get("helpful_vote"),
                ))
                per_product[d["product_id"]] = per_product.get(d["product_id"], 0) + 1
        if all(c >= MAX_REVIEWS_PER_PHONE for c in per_product.values()):
            print(f"Cache hit: {PHONE_REVIEW_CACHE.name} already covers all {len(targets)} phones.")
            return units
        print(f"Resuming: {len(units)} reviews cached across "
              f"{sum(1 for c in per_product.values() if c > 0)}/{len(targets)} phones.")

    local = _download_with_retries(REVIEW_FILE_IN_REPO, "phone reviews, ~9.3GB")
    print(f"Scanning local copy for reviews of {len(targets)} phone(s)...")

    scanned = 0
    with local.open(encoding="utf-8") as fh, PHONE_REVIEW_CACHE.open("a", encoding="utf-8") as sink:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            scanned += 1
            if scanned % 1_000_000 == 0:
                done = sum(1 for c in per_product.values() if c >= MAX_REVIEWS_PER_PHONE)
                print(f"  ...scanned {scanned:,} reviews, {len(units):,} kept, "
                      f"{done}/{len(targets)} phones at cap")
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            asin = record.get("parent_asin") or record.get("asin")
            if asin not in targets or per_product.get(asin, 0) >= MAX_REVIEWS_PER_PHONE:
                continue
            unit = _to_opinion_unit(record)
            units.append(unit)
            per_product[asin] += 1
            sink.write(json.dumps({
                "text": unit.text, "timestamp": unit.timestamp.isoformat(),
                "author_hash": unit.author_hash, "rating": unit.rating,
                "product_id": unit.product_id, "source_url": unit.source_url,
                "verified_purchase": unit.verified_purchase,
                "helpful_vote": unit.helpful_vote,
            }) + "\n")

    print(f"\nDone. {len(units)} reviews across {sum(1 for c in per_product.values() if c)} "
          f"of {len(targets)} phones.")
    for a, c in sorted(per_product.items(), key=lambda kv: -kv[1]):
        print(f"  {a}  {c}")
    return units


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Amazon phone data for phone_catalogue.py")
    ap.add_argument("--meta", action="store_true", help="pass 1 only: match phones to asins")
    ap.add_argument("--reviews", action="store_true", help="pass 2 only: collect reviews")
    args = ap.parse_args(argv)
    do_meta = args.meta or not (args.meta or args.reviews)
    do_reviews = args.reviews or not (args.meta or args.reviews)
    if do_meta:
        collect_phone_metadata()
    if do_reviews:
        collect_phone_reviews()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
