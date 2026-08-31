"""
Pulls a small subset of the Amazon Reviews 2023 dataset (McAuley-Lab) from
HuggingFace and normalizes it into OpinionUnit records.

Category: Electronics
Dataset config: raw_review_Electronics (streamed, split="full")

We stream instead of downloading the full ~44M-review category, and stop
early once we've collected MAX_PRODUCTS distinct products with up to
MAX_REVIEWS_PER_PRODUCT reviews each.
"""

import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from src.preprocess.schema import OpinionUnit

# NOTE: `datasets` is imported lazily inside collect_amazon_reviews() rather than
# here. It pulls in pyarrow and torch, which makes importing this module slow and
# makes the normalisation helpers untestable without the full ML stack. Only the
# streaming path actually needs it.

DATASET_NAME = "McAuley-Lab/Amazon-Reviews-2023"
DATASET_CONFIG = "raw_review_Electronics"

# Corpus size.
#
# The 20% milestone used 50 products x 20 reviews. That is a demo, not a corpus:
# 20 reviews per product is at/below N_MIN = 20, so after the credible-subset
# filter EVERY product would return "Insufficient Evidence". These caps produce
# the ~45k-unit, 300-product corpus that E5/E6 and weight fitting need.
MAX_PRODUCTS = 300
MAX_REVIEWS_PER_PRODUCT = 300

# Products with fewer than this many reviews cannot be scored, so collecting
# them only wastes streaming time. Set to 0 to keep them (useful for testing
# the refusal path).
MIN_REVIEWS_PER_PRODUCT = 40

CACHE_PATH = Path(__file__).resolve().parents[2] / "data" / "raw_cache.jsonl"


def _hash_author(user_id: str) -> str:
    return hashlib.sha256(user_id.encode("utf-8")).hexdigest()


def _to_opinion_unit(record: dict) -> OpinionUnit:
    # Amazon Reviews 2023 gives `timestamp` in Unix MILLISECONDS. Reddit gives
    # seconds and YouTube gives ISO 8601 strings, so normalising here -- in the
    # collector -- is mandatory. See src/preprocess/schema.py TIMESTAMP RULE.
    ts_ms = record.get("timestamp")
    timestamp = (
        datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
        if ts_ms is not None
        else datetime.now(tz=timezone.utc)
    )
    text = (record.get("title") or "").strip()
    body = (record.get("text") or "").strip()
    if body:
        text = f"{text}\n{body}".strip() if text else body

    product_id = record.get("parent_asin") or record.get("asin")
    return OpinionUnit(
        text=text,
        source="amazon",
        timestamp=timestamp,
        author_hash=_hash_author(record.get("user_id", "")),
        rating=float(record["rating"]) if record.get("rating") is not None else None,
        product_id=product_id,
        source_url=f"https://www.amazon.com/dp/{product_id}" if product_id else None,
        # Credibility (f2) and fake-detection features. Note the field is
        # `helpful_vote`, singular, in this dataset.
        verified_purchase=record.get("verified_purchase"),
        helpful_vote=record.get("helpful_vote"),
    )


def _opinion_unit_to_cache_dict(unit: OpinionUnit) -> dict:
    return {
        "text": unit.text,
        "source": unit.source,
        "timestamp": unit.timestamp.isoformat(),
        "author_hash": unit.author_hash,
        "rating": unit.rating,
        "product_id": unit.product_id,
        "source_url": unit.source_url,
        "verified_purchase": unit.verified_purchase,
        "helpful_vote": unit.helpful_vote,
    }


def opinion_unit_from_cache_dict(d: dict) -> OpinionUnit:
    """
    Rebuild an OpinionUnit from any collector's cache row.

    Despite living in amazon_loader this is the SHARED reader -- score_corpus,
    diagnose_f4 and the eval tools all call it for every source.

    A NULL TIMESTAMP IS LEGAL and must not raise. OpinionUnit.timestamp is
    Optional and Flipkart has no dates at all, so `datetime.fromisoformat(None)`
    raised TypeError on the first Flipkart row -- which crashed
    `python -m src.eval.score_corpus`, the corpus-wide scoring entry point,
    from the day Flipkart landed (2026-07-30) until 2026-08-02. It failed after
    printing its header, so it looked like it had started work.

    Third instance of one root cause: db.load.row_id called .isoformat() on the
    same Optional field, and placeholder_fabrication_probability did too. Any
    new reader of `timestamp` needs the same guard.
    """
    ts = d.get("timestamp")
    if isinstance(ts, str):
        ts = datetime.fromisoformat(ts)
    elif not isinstance(ts, datetime):
        ts = None
    # .get() on the new fields so an older cache file still loads.
    return OpinionUnit(
        text=d["text"],
        source=d["source"],
        timestamp=ts,
        author_hash=d["author_hash"],
        rating=d["rating"],
        product_id=d["product_id"],
        source_url=d.get("source_url"),
        verified_purchase=d.get("verified_purchase"),
        helpful_vote=d.get("helpful_vote"),
        # `like_count` was collected, persisted and READ BY NOBODY. The YouTube
        # collector writes it (youtube_loader:592) and its own reader maps it
        # (youtube_loader:335), but THIS is the shared reader -- score_corpus,
        # diagnose_f4 and every eval tool go through here -- and it dropped the
        # field on the floor. credibility._youtube_signals then found no signal
        # for any YouTube unit, returned [], and every YouTube author scored
        # exactly CRED_PRIOR.
        #
        # Consequences, both of which looked like properties of the data:
        #   - f2 was a constant 0.5 for every YouTube unit, which the module
        #     docstring rationalised as "correct behaviour -- we do not know".
        #     We did know: like_count 910 and 295 sit in the cache.
        #   - YouTube-only products had ZERO-WIDTH confidence intervals. With
        #     f2, f3 and f6 all constant under resampling and f4/f5 pinned,
        #     nothing varied, so the bootstrap returned the point estimate
        #     twice. All 13 affected products were the India demo set.
        like_count=d.get("like_count"),
        # Transcript-only fields. Read here, in the SHARED reader, for exactly
        # the reason the like_count note above documents: a field written by a
        # collector but dropped by this function is silently absent from every
        # eval tool, and the resulting flatness reads as a property of the data
        # rather than a bug. sentiment_label/scores are carried too because
        # transcript units are scored per-passage at build time (see
        # transcript_evidence.py on the 512-token truncation that forces it),
        # and re-scoring the concatenated text here would undo that.
        sentiment_label=d.get("sentiment_label"),
        sentiment_scores=d.get("sentiment_scores"),
        video_sponsored=d.get("video_sponsored"),
        transcript_passages=d.get("transcript_passages"),
        transcript_dropped=d.get("transcript_dropped"),
        sponsorship_disclosure=d.get("sponsorship_disclosure"),
    )


def load_from_cache() -> list[OpinionUnit]:
    if not CACHE_PATH.exists():
        return []
    units = []
    with open(CACHE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                units.append(opinion_unit_from_cache_dict(json.loads(line)))
    return units


CHECKPOINT_EVERY = 500  # units; keeps an interrupted run from losing all progress


def _write_cache(units: list[OpinionUnit]) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = CACHE_PATH.with_suffix(".jsonl.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        for unit in units:
            f.write(json.dumps(_opinion_unit_to_cache_dict(unit)) + "\n")
    tmp_path.replace(CACHE_PATH)


def collect_amazon_reviews(
    max_products: int = MAX_PRODUCTS,
    max_reviews_per_product: int = MAX_REVIEWS_PER_PRODUCT,
    use_cache: bool = True,
) -> list[OpinionUnit]:
    units: list[OpinionUnit] = []
    reviews_per_product: dict[str, int] = defaultdict(int)
    # (product_id, author_hash, timestamp) of every unit already collected. Streaming
    # has no resume offset, so a resumed run re-walks the dataset from the start --
    # this is what stops it from re-appending reviews the checkpoint already has.
    seen: set[tuple[str, str, str]] = set()

    if use_cache and CACHE_PATH.exists():
        units = load_from_cache()
        for unit in units:
            reviews_per_product[unit.product_id] += 1
            seen.add((unit.product_id, unit.author_hash, unit.timestamp.isoformat()))
        if len(reviews_per_product) >= max_products and all(
            c >= max_reviews_per_product for c in reviews_per_product.values()
        ):
            print(f"Loaded {len(units)} reviews from cache ({CACHE_PATH}), already at target.")
            return units
        if units:
            print(f"Resuming from cache: {len(units)} reviews across "
                  f"{len(reviews_per_product)} products already collected.")

    from datasets import load_dataset  # lazy: see the note at the top of the module

    print(f"Streaming '{DATASET_CONFIG}' from {DATASET_NAME} (no local download of the full category)...")
    dataset = load_dataset(
        DATASET_NAME,
        DATASET_CONFIG,
        split="full",
        streaming=True,
        trust_remote_code=True,
    )

    total_target = max_products * max_reviews_per_product
    last_checkpoint = len(units)

    for record in dataset:
        product_id = record.get("parent_asin") or record.get("asin")
        if not product_id:
            continue

        current_count = reviews_per_product.get(product_id, 0)
        if current_count >= max_reviews_per_product:
            continue

        if current_count == 0 and len(reviews_per_product) >= max_products:
            continue

        unit = _to_opinion_unit(record)
        key = (product_id, unit.author_hash, unit.timestamp.isoformat())
        if key in seen:
            continue

        units.append(unit)
        seen.add(key)
        reviews_per_product[product_id] = current_count + 1

        if len(units) % 20 == 0 or len(units) == total_target:
            print(f"Loaded {len(units)}/{total_target} reviews "
                  f"({len(reviews_per_product)}/{max_products} products)...")

        if len(units) - last_checkpoint >= CHECKPOINT_EVERY:
            _write_cache(units)
            last_checkpoint = len(units)

        if len(reviews_per_product) >= max_products and all(
            c >= max_reviews_per_product for c in reviews_per_product.values()
        ):
            break

    _write_cache(units)

    print(f"Done. Collected {len(units)} reviews across {len(reviews_per_product)} products.")
    print(f"Cached to {CACHE_PATH} (re-running this script will reuse the cache).")
    return units


if __name__ == "__main__":
    force_refresh = "--refresh" in sys.argv
    collect_amazon_reviews(use_cache=not force_refresh)
