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

from datasets import load_dataset

from src.preprocess.schema import OpinionUnit

DATASET_NAME = "McAuley-Lab/Amazon-Reviews-2023"
DATASET_CONFIG = "raw_review_Electronics"

MAX_PRODUCTS = 50
MAX_REVIEWS_PER_PRODUCT = 20

CACHE_PATH = Path(__file__).resolve().parents[2] / "data" / "raw_cache.jsonl"


def _hash_author(user_id: str) -> str:
    return hashlib.sha256(user_id.encode("utf-8")).hexdigest()


def _to_opinion_unit(record: dict) -> OpinionUnit:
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

    return OpinionUnit(
        text=text,
        source="amazon",
        timestamp=timestamp,
        author_hash=_hash_author(record.get("user_id", "")),
        rating=float(record["rating"]) if record.get("rating") is not None else None,
        product_id=record.get("parent_asin") or record.get("asin"),
    )


def _opinion_unit_to_cache_dict(unit: OpinionUnit) -> dict:
    return {
        "text": unit.text,
        "source": unit.source,
        "timestamp": unit.timestamp.isoformat(),
        "author_hash": unit.author_hash,
        "rating": unit.rating,
        "product_id": unit.product_id,
    }


def opinion_unit_from_cache_dict(d: dict) -> OpinionUnit:
    return OpinionUnit(
        text=d["text"],
        source=d["source"],
        timestamp=datetime.fromisoformat(d["timestamp"]),
        author_hash=d["author_hash"],
        rating=d["rating"],
        product_id=d["product_id"],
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


def collect_amazon_reviews(
    max_products: int = MAX_PRODUCTS,
    max_reviews_per_product: int = MAX_REVIEWS_PER_PRODUCT,
    use_cache: bool = True,
) -> list[OpinionUnit]:
    if use_cache and CACHE_PATH.exists():
        cached = load_from_cache()
        if cached:
            print(f"Loaded {len(cached)} reviews from cache ({CACHE_PATH}).")
            return cached

    print(f"Streaming '{DATASET_CONFIG}' from {DATASET_NAME} (no local download of the full category)...")
    dataset = load_dataset(
        DATASET_NAME,
        DATASET_CONFIG,
        split="full",
        streaming=True,
        trust_remote_code=True,
    )

    reviews_per_product: dict[str, int] = defaultdict(int)
    units: list[OpinionUnit] = []
    total_target = max_products * max_reviews_per_product

    for record in dataset:
        product_id = record.get("parent_asin") or record.get("asin")
        if not product_id:
            continue

        if reviews_per_product[product_id] >= max_reviews_per_product:
            continue

        if (
            product_id not in reviews_per_product
            and len(reviews_per_product) >= max_products
        ):
            continue

        unit = _to_opinion_unit(record)
        units.append(unit)
        reviews_per_product[product_id] += 1

        if len(units) % 20 == 0 or len(units) == total_target:
            print(f"Loaded {len(units)}/{total_target} reviews "
                  f"({len(reviews_per_product)}/{max_products} products)...")

        if len(reviews_per_product) >= max_products and all(
            c >= max_reviews_per_product for c in reviews_per_product.values()
        ):
            break

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        for unit in units:
            f.write(json.dumps(_opinion_unit_to_cache_dict(unit)) + "\n")

    print(f"Done. Collected {len(units)} reviews across {len(reviews_per_product)} products.")
    print(f"Cached to {CACHE_PATH} (re-running this script will reuse the cache).")
    return units


if __name__ == "__main__":
    force_refresh = "--refresh" in sys.argv
    collect_amazon_reviews(use_cache=not force_refresh)
