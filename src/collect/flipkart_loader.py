"""
Flipkart collector -- the Indian marketplace source.

WHY FLIPKART AND NOT AMAZON INDIA
    The project needed an Indian marketplace to sit alongside YouTube, so that
    the India demo products have the two sources f4 requires. Amazon India was
    the first choice and is not available: searched 2026-07-30, no open dataset
    of amazon.in review TEXT exists. `pgurazada1/amazon_india_products` is
    Amazon India but carries product listings only -- no reviews, so no opinion
    units. The Amazon Reviews 2023 corpus already in this project is
    amazon.COM, US market, and contains none of the Indian brands.

    Flipkart is the other half of the Indian e-commerce duopoly and is
    structurally the same object: a marketplace with purchase-linked reviews,
    star ratings, and the same incentive to inflate. It is labelled `flipkart`,
    never `amazon` -- see VALID_SOURCES for why that distinction is load-bearing.

WHAT THIS DATASET IS AND IS NOT
    `ml-hub/flipkart-reviews` on HuggingFace: 30,000 reviews over 150 products,
    scraped from Flipkart, mirrored as a research dataset. It is a SNAPSHOT,
    not a live API -- same posture as the McAuley corpus, no scraping performed
    here.

    Two fields the Amazon path has are simply absent, and both cost a factor:

        timestamp -- absent. f5 (Temporal Consistency) is computed per source
            and skips units with no timestamp, so Flipkart contributes nothing
            to it. It does NOT corrupt f5; it is invisible to it.
        author    -- absent. Every review therefore gets a distinct synthetic
            author_hash. This is the honest encoding of "we do not know who
            wrote this": it asserts no two reviews share an author, which is
            the assumption that makes f2 conservative rather than wrong. f2 is
            unavailable for these products either way.

    So Flipkart buys exactly one thing, and it is the important one: a second
    platform, which is what f4 (Cross-Platform Agreement) needs. Report it that
    way and do not overclaim.

RATINGS
    `Rate` is 1-5, same scale as Amazon, and feeds the same weak-label path.
    Rows with a missing or unparseable rating keep the text and drop the rating.

JOINING TO PRODUCTS
    The dataset keys on the raw `product_name` string; there is no ASIN. The
    map from those strings to our product_ids is PRODUCT_NAME_MAP below, built
    by hand. Several products appear under more than one listing string (colour
    or bundle variants) -- those collapse onto one product_id, which is the same
    thing `parent_asin` does on the Amazon side.

Run:  python -m src.collect.flipkart_loader
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Optional

from src.preprocess.schema import OpinionUnit

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
CACHE_PATH = DATA_DIR / "flipkart_cache.jsonl"

HF_DATASET = "ml-hub/flipkart-reviews"
HF_SPLITS = ("train", "test")

# Below this the text is a rating-noise fragment ("nice", "good product"), not
# an analysable opinion. Same floor the other collectors apply.
MIN_WORDS = 4

# Raw Flipkart listing string -> our product_id. Variants of one product collapse
# onto a single id on purpose (see module docstring).
PRODUCT_NAME_MAP: dict[str, str] = {}


def _register(product_id: str, *listing_substrings: str) -> None:
    """Map one or more listing-name substrings onto a product_id."""
    for s in listing_substrings:
        PRODUCT_NAME_MAP[s.lower()] = product_id


# --- audio: the category the rest of the corpus is in ----------------------
_register("IN-BOAT-RKZ510", "boat rockerz 510")
_register("IN-ONEPLUS-BULLETSZ2", "oneplus bullets wireless z2")
_register("IN-MIVI-FORTS16", "mivi fort s16")
_register("IN-MIVI-ROAM2", "mivi roam2")
_register("IN-ZEB-VITAPLUS", "zeb-vita plus")
_register("IN-AROMA-NB119", "aroma nb119")
# --- Indian household brands a panel will recognise instantly --------------
_register("IN-PIGEON-KETTLE15", "pigeon favourite electric kettle")
_register("IN-CROMPTON-DAC75", "crompton 75 l desert air cooler")
_register("IN-BAJAJ-CRESTNEO", "bajaj crest neo 1200 mm")
_register("IN-ATOMBERG-RENESA", "atomberg renesa 1200 mm")
_register("IN-HINDWARE-NEVIOPLUS", "hindware nevio plus")
# --- electronics with heavy Indian YouTube coverage ------------------------
_register("IN-CANON-EOS3000D", "canon eos 3000d")
_register("IN-GOOGLE-NESTMINI2", "google nest mini (2nd gen)")


def resolve_product_id(listing_name: str) -> Optional[str]:
    """The product_id for a raw Flipkart listing string, or None if unmapped."""
    low = str(listing_name).lower()
    for substring, product_id in PRODUCT_NAME_MAP.items():
        if substring in low:
            return product_id
    return None


def _synthetic_author(product_id: str, text: str, index: int, split: str) -> str:
    """
    A distinct author_hash per review, since Flipkart gives us no author.

    The index is in the digest so that two identical review texts on the same
    product still get different authors -- collapsing them would invent an
    author who wrote the same thing twice, which is precisely the pattern the
    fabrication detector looks for. Fabricating that signal would be worse than
    having no author signal at all.

    The SPLIT is in the digest for the same reason. `index` restarts at 0 for
    every split, so identical text at the same offset in train and in test
    produced one hash for two reviews -- the one thing this function exists to
    prevent, and it collides silently. It reaches further than f2, too:
    db.load.row_id keys timestamp-less rows on (product_id, author_hash), so a
    collision here is a primary-key collision there and the second review is
    dropped on insert rather than counted.
    """
    seed = f"flipkart|{split}|{product_id}|{index}|{text}"
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


# Mojibake '?' vs a real question mark. The scrape left literal '?' where
# non-ASCII characters (emoji, Devanagari) failed to encode, and those are noise
# that would survive into the model input. Stripping EVERY '?' also deleted
# genuine interrogatives, though -- "Is this good for gaming?" became a flat
# statement -- and a question is a different speech act from an assertion, which
# is exactly what the sentiment model is reading. Position separates the two:
# mojibake replaces a character that stood on its own or ran in a sequence,
# whereas a real question mark is punctuation clinging to the end of a word.
_QUESTION_RUN = re.compile(r"\?{2,}")
_ORPHAN_QUESTION = re.compile(r"(?<!\w)\?")


def _clean(text: str) -> str:
    s = _QUESTION_RUN.sub(" ", str(text))
    s = _ORPHAN_QUESTION.sub(" ", s)
    return " ".join(s.split())


def _parse_rating(value) -> Optional[float]:
    try:
        r = float(value)
    except (TypeError, ValueError):
        return None
    return r if 1.0 <= r <= 5.0 else None


def _cache_dict(u: OpinionUnit) -> dict:
    return {
        "product_id": u.product_id,
        "source": u.source,
        "text": u.text,
        "rating": u.rating,
        "timestamp": None,
        "author_hash": u.author_hash,
    }


def unit_from_cache(d: dict) -> OpinionUnit:
    return OpinionUnit(
        text=d["text"],
        source=d.get("source", "flipkart"),
        timestamp=None,  # never present for this source -- see docstring
        author_hash=d["author_hash"],
        rating=d.get("rating"),
        product_id=d["product_id"],
    )


def load_from_cache(path: Optional[Path] = None) -> list[OpinionUnit]:
    cache = path or CACHE_PATH
    if not cache.exists():
        return []
    out = []
    with cache.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(unit_from_cache(json.loads(line)))
    return out


def collect_flipkart(use_cache: bool = True) -> list[OpinionUnit]:
    if use_cache and CACHE_PATH.exists():
        cached = load_from_cache()
        print(f"Cache hit: {len(cached)} units in {CACHE_PATH.name}")
        return cached

    from datasets import load_dataset  # imported lazily; heavy

    units: list[OpinionUnit] = []
    dropped_unmapped = 0
    dropped_short = 0

    for split in HF_SPLITS:
        ds = load_dataset(HF_DATASET, split=split)
        for i, row in enumerate(ds):
            product_id = resolve_product_id(row.get("product_name", ""))
            if product_id is None:
                dropped_unmapped += 1
                continue
            # `text` is the review body; `Review` is its one-line summary.
            text = _clean(row.get("text") or row.get("Review") or "")
            if len(text.split()) < MIN_WORDS:
                dropped_short += 1
                continue
            units.append(OpinionUnit(
                text=text,
                source="flipkart",
                timestamp=None,
                author_hash=_synthetic_author(product_id, text, i, split),
                rating=_parse_rating(row.get("Rate")),
                product_id=product_id,
            ))

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CACHE_PATH.open("w", encoding="utf-8") as sink:
        for u in units:
            sink.write(json.dumps(_cache_dict(u), ensure_ascii=False) + "\n")

    print(f"Collected {len(units)} Flipkart units "
          f"({dropped_unmapped} unmapped listings, {dropped_short} too short)")
    return units


def summarise(units: list[OpinionUnit]) -> None:
    from collections import Counter
    by_product = Counter(u.product_id for u in units)
    rated = [u.rating for u in units if u.rating is not None]
    print("\n--- Flipkart summary ---")
    print(f"  units                  {len(units)}")
    print(f"  products covered       {len(by_product)}")
    if rated:
        print(f"  mean rating            {sum(rated) / len(rated):.2f}")
    print(f"  products with >= 10    "
          f"{sum(1 for v in by_product.values() if v >= 10)}/{len(by_product)}")
    print()
    for pid, n in by_product.most_common():
        print(f"    {pid:24} {n:5}")


if __name__ == "__main__":
    summarise(collect_flipkart())
