"""
Merges the 50 phones from phone_catalogue.py into data/meta_cache.jsonl,
the catalogue file demo._load_catalogue() and the API both read from.

Two product_id shapes, matching the convention already established for the
existing 330 products:

  A real Amazon ASIN (e.g. B0BY5V81ST) for the 17 phones amazon_phone_loader
  matched to a genuine phone listing -- gets Amazon evidence, and its title/
  brand/rating come straight from that listing, not from this project's
  target list, so a "Galaxy Z Flip 5" TARGET that only matched a real
  "Galaxy Z Flip 5G" (an earlier, different phone) shows the title Amazon
  actually gave it rather than silently relabelling it.

  A synthetic "PHONE-BRAND-MODEL" id for the other 33, which have no Amazon
  listing to match at all (confirmed absent, not unsearched -- see
  amazon_phone_loader's NO MATCH log). These get YouTube + Reddit only, the
  same shape the existing "IN-" products already have for Flipkart-only
  evidence -- a new prefix rather than reusing "IN-" because these are not
  India-specific and carry no Flipkart data (Flipkart has zero phones in
  its snapshot at all, confirmed separately).

Run:  python -m src.collect.phone_catalogue_merge
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.collect.phone_catalogue import PHONES

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
META_CACHE = DATA_DIR / "meta_cache.jsonl"
PHONE_META_CACHE = DATA_DIR / "phone_meta_cache.jsonl"


def _slug(text: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "", text.upper())


def _synthetic_id(brand: str, model: str) -> str:
    return f"PHONE-{_slug(brand)}-{_slug(model)}"


def build_entries() -> list[dict]:
    matched = {}
    if PHONE_META_CACHE.exists():
        for line in PHONE_META_CACHE.open(encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                matched[d["phone_key"]] = d

    entries = []
    for brand, model, _kw, _ex in PHONES:
        phone_key = f"{brand}|{model}"
        hit = matched.get(phone_key)
        if hit and hit.get("product_id"):
            entries.append({
                "product_id": hit["product_id"],
                "canonical_title": hit["canonical_title"],
                "brand": brand,
                "category": "Smartphones",
                "avg_rating": hit.get("avg_rating"),
                "rating_number": hit.get("rating_number"),
            })
        else:
            entries.append({
                "product_id": _synthetic_id(brand, model),
                "canonical_title": f"{brand} {model}",
                "brand": brand,
                "category": "Smartphones",
                "avg_rating": None,
                "rating_number": None,
            })
    return entries


def merge(dry_run: bool = False) -> list[dict]:
    existing_ids = set()
    if META_CACHE.exists():
        existing_ids = {json.loads(l)["product_id"]
                         for l in META_CACHE.open(encoding="utf-8") if l.strip()}

    entries = build_entries()
    collisions = [e["product_id"] for e in entries if e["product_id"] in existing_ids]
    if collisions:
        raise SystemExit(f"Refusing to merge: {len(collisions)} product_id(s) already "
                          f"exist in the catalogue: {collisions}")

    n_amazon = sum(1 for e in entries if not e["product_id"].startswith("PHONE-"))
    print(f"{len(entries)} phone entries ready "
          f"({n_amazon} with a real Amazon ASIN, {len(entries) - n_amazon} YouTube+Reddit only).")

    if dry_run:
        for e in entries:
            print(f"  {e['product_id']:22} {e['canonical_title'][:60]}")
        return entries

    with META_CACHE.open("a", encoding="utf-8") as sink:
        for e in entries:
            sink.write(json.dumps(e) + "\n")
    print(f"Appended to {META_CACHE.name}. Catalogue now has "
          f"{len(existing_ids) + len(entries)} products.")
    return entries


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--dry-run", action="store_true", help="print entries, write nothing")
    args = ap.parse_args()
    merge(dry_run=args.dry_run)
