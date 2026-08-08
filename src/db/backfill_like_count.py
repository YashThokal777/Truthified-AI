"""
Add `opinion_units.like_count` and backfill it from the collector caches.

WHY A BACKFILL AND NOT JUST A RE-RUN OF src.db.load
    `load_opinion_units` inserts with ON CONFLICT DO NOTHING, arbitrating on the
    primary key. That is correct for its job -- re-running the loader must not
    duplicate or clobber evidence -- but it means an existing row is never
    updated, so adding a column and re-running would leave all 65,096 rows with
    like_count NULL and look like it had worked.

WHAT WAS WRONG
    `like_count` is the only credibility signal YouTube supplies, and the table
    never had a column for it. So `credibility._youtube_signals` found nothing
    for any YouTube unit loaded from the database, every YouTube author scored
    exactly CRED_PRIOR, and f2 was a constant 0.5 on that source.

    The visible consequence: the demo and the corpus analysis disagreed about
    the same product -- IN-BOAT-RKZ255PRO scored 50.7 from the database and 49.3
    from the cache -- because the cache path reads like_count and the database
    path could not. Every India demo product is YouTube-only, so every one of
    them was affected.

IDEMPOTENT AND NON-DESTRUCTIVE
    Adds the column only if absent, and only ever writes like_count. No other
    field is touched, no row is inserted or deleted. Safe to re-run.

Run:  python -m src.db.backfill_like_count
      python -m src.db.backfill_like_count --dry-run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sqlalchemy import inspect, text

from src.collect.amazon_loader import opinion_unit_from_cache_dict
from src.db.load import row_id
from src.db.models import SessionLocal, engine

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
CACHES = ("raw_cache.jsonl", "youtube_cache.jsonl", "flipkart_cache.jsonl")


def column_exists(table: str = "opinion_units", column: str = "like_count") -> bool:
    return column in {c["name"] for c in inspect(engine).get_columns(table)}


def add_column() -> bool:
    """ALTER TABLE ... ADD COLUMN IF NOT EXISTS. Returns True if it was added."""
    if column_exists():
        return False
    with engine.begin() as conn:
        conn.execute(text(
            "ALTER TABLE opinion_units ADD COLUMN IF NOT EXISTS like_count INTEGER"))
    return True


def like_counts_from_cache() -> dict[str, int]:
    """{row_id: like_count} for every cached unit that carries one."""
    out: dict[str, int] = {}
    for name in CACHES:
        path = DATA_DIR / name
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if d.get("like_count") is None:
                    continue
                try:
                    unit = opinion_unit_from_cache_dict(d)
                except (KeyError, TypeError, ValueError):
                    continue
                # row_id is the same derivation the loader used, so this joins
                # to the existing rows without needing a second key.
                out[row_id(unit)] = int(d["like_count"])
    return out


def backfill(dry_run: bool = False) -> dict:
    mapping = like_counts_from_cache()
    session = SessionLocal()
    try:
        matched = updated = 0
        if not dry_run:
            for rid, likes in mapping.items():
                res = session.execute(
                    text("UPDATE opinion_units SET like_count = :likes "
                         "WHERE id = :rid AND like_count IS DISTINCT FROM :likes"),
                    {"likes": likes, "rid": rid})
                updated += res.rowcount
            session.commit()
        rows = session.execute(text(
            "SELECT count(*) FROM opinion_units WHERE id = ANY(:ids)"),
            {"ids": list(mapping)}).scalar() or 0
        matched = int(rows)
        have = session.execute(text(
            "SELECT count(*) FROM opinion_units WHERE like_count IS NOT NULL")
        ).scalar() or 0
    finally:
        session.close()
    return {"in_cache": len(mapping), "matched_in_db": matched,
            "updated": updated, "now_populated": int(have)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    # `added` is False both when the column already exists and when a dry run
    # declined to create it. Reporting those as the same thing printed "already
    # present" for a column that did not exist, so the state is checked rather
    # than inferred from the return value.
    exists_before = column_exists()
    if args.dry_run:
        print(f"  column like_count {'present' if exists_before else 'MISSING'}"
              f"   (dry run -- not creating it)")
        if not exists_before:
            print("  Nothing to match against until the column is created.")
            return 0
    else:
        print(f"  column like_count {'ADDED' if add_column() else 'already present'}")

    s = backfill(dry_run=args.dry_run)
    print(f"  units with like_count in cache   {s['in_cache']:,}")
    print(f"  of those, present in the DB      {s['matched_in_db']:,}")
    print(f"  rows updated                     {s['updated']:,}")
    print(f"  rows now carrying like_count     {s['now_populated']:,}")
    if s["matched_in_db"] < s["in_cache"]:
        print("\n  Some cached units are not in the DB. That is expected if the")
        print("  DB was loaded before the last collection run; re-run")
        print("  src.db.load to bring the evidence itself up to date.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
