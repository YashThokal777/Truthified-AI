"""
Loads OpinionUnit records into Postgres.

Evidence goes into `opinion_units`; nothing here writes model output. Analysis
belongs in `unit_analysis`, written by src/intelligence/run_sentiment_batch.py.
"""

import hashlib

from sqlalchemy import func
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.collect.amazon_loader import collect_amazon_reviews
from src.db.models import OpinionUnitRecord, SessionLocal, init_db
from src.preprocess.schema import OpinionUnit
from src.trust.constants import N_MIN


def row_id(unit: OpinionUnit) -> str:
    # `timestamp` is Optional and the Flipkart source has none at all, so this
    # cannot call .isoformat() unguarded -- it raised AttributeError for every
    # Flipkart unit. Note the consequence for uq_opinion_unit_identity: Postgres
    # treats NULLs as DISTINCT in a unique constraint, so that constraint cannot
    # deduplicate timestamp-less rows. It does not need to. Flipkart author
    # hashes are synthesised per review and are already unique, and exact
    # duplicate TEXT is caught by the text_hash check below.
    stamp = unit.timestamp.isoformat() if unit.timestamp is not None else "no-timestamp"
    key = f"{unit.product_id}|{unit.author_hash}|{stamp}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def text_hash(unit: OpinionUnit) -> str:
    """Normalised text hash for exact-duplicate detection across sources."""
    normalised = " ".join(unit.text.lower().split())
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()


def load_opinion_units(units: list[OpinionUnit]) -> None:
    init_db()
    session = SessionLocal()
    try:
        inserted = 0
        seen_text: set[str] = set()
        exact_dupes = 0

        for unit in units:
            th = text_hash(unit)
            if th in seen_text:
                exact_dupes += 1
                continue
            seen_text.add(th)

            row = {
                "id": row_id(unit),
                "product_id": unit.product_id,
                "source": unit.source,
                "text": unit.text,
                "text_hash": th,
                "timestamp": unit.timestamp,
                "author_hash": unit.author_hash,
                "rating": unit.rating,
                "source_url": unit.source_url,
                "verified_purchase": unit.verified_purchase,
                "helpful_vote": unit.helpful_vote,
            }
            stmt = pg_insert(OpinionUnitRecord).values(**row)
            stmt = stmt.on_conflict_do_nothing(constraint="uq_opinion_unit_identity")
            inserted += session.execute(stmt).rowcount
        session.commit()

        total = session.query(OpinionUnitRecord).count()
        n_products = session.query(OpinionUnitRecord.product_id).distinct().count()
        avg = total / n_products if n_products else 0

        # How many products can actually be scored? This is the number that
        # matters, and the one the old 50x20 configuration got wrong.
        counts = (
            session.query(OpinionUnitRecord.product_id, func.count())
            .group_by(OpinionUnitRecord.product_id)
            .all()
        )
        scorable = sum(1 for _, c in counts if c >= N_MIN)

        print(f"Inserted {inserted} new rows "
              f"({exact_dupes} exact duplicates skipped in this batch).")
        print("--- Summary ---")
        print(f"Total rows in opinion_units: {total}")
        print(f"Distinct products: {n_products}")
        print(f"Average units per product: {avg:.1f}")
        print(f"Products with >= {N_MIN} units (scorable): {scorable}/{n_products}")
        if n_products and scorable == 0:
            print(f"  [!] No product has {N_MIN}+ units, so every one would return")
            print("      INSUFFICIENT EVIDENCE. Raise MAX_REVIEWS_PER_PRODUCT.")
    finally:
        session.close()


if __name__ == "__main__":
    load_opinion_units(collect_amazon_reviews())
