"""
Loads OpinionUnit records (from the Amazon collector) into the
`opinion_units` Postgres table, skipping ones we've already inserted.
"""

import hashlib
import json

from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.collect.amazon_loader import collect_amazon_reviews
from src.db.models import OpinionUnitRecord, SessionLocal, init_db
from src.preprocess.schema import OpinionUnit


def _row_id(unit: OpinionUnit) -> str:
    key = f"{unit.product_id}|{unit.author_hash}|{unit.timestamp.isoformat()}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def load_opinion_units(units: list[OpinionUnit]) -> None:
    init_db()
    session = SessionLocal()
    try:
        inserted = 0
        for unit in units:
            row = {
                "id": _row_id(unit),
                "text": unit.text,
                "source": unit.source,
                "timestamp": unit.timestamp,
                "author_hash": unit.author_hash,
                "rating": unit.rating,
                "product_id": unit.product_id,
                "sentiment_label": unit.sentiment_label,
                "sentiment_scores": json.dumps(unit.sentiment_scores) if unit.sentiment_scores else None,
                "authenticity_score": unit.authenticity_score,
            }
            stmt = pg_insert(OpinionUnitRecord).values(**row)
            stmt = stmt.on_conflict_do_nothing(constraint="uq_opinion_unit_identity")
            result = session.execute(stmt)
            inserted += result.rowcount
        session.commit()

        total = session.query(OpinionUnitRecord).count()
        distinct_products = session.query(OpinionUnitRecord.product_id).distinct().count()
        avg_per_product = total / distinct_products if distinct_products else 0

        print(f"Inserted {inserted} new rows ({len(units) - inserted} duplicates skipped).")
        print("--- Summary ---")
        print(f"Total rows in opinion_units: {total}")
        print(f"Distinct products: {distinct_products}")
        print(f"Average reviews per product: {avg_per_product:.1f}")
    finally:
        session.close()


if __name__ == "__main__":
    units = collect_amazon_reviews()
    load_opinion_units(units)
