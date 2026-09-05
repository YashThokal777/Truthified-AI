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
    # deduplicate timestamp-less rows -- which is exactly why the INSERT below
    # arbitrates on the primary key instead. This id is deterministic, so it is
    # the only conflict target that fires for every source.
    stamp = unit.timestamp.isoformat() if unit.timestamp is not None else "no-timestamp"
    key = f"{unit.product_id}|{unit.author_hash}|{stamp}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def text_hash(unit: OpinionUnit) -> str:
    """Normalised text hash for exact-duplicate detection across sources."""
    normalised = " ".join(unit.text.lower().split())
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()


def unit_to_row(unit: OpinionUnit, th: str) -> dict:
    """
    OpinionUnit -> an opinion_units row dict, matching OpinionUnitRecord's
    columns exactly. Split out from load_opinion_units() so this mapping can
    be unit-tested without a live Postgres connection.

    `timestamp_inherited` was previously missing from this dict despite
    OpinionUnitRecord having had the column since 2026-08-14 (see that
    column's own comment on the fabricated-burstiness bug it exists to
    prevent) -- every unit loaded into Postgres came back as if it had its
    own independent timestamp regardless of what the collector actually
    recorded. Fixed here alongside the four transcript fields below, since
    this is the one place both belong.
    """
    return {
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
        "like_count": unit.like_count,
        "timestamp_inherited": unit.timestamp_inherited,
        "video_sponsored": unit.video_sponsored,
        "transcript_passages": unit.transcript_passages,
        "transcript_dropped": unit.transcript_dropped,
        "sponsorship_disclosure": unit.sponsorship_disclosure,
    }


def insert_units(units: list[OpinionUnit], session) -> tuple[int, int]:
    """
    Upserts units into opinion_units using an EXISTING session -- no init_db(),
    no commit, no summary query. Split out of load_opinion_units() (2026-09-05)
    so a per-request caller (src/db/collection_cache.py's live-collection
    cache) can reuse this exact insert/conflict logic without also paying for
    load_opinion_units' own full-table COUNT/GROUP BY summary below, which is
    fine once per bulk-import run but would be a real, needless full-table
    scan on every single live product view.

    Returns (inserted, exact_dupes). Caller owns commit()/rollback() and the
    session's lifecycle.
    """
    inserted = 0
    seen_text: set[str] = set()
    exact_dupes = 0

    for unit in units:
        th = text_hash(unit)
        if th in seen_text:
            exact_dupes += 1
            continue
        seen_text.add(th)

        row = unit_to_row(unit, th)
        stmt = pg_insert(OpinionUnitRecord).values(**row)
        # ARBITRATE ON THE PRIMARY KEY, not on uq_opinion_unit_identity.
        # ON CONFLICT ignores only the index it is told to arbitrate on; a
        # violation of any OTHER unique index still raises. The identity
        # constraint covers (product_id, author_hash, timestamp) and Postgres
        # treats NULL as distinct there, so for a timestamp-less source
        # (Flipkart) it never fires -- the repeat row was instead caught by
        # the primary key and raised UniqueViolation. commit() is outside
        # this loop, so that aborted the whole batch and re-running the
        # loader could not succeed. `id` is derived from the same fields
        # with a literal standing in for the missing timestamp, so it is the
        # one target that is guaranteed to fire for every source.
        stmt = stmt.on_conflict_do_nothing(index_elements=["id"])
        inserted += session.execute(stmt).rowcount
    return inserted, exact_dupes


def load_opinion_units(units: list[OpinionUnit]) -> None:
    init_db()
    session = SessionLocal()
    try:
        inserted, exact_dupes = insert_units(units, session)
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
