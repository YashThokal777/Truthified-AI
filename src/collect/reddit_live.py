"""
Lazy, cached Reddit collection for products already in the batch corpus --
the missing link reddit_opencli.py's own docstring names: its cache is
"ELIGIBLE for the main pipeline... [but] not yet WIRED to it."

WHAT THIS IS FOR
    Every product already in Postgres (Amazon/Flipkart/YouTube) gets Reddit
    added as a fourth source, live, through Agent Reach/OpenCLI -- the same
    mechanism demo.py --live and reddit_opencli.py's batch sweep already use.
    Called from demo.py's _to_opinion_units, which both demo.py and the API
    share -- see src/api/main.py's module docstring on why there is exactly
    one scoring path. Adding this here, instead of separately in each, is
    what keeps that guarantee covering WHICH sources a product has, not just
    how the units it already has get scored.

WHY LAZY-AND-CACHED, NOT LIVE ON EVERY REQUEST
    An OpenCLI collection is throttled browser-session scraping, not an API
    call -- real wall-clock time, not milliseconds. Paying that on every page
    view would turn a sub-3-second cached product page into a 15-90 second
    one, every time, for every visitor. So: the FIRST view of a product pays
    the live-collection cost and the result is written into Postgres exactly
    like Amazon/Flipkart/YouTube; every view after that is an ordinary,
    fast database read that happens to include a Reddit row.

WHY ROW IDS ARE COMPUTED HERE, NOT VIA src.db.load.row_id
    That function hashes (product_id | author_hash | timestamp). Every
    comment in an OpenCLI thread inherits its parent post's timestamp (see
    OpinionUnit.timestamp_inherited in schema.py), so two DIFFERENT comments
    by the SAME author in the SAME thread would hash IDENTICALLY under that
    formula -- the second silently vanishes via on_conflict_do_nothing, with
    no error and no count that looks wrong. Changing row_id itself was
    rejected: every one of the 65k+ rows already on disk was id'd under the
    current formula, and altering it would make every future re-run of the
    Amazon/Flipkart/YouTube loaders treat all of them as "new" rows with
    different ids -- silent full duplication of the existing corpus. This
    module's own id mixes the unit's own text in as well, which is unique
    per comment even when author and timestamp are not, and touches nothing
    already on disk.

    THIS ONLY MOVES THE PROBLEM ONE LEVEL DOWN, AND THAT LEVEL IS HANDLED
    BELOW. opinion_units carries its OWN unique constraint,
    uq_opinion_unit_identity on (product_id, author_hash, timestamp),
    independent of the primary key. Giving two same-author-same-timestamp
    comments different ids stops them colliding on `id` -- it does nothing
    about THAT constraint, which still rejects the second row outright.
    Confirmed live (IN-CROMPTON-DAC75, two different replies from one
    author in one thread): the id fix alone traded a silent drop for an
    unhandled IntegrityError that crashed the whole assess-stream request.
    See the INSERT below for the actual fix and the reason the loss it still
    accepts is honest rather than a bug.

WHAT "ATTEMPTED" MEANS, AND WHY IT IS THE SAME FILE THE BATCH SWEEP USES
    data/reddit_opencli_progress.json, exactly as written by
    `python -m src.collect.reddit_opencli`. A product marked attempted there
    means a search already ran (successfully) for it -- from the batch sweep
    or from a live page view, it does not matter which. Re-running it here
    would just re-pay the throttled cost for a result already known (empty
    or not). A product whose SEARCH failed (dead browser session, opencli
    not installed, extension disconnected) is deliberately left off that
    list, so the next view retries instead of caching a failure forever.
"""

from __future__ import annotations

import hashlib
import logging

from src.collect.reddit_loader import build_query
from src.collect.reddit_opencli import collect_for_product, load_progress, save_progress
from src.db.models import OpinionUnitRecord

logger = logging.getLogger(__name__)


def _normalised_text_hash(text: str) -> str:
    normalised = " ".join(text.lower().split())
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()


def _reddit_row_id(unit) -> str:
    """Per-unit-unique id for a live-collected Reddit unit. See the module
    docstring for why this cannot reuse src.db.load.row_id's formula."""
    stamp = unit.timestamp.isoformat() if unit.timestamp is not None else "no-timestamp"
    key = f"{unit.product_id}|{unit.author_hash}|{stamp}|{_normalised_text_hash(unit.text)}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def ensure_reddit_collected(session, product_id: str, title: str, brand: str | None) -> int:
    """
    If Reddit has never been searched for this product, search it now and
    write whatever is found into Postgres as ordinary opinion_units rows.
    Returns how many rows were newly inserted (0 if already attempted, if
    the search itself failed, or if it succeeded but found nothing).

    Never raises. A dead OpenCLI session, opencli not installed, or any
    collection error degrades this call to a no-op -- a live page view must
    still render the product's Amazon/Flipkart/YouTube evidence, exactly as
    it did before Reddit existed as a source. This mirrors the standard
    src/collect/live.py already sets: one source failing must not sink the
    rest of the assessment.
    """
    if not title:
        return 0

    attempted = load_progress()
    if product_id in attempted:
        return 0

    query = build_query(title, brand)
    try:
        units, error = collect_for_product(product_id, query)
    except Exception as e:  # noqa: BLE001 - a page view must not 500 on this
        logger.warning("live reddit collection raised for %s: %s: %s",
                        product_id, type(e).__name__, e)
        return 0

    if error is not None:
        # The SEARCH failed, not "found nothing" -- not marked attempted, so
        # the next view retries rather than caching a failure.
        logger.warning("reddit search failed for %s: %s", product_id, error)
        return 0

    # "Attempted" is recorded AFTER the write below completes, not here. It
    # used to be set immediately once the search succeeded -- which meant an
    # exception during the insert (see below) left the product marked
    # attempted with ZERO rows actually landed: silent, permanent, and worse
    # than the failure this whole function exists to avoid, because nothing
    # about the product page would ever indicate Reddit was missing evidence
    # rather than genuinely having none. Confirmed live on IN-CROMPTON-DAC75.
    inserted = 0
    if units:
        from sqlalchemy.dialects.postgresql import insert as pg_insert

        for unit in units:
            row = {
                "id": _reddit_row_id(unit),
                "product_id": unit.product_id,
                "source": unit.source,
                "text": unit.text,
                "text_hash": _normalised_text_hash(unit.text),
                "timestamp": unit.timestamp,
                "author_hash": unit.author_hash,
                "rating": unit.rating,
                "source_url": unit.source_url,
                "verified_purchase": unit.verified_purchase,
                "helpful_vote": unit.helpful_vote,
                "like_count": unit.like_count,
                "timestamp_inherited": unit.timestamp_inherited,
            }
            stmt = pg_insert(OpinionUnitRecord).values(**row)
            # NO index_elements. A bare ON CONFLICT DO NOTHING skips a row on
            # ANY unique-constraint violation, not just one named index --
            # needed because _reddit_row_id's per-text id stops two
            # same-author-same-timestamp comments colliding on `id`, but
            # opinion_units' OWN uq_opinion_unit_identity constraint on
            # (product_id, author_hash, timestamp) still rejects the second
            # one regardless of id. That row is still not stored -- a real,
            # narrow loss, and not fixable without inventing a timestamp
            # OpenCLI never gave (schema.py's own rule against exactly that)
            # -- but it is now a silent, safe skip instead of a crash that
            # takes the whole assess-stream request down with it.
            stmt = stmt.on_conflict_do_nothing()
            inserted += session.execute(stmt).rowcount
        session.commit()

    attempted.add(product_id)
    save_progress(attempted)
    logger.info("live reddit: %d new unit(s) for %s", inserted, product_id)
    return inserted
