"""
Persistent, 24-hour cache for the live product-collection path.

demo.py::collect_live_units' own docstring used to call it "the one no-DB
collection path" -- true until 2026-09-05. Every live assessment re-collected
Amazon.in/Reddit/YouTube from scratch on every single view, forever, and
nothing survived a server restart. This module is the fix: get_or_refresh()
checks whether a given (product_id, source) was collected within
LIVE_CACHE_TTL_S (src/trust/constants.py); if so, it serves the
already-persisted units from Postgres instead of re-running a live
collection; if not, it runs the caller's collector, merges the result into
Postgres via src/db/load.py::insert_units (already fully idempotent -- new
units are added, already-seen ones are skipped, nothing is ever duplicated
or replaced), and returns the FULL accumulated set for that source, so "new
discussion gets added" is visible in THIS response, not only some future one.

Called identically from demo.py::collect_live_units (the CLI path) and
src/api/main.py's _assess_events (the actual dashboard hot path -- the one
that matters most, since it is what GET /api/product/{id}/assess-stream
runs). Both used to call each ensure_*_collected function directly; a cache
wired into only one of them would have left the other permanently
uncached, which is exactly why this lives in its own module both call sites
import, rather than inside either one -- this project's other "exactly one
X path" precedents (collection, scoring) are the reason duplicating this
logic between the two call sites was never on the table.

FAIL-SOFT ON POSTGRES ITSELF, matching every other external dependency this
project has (OpenCLI, the YouTube API, Gemini): any DB error while checking
staleness or persisting degrades to "treat as stale, skip persistence,
return the live collector's result directly" -- exactly today's pre-cache
behaviour. A missing cache must cost some avoidable latency; it must never
turn into a broken assessment. tests/conftest.py's autouse fixture keeps the
rest of the test suite from ever needing a real database because of this
module -- see that fixture's own docstring.

ANALYSIS OUTPUT IS NEVER CACHED HERE. Only raw evidence (OpinionUnitRecord's
own columns) round-trips through Postgres. sentiment/credibility/
fabrication/relevance/informativeness/sponsorship/ABSA all re-run on
whatever units come back, cache hit or not -- exactly as they already do
today for freshly-collected units. That keeps this module out of
UnitAnalysisRecord's versioning/invalidation concerns entirely, and it is
cheap to do: re-scoring ~20-100 units locally is a matter of seconds, not
the 15-90s an Amazon.in/Reddit live collection costs, which is the actual
bottleneck this cache exists to skip.

EACH FUNCTION BELOW OPENS AND CLOSES ITS OWN SessionLocal() -- never accepts
one as a parameter. YouTube runs on its own worker thread
(demo.collect_live_units' ThreadPoolExecutor) concurrently with Reddit and
Amazon.in on the calling thread; SQLAlchemy Session objects are not
thread-safe, so a session must never be shared across that boundary.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable, Optional

from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db.load import insert_units
from src.db.models import CollectionStatusRecord, OpinionUnitRecord, SessionLocal, init_db
from src.preprocess.schema import OpinionUnit
from src.trust.constants import LIVE_CACHE_TTL_S


def opinion_unit_from_db_row(row: OpinionUnitRecord) -> OpinionUnit:
    """
    Reconstruct raw evidence from a persisted opinion_units row.

    Mirrors amazon_loader.opinion_unit_from_cache_dict's role (the shared
    cache reader) for a SQLAlchemy row instead of a JSONL dict. Sets ONLY
    the fields OpinionUnitRecord actually persists -- no analysis field
    (sentiment_label, fabrication_prob, ...) is set here; see this module's
    own docstring for why analysis is never cached.
    """
    return OpinionUnit(
        text=row.text,
        source=row.source,
        timestamp=row.timestamp,
        author_hash=row.author_hash,
        rating=row.rating,
        product_id=row.product_id,
        source_url=row.source_url,
        verified_purchase=row.verified_purchase,
        helpful_vote=row.helpful_vote,
        like_count=row.like_count,
        timestamp_inherited=bool(row.timestamp_inherited),
        video_sponsored=row.video_sponsored,
        transcript_passages=row.transcript_passages,
        transcript_dropped=row.transcript_dropped,
        sponsorship_disclosure=row.sponsorship_disclosure,
    )


# Evidence stored before a collector was fixed is never served again. A
# refresh only ADDS units (insert_units is idempotent, nothing is replaced),
# so without this a bad collection would stay attached to its product for
# good. Rows are ignored, not deleted, so this is reversible.
#   reddit: before the thread-relevance gate (reddit_opencli.thread_matcher),
#   live Reddit search pulled in threads that weren't about the product --
#   CONFIRMED 2026-09-28, a boAt speaker's evidence was r/TaylorSwift,
#   r/southpark and marine speaker-wire spam. Moved to 19:16 UTC after the
#   matcher was hardened (messy titles; words must sit together, not be
#   scattered through a long post).
#   youtube: before live videos had to NAME the product in their title
#   (youtube_loader.collect_for_product's `about`) -- any video carrying the
#   brand was accepted, so a boAt Stone 350 got comments from a Stone 1800
#   video and "review this next" request threads.
VALID_SINCE = {"reddit": datetime(2026, 9, 27, 19, 16, tzinfo=timezone.utc),
               "youtube": datetime(2026, 9, 27, 19, 19, tzinfo=timezone.utc)}


def _valid_since(source: str) -> Optional[datetime]:
    return VALID_SINCE.get(source)


def _load_persisted_units(product_id: str, source: str, session) -> list[OpinionUnit]:
    """Ordered by (collected_at, id), not left to the database's default row
    order -- this project treats identical-evidence-in/identical-output-out
    (NFR2) as load-bearing (see demo.py::_dedup_by_text's own docstring),
    and an unordered SELECT would make the returned list's order depend on
    physical row layout instead of collection history."""
    query = session.query(OpinionUnitRecord).filter_by(product_id=product_id, source=source)
    since = _valid_since(source)
    if since is not None:
        query = query.filter(OpinionUnitRecord.collected_at >= since)
    rows = query.order_by(OpinionUnitRecord.collected_at, OpinionUnitRecord.id).all()
    return [opinion_unit_from_db_row(r) for r in rows]


def _try_serve_from_cache(product_id: str, source: str) -> Optional[list[OpinionUnit]]:
    """
    None = never checked for this (product_id, source), or a DB error --
    treat as a miss, go collect live. A real list (possibly empty) = checked
    within LIVE_CACHE_TTL_S -- a genuine cache hit, including the case where
    a prior check confirmed nothing was there for this source.
    """
    try:
        init_db()
        session = SessionLocal()
        try:
            status = session.get(CollectionStatusRecord, (product_id, source))
            if status is None:
                return None
            age_s = (datetime.now(timezone.utc) - status.collected_at).total_seconds()
            if age_s > LIVE_CACHE_TTL_S:
                return None
            since = _valid_since(source)
            if since is not None and status.collected_at < since:
                return None  # collected by the old collector: collect again
            return _load_persisted_units(product_id, source, session)
        finally:
            session.close()
    except Exception:  # noqa: BLE001 -- fail-soft, see module docstring
        return None


def _mark_collected_fail_soft(product_id: str, source: str) -> None:
    """
    Records that a live attempt just ran for this (product_id, source),
    whether or not it found anything -- see CollectionStatusRecord's own
    docstring for why a confirmed-empty result must still count as checked,
    or a quiet source would pay its full collection cost on every view,
    forever.
    """
    try:
        init_db()
        session = SessionLocal()
        try:
            now = datetime.now(timezone.utc)
            stmt = pg_insert(CollectionStatusRecord).values(
                product_id=product_id, source=source, collected_at=now,
            )
            stmt = stmt.on_conflict_do_update(
                index_elements=["product_id", "source"],
                set_={"collected_at": stmt.excluded.collected_at},
            )
            session.execute(stmt)
            session.commit()
        finally:
            session.close()
    except Exception:  # noqa: BLE001 -- fail-soft, see module docstring
        pass


def _revalidate(fresh_units: list[OpinionUnit], source: str, session) -> None:
    """A unit stored before VALID_SINCE that the fixed collector found AGAIN
    is real evidence: insert_units skips it as already stored, so re-date it
    here or VALID_SINCE would hide it along with the junk."""
    since = _valid_since(source)
    if since is None or not fresh_units:
        return
    from src.db.load import text_hash, unit_to_row

    ids = [unit_to_row(u, text_hash(u))["id"] for u in fresh_units]
    (session.query(OpinionUnitRecord)
     .filter(OpinionUnitRecord.id.in_(ids), OpinionUnitRecord.collected_at < since)
     .update({OpinionUnitRecord.collected_at: datetime.now(timezone.utc)}, synchronize_session=False))


def _merge_and_reload(product_id: str, source: str,
                       fresh_units: list[OpinionUnit]) -> list[OpinionUnit]:
    """
    Persists fresh_units (via load.insert_units -- already fully idempotent,
    unmodified) then re-reads the FULL accumulated set for this
    (product_id, source), so the caller sees old + new, never a shrunk
    snapshot even if this particular live fetch's top-N happens to be
    smaller than what was already known. Falls back to fresh_units directly
    on any DB error, per this module's fail-soft contract -- a persistence
    failure must not cost the units this call already collected.
    """
    try:
        init_db()
        session = SessionLocal()
        try:
            insert_units(fresh_units, session)
            _revalidate(fresh_units, source, session)
            session.commit()
            return _load_persisted_units(product_id, source, session)
        finally:
            session.close()
    except Exception:  # noqa: BLE001 -- fail-soft, see module docstring
        return fresh_units


def get_or_refresh(product_id: str, source: str,
                    collect_fn: Callable[[], list[OpinionUnit]]) -> list[OpinionUnit]:
    """
    The one staleness-check-then-collect-or-load function for exactly one
    source. `collect_fn` is a zero-arg thunk so every call site can close
    over whatever it needs (product_id/title/brand for reddit/amazon/
    youtube; video_ids/product_id/video_meta for youtube_transcript)
    without this function needing to know each source's own collector
    signature.
    """
    cached = _try_serve_from_cache(product_id, source)
    if cached is not None:
        return cached

    fresh_units = collect_fn()
    _mark_collected_fail_soft(product_id, source)
    if not fresh_units:
        return []
    return _merge_and_reload(product_id, source, fresh_units)
