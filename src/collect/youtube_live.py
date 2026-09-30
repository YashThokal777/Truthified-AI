"""
Live, in-memory YouTube collection for one assessment -- this function
itself has no cache or database of its own, and still has no disk
video-meta cache: every CALL searches and checks sponsorship declarations
fresh. Same shape as src/collect/reddit_live.py and
src/collect/amazon_in_live.py; read reddit_live.py's docstring for the
reasoning this one only summarises, including the 2026-09-05 correction
about caching now living one layer up, in src/db/collection_cache.py, not
inside this function -- callers now skip calling this function at all on a
cache hit, rather than this function itself doing anything differently.

VIDEO SPONSORSHIP META IS RETURNED IN-MEMORY, NOT MERGED TO DISK
    f3 (Sponsorship Independence) is computed by
    `src.intelligence.sponsorship.apply_sponsorship(units, cache=video_meta)`
    -- the caller (demo.collect_live_units) passes the dict this module
    returns directly as the cache override, instead of relying on
    apply_sponsorship()'s default disk-cache read. Nothing here touches
    `data/youtube_video_cache.jsonl`; that file remains in use only by
    src/eval/score_corpus.py's offline batch scoring.

WHY collect_for_product/get_youtube_client ARE IMPORTED AT MODULE LEVEL
    So ensure_youtube_collected can be exercised the way
    reddit_live.ensure_reddit_collected already is in tests/test_reddit_live.py
    -- patch("src.collect.youtube_live.collect_for_product", ...) only works
    if that name is bound on THIS module, not re-imported fresh inside the
    function on every call.
"""

from __future__ import annotations

import logging

from src.collect.youtube_loader import (
    build_search_query,
    collect_for_product,
    get_youtube_client,
)
from src.collect.youtube_video_meta import fetch_video_meta, video_id_from_url

logger = logging.getLogger(__name__)


def ensure_youtube_collected(product_id: str, title: str, brand: str | None) -> tuple[list, dict]:
    """
    Search YouTube for this product right now and return (units, video_meta)
    -- video_meta is each collected video's sponsorship-declaration lookup,
    for direct use as sponsorship.apply_sponsorship's cache override.

    Never raises. A dead client or an exhausted quota degrades this call to
    a no-op, same contract as reddit_live/amazon_in_live's collectors.
    """
    if not title:
        return [], {}

    author_channel_ids: dict[str, str] = {}
    try:
        client = get_youtube_client()
        # Search on a review-biased query (brand + model + "review"), not the
        # raw catalogue title -- the batch loader (youtube_loader.main) has
        # done this since build_search_query was written; this live path was
        # searching "OnePlus 12R" verbatim instead of "OnePlus 12R review" and
        # returning whatever ranked best for the bare product name (unboxings,
        # ads, unrelated uploads mentioning the model in passing), not
        # specifically review content.
        query = build_search_query(title, brand)
        from src.collect.reddit_opencli import thread_matcher

        units = collect_for_product(client, product_id, query,
                                    product_title=title, brand=brand,
                                    author_channel_ids=author_channel_ids,
                                    about=thread_matcher(title, brand))
    except Exception as e:  # noqa: BLE001 - a page view must not 500 on this
        logger.warning("live youtube collection raised for %s: %s: %s",
                        product_id, type(e).__name__, e)
        return [], {}

    video_meta: dict = {}
    if units:
        # Sponsorship declarations for this product's videos -- best-effort:
        # a failure here must not cost the comments already collected above.
        try:
            video_ids = sorted({
                vid for u in units if (vid := video_id_from_url(u.source_url))
            })
            if video_ids:
                video_meta = fetch_video_meta(video_ids, client=client)
        except Exception as e:  # noqa: BLE001 - sponsorship meta is best-effort
            logger.warning("live video-meta fetch failed for %s: %s: %s",
                            product_id, type(e).__name__, e)

        # Attach author signals (channel age) directly onto the units they
        # belong to -- see author_profiles.py's own docstring. Unlike
        # Reddit's per-author lookup, channels.list is batched (50 ids/call)
        # so this has no per-pass cap. Best-effort: one failure must not cost
        # the units already collected.
        if author_channel_ids:
            from src.collect.author_profiles import get_youtube_profiles

            try:
                by_author: dict[str, list] = {}
                for u in units:
                    by_author.setdefault(u.author_hash, []).append(u)
                profiles = get_youtube_profiles(list(author_channel_ids.values()), client=client)
                for author_hash, channel_id in author_channel_ids.items():
                    profile = profiles.get(channel_id)
                    if not profile:
                        continue
                    for u in by_author.get(author_hash, []):
                        u.account_age_days = profile.get("account_age_days")
            except Exception as e:  # noqa: BLE001 - author profiling is best-effort
                logger.warning("author profile lookup failed for %s: %s: %s",
                                product_id, type(e).__name__, e)

    logger.info("live youtube: %d unit(s) for %s", len(units), product_id)
    return units, video_meta
