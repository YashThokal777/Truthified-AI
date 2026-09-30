"""
Live, in-memory Reddit collection for one assessment -- this function itself
has no cache or database of its own: every CALL searches fresh, exactly like
Amazon.in and YouTube's live paths.

WHAT THIS IS FOR
    Reddit as a fourth source, live, through Agent Reach/OpenCLI -- the same
    mechanism the batch sweep (reddit_opencli.py's own `main()`) uses.
    Called from demo.collect_live_units, which both demo.py and the API
    share -- see src/api/main.py's module docstring on why there is exactly
    one scoring path. Adding this here, instead of separately in each, is
    what keeps that guarantee covering WHICH sources a product has, not just
    how the units it already has get scored.

WHY NOTHING IS CACHED IN THIS FUNCTION SPECIFICALLY
    An OpenCLI collection is throttled browser-session scraping, not an API
    call -- real wall-clock time, not milliseconds (budget 15-90s). This
    function still pays that cost every time it is actually called; what
    changed 2026-09-05 is that its CALLERS (collect_live_units,
    _assess_events) no longer call it unconditionally -- see
    src/db/collection_cache.py's get_or_refresh, which now wraps this
    function and skips calling it at all when a fresher-than-24h result is
    already in Postgres. The caching decision lives one layer up rather
    than here, so this function's own contract (always search live when
    invoked) stays simple and unchanged.
"""

from __future__ import annotations

import logging

from src.collect.reddit_loader import build_query
from src.collect.reddit_opencli import collect_for_product, thread_matcher

logger = logging.getLogger(__name__)


def ensure_reddit_collected(product_id: str, title: str, brand: str | None) -> list:
    """
    Search Reddit for this product right now and return whatever is found,
    in memory. Empty list if there's no title to search on, the search
    itself failed, or it succeeded but found nothing.

    Never raises. A dead OpenCLI session, opencli not installed, or any
    collection error degrades this call to a no-op -- a live assessment must
    still render the Amazon.in/YouTube evidence, exactly as it did before
    Reddit existed as a source.
    """
    if not title:
        return []

    query = build_query(title, brand)
    author_names: dict[str, str] = {}
    try:
        units, error = collect_for_product(product_id, query, author_names=author_names,
                                           about=thread_matcher(title, brand))
    except Exception as e:  # noqa: BLE001 - a page view must not 500 on this
        logger.warning("live reddit collection raised for %s: %s: %s",
                        product_id, type(e).__name__, e)
        return []

    if error is not None:
        logger.warning("reddit search failed for %s: %s", product_id, error)
        return []

    # Attach author signals (account age, karma) directly onto the units
    # they belong to, up to MAX_AUTHOR_LOOKUPS_PER_PASS -- see
    # author_profiles.py's own docstring for why the cap exists. Best-effort:
    # one author's lookup failing must not cost the units already collected.
    if units and author_names:
        from src.collect.author_profiles import (
            MAX_AUTHOR_LOOKUPS_PER_PASS, get_reddit_profile,
        )

        by_author: dict[str, list] = {}
        for u in units:
            by_author.setdefault(u.author_hash, []).append(u)

        try:
            for author_hash, username in list(author_names.items())[:MAX_AUTHOR_LOOKUPS_PER_PASS]:
                profile = get_reddit_profile(username)
                if not profile:
                    continue
                for u in by_author.get(author_hash, []):
                    u.account_age_days = profile.get("account_age_days")
                    u.author_karma = profile.get("author_karma")
        except Exception as e:  # noqa: BLE001 - author profiling is best-effort
            logger.warning("author profile lookup failed for %s: %s: %s",
                            product_id, type(e).__name__, e)

    logger.info("live reddit: %d unit(s) for %s", len(units), product_id)
    return units
