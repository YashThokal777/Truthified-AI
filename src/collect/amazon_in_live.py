"""
Live, in-memory Amazon.in collection for one assessment -- this function
itself has no cache or database of its own: every CALL searches fresh. Same
shape as src/collect/reddit_live.py; read that module's docstring for the
reasoning this one only summarises, including the 2026-09-05 correction
about caching now living one layer up, in src/db/collection_cache.py, not
inside this function.
"""

from __future__ import annotations

import logging

from src.collect.amazon_in_opencli import collect_for_query

logger = logging.getLogger(__name__)


def ensure_amazon_in_collected(product_id: str, title: str, brand: str | None,
                                asin: str | None = None) -> list:
    """
    Search amazon.in for this product right now and return whatever is
    found, in memory. Empty list if there's no title to search on, the
    search itself failed, or it succeeded but found nothing.

    `asin` -- forwarded to collect_for_query, see its own docstring. Set
    when the caller already resolved this product to one specific Amazon.in
    listing (a /api/resolve candidate the user picked); skips a redundant
    re-search and cannot converge on a different listing than the one shown.

    Never raises. A dead OpenCLI session, opencli not installed, or any
    collection error degrades this call to a no-op -- a live assessment must
    still render whatever Reddit/YouTube evidence the product has.
    """
    if not title:
        return []

    query = f"{brand} {title}".strip() if brand and brand.lower() not in title.lower() else title
    try:
        units, error = collect_for_query(product_id, query, asin=asin)
    except Exception as e:  # noqa: BLE001 - a page view must not 500 on this
        logger.warning("live amazon.in collection raised for %s: %s: %s",
                        product_id, type(e).__name__, e)
        return []

    if error is not None:
        logger.warning("amazon.in search failed for %s: %s", product_id, error)
        return []

    logger.info("live amazon.in: %d unit(s) for %s", len(units), product_id)
    return units
