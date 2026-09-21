"""
Simple 24h file cache for Amazon.in product-detail spec sheets
(src.collect.amazon_in_opencli.fetch_product_details), keyed by ASIN.

WHY NOT src.db.collection_cache
    That module's shape is OpinionUnit-specific (a list of review rows per
    (product_id, source)); a spec sheet is one structured document per ASIN,
    a different shape entirely, and forcing it through the same table would
    mean inventing a fake OpinionUnit to carry it. This mirrors this
    project's existing plain-file caches instead (data/*.jsonl -- meta_cache,
    flipkart_cache, sentiment_cache, ...), reusing the same TTL
    (src.trust.constants.LIVE_CACHE_TTL_S) the review path uses, without a
    schema change.

FAIL-SOFT: any read/write error is swallowed and treated as a cache miss --
same contract as collection_cache.py, for the same reason: a missing cache
must cost latency, never break the assessment.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.trust.constants import LIVE_CACHE_TTL_S

CACHE_PATH = Path(__file__).resolve().parents[2] / "data" / "amazon_specs_cache.jsonl"


def _load_all() -> dict:
    if not CACHE_PATH.exists():
        return {}
    out: dict = {}
    try:
        with CACHE_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    out[row["asin"]] = row
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue
    except OSError:
        return {}
    return out


def get_cached(asin: str) -> Optional[dict]:
    """The cached `details` dict for `asin` if it was written within
    LIVE_CACHE_TTL_S, else None -- None means both "never cached" and
    "cached but stale," which is all a caller needs to decide to re-fetch."""
    row = _load_all().get(asin)
    if row is None:
        return None
    try:
        cached_at = datetime.fromisoformat(row["cached_at"])
    except (KeyError, ValueError, TypeError):
        return None
    if (datetime.now(timezone.utc) - cached_at).total_seconds() > LIVE_CACHE_TTL_S:
        return None
    return row.get("details")


def put_cached(asin: str, details: dict) -> None:
    try:
        rows = _load_all()
        rows[asin] = {
            "asin": asin,
            "cached_at": datetime.now(timezone.utc).isoformat(),
            "details": details,
        }
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with CACHE_PATH.open("w", encoding="utf-8") as f:
            for row in rows.values():
                f.write(json.dumps(row) + "\n")
    except OSError:
        pass
