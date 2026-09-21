"""
Cross-phrasing product identity, so two searches for what a person means as
the same product resolve to the SAME live assessment instead of two
unrelated ones.

WHY THIS EXISTS
    demo.mint_ephemeral_product's own docstring used to accept, as a plain
    limitation, that "two different phrasings of the same product mint two
    different ids" -- there is no product catalogue left to fuzzy-match a
    second phrasing against, so every query became a fresh ephemeral id.

    Requested directly, 2026-09-16, after exactly that happened live:
    typing "poco x5 pro" resolved to a real Amazon.in candidate and scored
    normally; minutes later, "Xiaomi poco x5 pro" minted a SECOND,
    unrelated id, because ITS live Amazon.in search (confirmed live)
    returned six charger/case listings instead of the phone -- Amazon's
    own search ranking, not a bug here -- so /api/resolve's own accessory
    filter correctly rejected all of them, the frontend fell through to a
    raw, ASIN-less mint, and that second assessment collected almost
    nothing and refused to score. Two searches for the same product should
    not silently repeat the full live collection, let alone land on worse
    evidence than the first search already found.

WHAT THIS DOES, AND WHY IT WORKS ON THE REAL CASE ABOVE
    A small, file-backed registry of (product_id, title, minted_at),
    mirroring this project's other lightweight JSONL caches (amazon_specs_
    cache.py, web_specs.py's own cache). Before minting a NEW id for a
    query, every entry minted within LIVE_CACHE_TTL_S (24h -- the same
    window the collection cache and the Amazon/GSMArena spec caches
    already use) is scored against the query with matcher.similarity.

    The stored `title` is whatever string the caller actually minted
    with -- for a query resolved through /api/resolve's candidate
    confirmation, that is the CANDIDATE'S real Amazon.in listing title,
    not the user's typed words. This matters: measured live,
    similarity("poco x5 pro", "Xiaomi poco x5 pro") is only 0.50 -- raw
    query text alone would NOT have caught the real case above. But
    similarity("Xiaomi poco x5 pro", "X5 Pro 5G (Horizon Blue, 256 GB) (8
    GB RAM)") -- the real Amazon title "poco x5 pro" was confirmed
    against -- is 0.90. Comparing a new raw query against the RICH title
    an earlier query already resolved to is what makes the match work.

    The threshold is SIM_MATCH (0.82, tuned for >=0.85 precision on 200
    hand-labelled pairs, E4) -- the same confident bar resolve_query
    already requires before accepting a match outright, not the looser
    "grey" tier (0.75-0.82) that normally goes to a human to confirm. A
    wrong SILENT merge here would show one product's reviews under a
    different product's name with no confirmation step to catch it, which
    is a worse failure than the one being fixed -- so unmatched is the
    safe default, not a fallback that tries harder to force one. The same
    threshold's own model-tier and brand-conflict vetoes (see matcher.py)
    apply for free: "Galaxy S24" (0.40 against "Galaxy S24 Ultra",
    confirmed live) never silently reuses an Ultra's cache.

FAIL-SOFT: any read/write error is swallowed and treated as "no match" --
same contract as this project's other file caches. Losing this registry
costs a re-collection, never a wrong merge and never a crash.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.trust.constants import LIVE_CACHE_TTL_S, SIM_MATCH

CACHE_PATH = Path(__file__).resolve().parents[2] / "data" / "product_identity_cache.jsonl"


def _load_all() -> dict:
    try:
        with CACHE_PATH.open("r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        return {r["product_id"]: r for r in rows if isinstance(r, dict) and "product_id" in r}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_all(rows: dict) -> None:
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with CACHE_PATH.open("w", encoding="utf-8") as f:
            for row in rows.values():
                f.write(json.dumps(row) + "\n")
    except OSError:
        pass


def find_existing(query: str) -> Optional[tuple[str, str]]:
    """The (product_id, title) of an already-minted entry this query is
    confidently the same product as, or None. Ties broken by highest
    score. Never raises -- a lookup failure costs a re-collection, never
    a crash on the search path."""
    query = (query or "").strip()
    if not query:
        return None
    try:
        from src.api.services import _KNOWN_BRANDS
        from src.resolve.matcher import similarity

        now = datetime.now(timezone.utc)
        best: Optional[tuple[float, dict]] = None
        for row in _load_all().values():
            try:
                minted_at = datetime.fromisoformat(row["minted_at"])
            except (KeyError, TypeError, ValueError):
                continue
            if (now - minted_at).total_seconds() > LIVE_CACHE_TTL_S:
                continue
            title = row.get("title") or ""
            if not title:
                continue
            score = similarity(query, title, known_brands=_KNOWN_BRANDS)
            if score >= SIM_MATCH and (best is None or score > best[0]):
                best = (score, row)
        if best:
            return best[1]["product_id"], best[1]["title"]
    except Exception:  # noqa: BLE001 -- degrade to "no match", never break a search
        pass
    return None


def remember(product_id: str, title: str) -> None:
    """Record (or refresh) a minted id so a later, differently-phrased
    query for the same product can find it instead of minting a second
    one. Refreshing on repeat use keeps an actively-searched product
    eligible, the same 'still fresh' rule the collection cache itself
    applies to a source collected again within its own window."""
    try:
        rows = _load_all()
        rows[product_id] = {"product_id": product_id, "title": title,
                            "minted_at": datetime.now(timezone.utc).isoformat()}
        _save_all(rows)
    except Exception:  # noqa: BLE001 -- never break a search over bookkeeping
        pass
