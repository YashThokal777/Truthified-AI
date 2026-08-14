"""
Live, cross-source collection for an arbitrary product name -- no database,
no pre-existing data/meta_cache.jsonl entry required.

WHAT THIS IS FOR
    demo.py's --live flag: a product an audience names on the spot, not one
    of the products already in the batch-built corpus. Only two of this
    project's four collectors can run ad hoc against a free-text query:

        YouTube  official Data API. youtube_loader.collect_for_product(
                 client, product_id, query) already takes an arbitrary query
                 -- built for the batch corpus, reused unchanged here.
        Reddit   OpenCLI browser-session. reddit_opencli.collect_for_product(
                 product_id, query) has the identical shape, built for this.

    Amazon and Flipkart are NOT here. Both are static HuggingFace snapshots
    over a fixed, hand-mapped product list -- see flipkart_loader.py's header,
    which records that no live Amazon India or Flipkart review API/dataset
    exists at all. There is nothing to call live for either.

    So a live assessment runs on Reddit + YouTube only. That is a narrower
    evidence base than the batch corpus, not a broken one: f4 (Cross-Platform
    Agreement) only ever required >= 2 sources, "not specifically Reddit" --
    see reddit_loader.py's own docstring -- and Reddit + YouTube satisfies
    that the same way Amazon + YouTube does for the batch corpus.

f3 IS WIRED IN, NOT JUST f2/f4/f5/f6
    After YouTube comments are collected, their video ids are looked up live
    via youtube_video_meta.fetch_video_meta() -- the same official
    paidProductPlacementDetails.hasPaidProductPlacement declaration the batch
    corpus uses -- and handed to sponsorship.apply_sponsorship() as an
    in-memory cache. No disk cache needed for a one-off product; nothing here
    touches data/youtube_video_cache.jsonl.

REFUSAL IS EXPECTED AND CORRECT FOR OBSCURE PRODUCTS
    compute_trust_score()'s refusal gate (N_MIN=20 total credible units,
    >= 10 in at least one source) is not relaxed here. A product with too
    little live Reddit/YouTube discussion legitimately returns INSUFFICIENT
    EVIDENCE -- that is the system working as designed, not a live-mode bug.
    Well-known products clear it comfortably: a live test on two India-demo
    products pulled 42 and 104 Reddit units alone (2026-08-09).

f5 IS USUALLY UNAVAILABLE FOR THE REDDIT SIDE, AND THAT IS CORRECT
    `opencli reddit read` returns no per-comment timestamp, so every comment
    carries its parent post's and sets `timestamp_inherited` (schema.py).
    f5 excludes those units, which normally leaves the reddit source under
    F5_SRC_MIN and drops it from the factor. The alternative is not a better
    f5, it is a fabricated one: 25 comments sharing one timestamp are 25
    arrivals in zero seconds, and burstiness reads that as a review campaign.
    YouTube comments have real per-comment timestamps and are unaffected.

f1 Authenticity stays disabled here exactly as it is for the batch corpus
    (E9b: the retrained detector measured ROC-AUC 0.550 [0.419, 0.681] on
    this domain -- chance). Nothing about live collection changes that
    finding, so nothing here re-enables it.

LATENCY -- this is real network I/O, not a cache read
    Budget 30-90s for a typical query: Reddit is throttled at
    reddit_opencli.REQUEST_SLEEP (2s between calls, several calls per post),
    YouTube is bound by its own REQUEST_SLEEP plus API round-trips. Callers
    should tell the user this is happening, not go silent.
"""

from __future__ import annotations

import re
from typing import Optional

from src.collect.reddit_loader import _dedup_key
from src.preprocess.schema import OpinionUnit


def _synthetic_product_id(name: str) -> str:
    """A stable, readable id for a product with no catalogue entry. Not
    globally unique the way a real parent_asin is -- fine here, since a live
    assessment is scored in memory and never joined against another run."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return f"LIVE-{slug[:40]}" if slug else "LIVE-unknown"


def _brand_guess(name: str) -> Optional[str]:
    """First token of the typed query, used as the brand for YouTube's
    relevance check.

    Not a real brand lookup, and it does not need to be. video_is_relevant()
    accepts a video on ANY ONE of model number / brand / two distinctive title
    words, and this path previously passed brand=None -- leaving a two-word
    query like "sony headphones" to clear the two-word bar alone. 'Sony
    WH-1000XM5 Review' matches only 'sony', so it scored 1, was rejected as
    off-topic, and the product lost YouTube entirely: one source, no f4, and a
    refusal on a product with plenty of real coverage. A wrong guess costs one
    permissive check that was already permissive by design; no guess costs the
    second source. See youtube_loader.video_is_relevant on which direction to
    err in.
    """
    parts = name.strip().split()
    return parts[0] if parts else None


def collect_live(name: str) -> tuple[str, list[OpinionUnit], dict, list[str]]:
    """
    Collect opinion units for a free-text product name from Reddit + YouTube.

    Returns (product_id, units, youtube_video_meta_cache, failures). The caller
    runs sentiment/credibility/fake_detect/sponsorship/absa itself, exactly as
    demo.py's assess() does for database-backed products -- this function only
    collects, so both paths visibly share one intelligence pipeline rather than
    growing a second one.

    Never raises on a single source's failure: a broken Reddit session or an
    exhausted YouTube quota should degrade to "fewer sources", not crash the
    whole live lookup.

    `failures` is how the caller tells the two zero-unit cases apart. An empty
    list plus no failures means the product genuinely has no discussion; an
    empty list plus two failures means this machine could not reach either
    source. Both used to print "No live opinion units found", which on a demo
    reads as a verdict about the product when it is a verdict about the .env
    file.
    """
    product_id = _synthetic_product_id(name)
    units: list[OpinionUnit] = []
    video_meta: dict = {}
    failures: list[str] = []

    print(f"  [live] Reddit: searching {name!r}...")
    try:
        from src.collect.reddit_opencli import collect_for_product as reddit_collect

        reddit_units, reddit_error = reddit_collect(product_id, name)
        if reddit_error:
            failures.append(f"Reddit: {reddit_error}")
        units.extend(reddit_units)
        print(f"  [live] Reddit: {len(reddit_units)} units")
    except Exception as e:  # noqa: BLE001 - one source's failure must not sink the other
        print(f"  [live] Reddit collection failed: {type(e).__name__}: {e}")
        failures.append(f"Reddit: {type(e).__name__}: {e}")

    print(f"  [live] YouTube: searching {name!r}...")
    try:
        from src.collect.youtube_loader import (
            collect_for_product as youtube_collect,
            get_youtube_client,
        )
        from src.collect.youtube_video_meta import fetch_video_meta, video_id_from_url

        client = get_youtube_client()
        youtube_units = youtube_collect(client, product_id, name,
                                        product_title=name,
                                        brand=_brand_guess(name))
        units.extend(youtube_units)
        print(f"  [live] YouTube: {len(youtube_units)} units")

        video_ids = sorted({
            vid for u in youtube_units
            if (vid := video_id_from_url(u.source_url))
        })
        if video_ids:
            print(f"  [live] YouTube: checking sponsorship declaration on "
                  f"{len(video_ids)} video(s)...")
            video_meta = fetch_video_meta(video_ids, client=client)
    except Exception as e:  # noqa: BLE001
        print(f"  [live] YouTube collection failed: {type(e).__name__}: {e}")
        failures.append(f"YouTube: {type(e).__name__}: {e}")

    units = _dedup_by_text(units)
    return product_id, units, video_meta, failures


def _dedup_by_text(units: list[OpinionUnit]) -> list[OpinionUnit]:
    """Drop repeated text, the same way the batch drivers do.

    Both batch collectors dedup on _dedup_key ONE LEVEL UP from
    collect_for_product, which only ever dedups on post/comment id. This
    function is a third driver, so it has to do that job too or it silently
    doesn't happen: a Reddit crosspost returns the same selftext and the same
    comment bodies under two different post ids, and both survive an id-only
    check. That inflates the credible count against N_MIN=20, so a product can
    clear the refusal gate on duplicated evidence and collect an inflated f6
    for it -- the one direction the gate exists to prevent.
    """
    seen: set = set()
    out: list[OpinionUnit] = []
    dropped = 0
    for u in units:
        key = _dedup_key(u.text or "")
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        out.append(u)
    if dropped:
        print(f"  [live] dropped {dropped} duplicate unit(s)")
    return out
