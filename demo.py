"""
End-to-end CLI demo for Truthified AI.

Usage:
    python demo.py "noise buds vs202"   # live query, no database needed

Every assessment searches Amazon.in, Reddit and YouTube for whatever string
is typed and scores it in memory; there is still no product catalogue.
Flipkart has no live query path at all (a static HuggingFace snapshot over a
fixed, hand-mapped product list, see flipkart_loader.py's header) and so is
not part of a live assessment.

CORRECTION, 2026-09-05: this used to say "nothing is persisted anywhere."
That stopped being true the moment src/db/collection_cache.py shipped --
each source's raw evidence is now persisted to Postgres and reused for up to
LIVE_CACHE_TTL_S (24h) before a source is re-collected, so a repeat view of
the same product within a day is a fast database read, not a fresh 15-90s
OpenCLI/API round trip, and a refresh after that window MERGES newly-found
units into what's already known rather than replacing it. See
collect_live_units' own docstring below for exactly what changed.

Takes 30-90s on a cache miss; a product with too little live discussion
correctly reports INSUFFICIENT EVIDENCE rather than guessing.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from sqlalchemy import func

from src.db.models import OpinionUnitRecord
from src.preprocess.schema import OpinionUnit
from src.trust.score import compute_trust_score, explain


def mint_ephemeral_product(query: str, check_existing: bool = True) -> tuple[str, str]:
    """
    (product_id, title) for a query. A pure function of the string ONLY
    when src.resolve.identity_cache has no confident match for it -- see
    that module's own docstring for why a second, differently-phrased
    query for the same product ("Xiaomi poco x5 pro" after "poco x5 pro")
    now reuses the FIRST query's id instead of minting a second, unrelated
    one (confirmed live to otherwise land on much worse evidence, not just
    a redundant re-collection). Below that module's confidence bar, or on
    any lookup failure, this still mints fresh exactly as before -- e.g.
    "sony wh1000xm5" vs "sony wh-1000xm5" can still mint two ids if they
    don't happen to clear it against whatever title is on record.

    check_existing=False skips ONLY the lookup, not the write -- still
    remembers the fresh (product_id, title) so a LATER, separate query can
    still find and reuse it. Added 2026-09-23 for /api/resolve's own
    per-candidate minting loop: each candidate there already IS a specific,
    ASIN-backed Amazon.in listing, not an ambiguous typed phrase, so there
    is nothing to disambiguate -- and running the fuzzy lookup anyway was
    actively harmful. CONFIRMED LIVE (synthetic repro, real code path):
    searching "raspberry pi" minted "Raspberry Pi 5 8GB Model B..." for the
    first candidate, remembered it, then the SECOND candidate --
    "Raspberry Pi 5 4GB Model B..." -- was minted a few lines later in the
    same loop and found the first one via identity_cache (capacity numbers
    are deliberately non-identifying to matcher.similarity, so the two
    titles scored >= SIM_MATCH against each other). The 4GB candidate
    silently took the 8GB one's product_id AND its title, so the user saw
    two identical-looking cards and clicking either started the same
    assessment -- collapsing exactly the product-line diversity
    _RESOLVE_SEARCH_DEPTH/_RESOLVE_MAX_CANDIDATES exist to surface. The
    cross-request reuse this cache is FOR (a later, separate query for
    "Xiaomi poco x5 pro" finding an earlier resolved "poco x5 pro") is
    unaffected: that mint is its own request, still calls this with the
    default check_existing=True.
    """
    from src.resolve import identity_cache

    if check_existing:
        existing = identity_cache.find_existing(query)
        if existing:
            identity_cache.remember(*existing)  # refresh: keep it eligible while it's in active use
            return existing

    slug = _slugify(query)
    product_id = f"LIVE-{slug[:40]}" if slug else "LIVE-unknown"
    title = query.strip()
    identity_cache.remember(product_id, title)
    return product_id, title


def collect_live_units(product_id: str, title: str, brand: str | None = None,
                       asin: str | None = None) -> tuple[list[OpinionUnit], dict]:
    """
    The one collection path -- Amazon.in + Reddit + YouTube (+ its
    transcripts), concatenated and deduplicated -- used by both this
    module's own assess_live() and src/api/main.py's _assess_events. See
    src/api/main.py's module docstring on why there is exactly one scoring
    path: this is now also exactly one COLLECTION path, so "which sources
    does a product have" cannot drift between the CLI and the API either.

    CORRECTION, 2026-09-05: each source now goes through
    src.db.collection_cache.get_or_refresh, which serves already-persisted
    Postgres evidence for a source collected within the last
    LIVE_CACHE_TTL_S instead of re-running its live search, and merges any
    newly-found units into what's already known on a refresh -- see that
    module's own docstring for the full contract, including its fail-soft
    behaviour if Postgres itself is unreachable (this function's own
    behaviour is then identical to before this change: always live,
    nothing persisted). src/api/main.py's _assess_events calls
    get_or_refresh directly rather than through this function, since it
    needs per-source SSE progress events this function doesn't expose --
    both call sites use the SAME get_or_refresh so caching behaviour cannot
    drift between them either.

    `asin` pins Amazon.in to the exact listing the user picked (see
    amazon_in_live.ensure_amazon_in_collected); None searches by title.

    `brand` is guessed from the first token of `title` if not given -- not a
    real brand lookup, and it does not need to be (see reddit_live.py's
    build_query and youtube_loader.video_is_relevant on why a permissive
    guess costs less than no guess at all).

    Returns (units, video_meta) -- video_meta is YouTube's sponsorship-
    declaration lookup for these units' videos, empty {} if there are none
    OR if YouTube was served from cache this call (see below);
    sponsorship.apply_sponsorship(units, cache=video_meta) is unaffected
    either way, since it never overwrites a unit's already-resolved
    video_sponsored value, and a cache-hit unit already carries one.

    YOUTUBE RUNS CONCURRENTLY WITH REDDIT+AMAZON.IN, NOT ALL THREE AT ONCE.
    Requested directly, after checking: all three collecting one after
    another meant a slow Reddit search left Amazon.in and YouTube idle for
    no reason, since all three are independent I/O. But Reddit and
    Amazon.in are NOT independent of each other the way YouTube is -- both
    drive OpenCLI's Browser Bridge (one local daemon, one Chrome extension
    connection; src/collect/reddit_opencli.py and amazon_in_opencli.py's own
    docstrings, "part of Agent Reach, browser-session backend"), and that
    bridge's own CHANGELOG documents real races around concurrent session/
    tab-group creation (coalesced connects in 1.7.21, serialized tab-group
    creation in 1.8.1, a duplicate-tab-group fix in 1.8.3) -- concurrent
    leases can still converge onto the SAME tab group rather than staying
    isolated. Firing Reddit and Amazon.in at the bridge simultaneously risks
    one collector reading the other's page mid-navigation, which would
    silently corrupt evidence rather than just fail to speed anything up --
    a materially worse outcome than staying sequential. YouTube never
    touches the bridge (a plain Google API key over HTTPS), so it carries
    none of that risk and runs on its own thread the whole time.

    Every `ensure_*_collected` function is documented never to raise (a dead
    session or API error degrades to an empty list), so `.result()` here is
    not expected to propagate an exception from a worker thread.
    get_or_refresh carries the same never-raise contract for the same
    reason (see its own docstring's fail-soft section).

    RESULTS ARE STILL GATHERED IN A FIXED ORDER (reddit, then amazon.in,
    then youtube) regardless of which thread actually finishes first.
    `_dedup_by_text` below keeps the FIRST duplicate text it sees and drops
    the rest, and NFR2 requires identical evidence to reproduce identical
    output; if the gather order tracked real completion order instead, a
    network-timing fluke could decide which of two cross-platform
    duplicates survives, silently, run to run.

    `_youtube_video_meta` is written only inside the YouTube worker thread,
    and only read here after `youtube_future.result()` has returned -- that
    call already blocks until the thread is done, so the read below has a
    guaranteed happens-after relationship with the write and needs no
    separate lock.
    """
    from concurrent.futures import ThreadPoolExecutor

    from src.collect.amazon_in_live import ensure_amazon_in_collected
    from src.collect.reddit_live import ensure_reddit_collected
    from src.collect.youtube_live import ensure_youtube_collected
    from src.db.collection_cache import get_or_refresh

    if brand is None:
        parts = title.strip().split()
        brand = parts[0] if parts else None

    _youtube_video_meta: dict = {}

    def _collect_youtube() -> list[OpinionUnit]:
        yt_units, yt_meta = ensure_youtube_collected(product_id, title, brand)
        _youtube_video_meta["value"] = yt_meta
        return yt_units

    with ThreadPoolExecutor(max_workers=1) as youtube_pool:
        youtube_future = youtube_pool.submit(
            get_or_refresh, product_id, "youtube", _collect_youtube)

        # Sequential on purpose -- see the docstring above on why these two
        # specifically cannot share this generator's thread with each
        # other, only with YouTube.
        reddit_units = get_or_refresh(product_id, "reddit",
            lambda: ensure_reddit_collected(product_id, title, brand))
        amazon_units = get_or_refresh(product_id, "amazon",
            lambda: ensure_amazon_in_collected(product_id, title, brand, asin=asin))
        youtube_units = youtube_future.result()

    # {} unless YouTube was actually refreshed this call -- see this
    # function's own docstring on why a cache-hit's empty video_meta is
    # harmless for sponsorship scoring.
    video_meta = _youtube_video_meta.get("value", {})

    units: list[OpinionUnit] = []
    units.extend(reddit_units)
    units.extend(amazon_units)
    units.extend(youtube_units)

    units.extend(collect_transcript_units(product_id, youtube_units, video_meta))

    return _dedup_by_text(units), video_meta


def collect_transcript_units(product_id: str, youtube_units: list[OpinionUnit],
                             video_meta: dict) -> list[OpinionUnit]:
    """
    The creator's own spoken review, for whatever YouTube videos are known
    for this product -- from a fresh video_meta when YouTube was just
    refreshed, or recovered from the (possibly cached) youtube_units' own
    source_url when it wasn't, so transcript caching works whether or not
    YouTube itself needed a live refresh this call. Capped and fail-soft
    (see live_transcript_units): this is the primary YouTube evidence, but a
    rate-limited third-party endpoint must never be able to break an
    assessment, so zero transcripts is a normal outcome.

    Shared by collect_live_units and src.api.services._assess_events, so the
    dashboard's streaming path collects exactly the same sources as the CLI
    and GET /api/product/{id}. Before 2026-09-27 the stream skipped this
    step, so the same product could score differently depending on which
    endpoint filled the cache first.
    """
    from src.collect.youtube_video_meta import video_id_from_url
    from src.db.collection_cache import get_or_refresh

    video_ids = list(video_meta.keys())
    if not video_ids and youtube_units:
        video_ids = sorted({
            vid for u in youtube_units if (vid := video_id_from_url(u.source_url))
        })
    if not video_ids:
        return []
    from src.intelligence.transcript_evidence import live_transcript_units

    transcript_units = get_or_refresh(
        product_id, "youtube_transcript",
        lambda: live_transcript_units(video_ids, product_id, video_meta))
    if transcript_units:
        print(f"  transcripts: {len(transcript_units)} creator review(s)")
    return transcript_units or []


def _dedup_by_text(units: list[OpinionUnit]) -> list[OpinionUnit]:
    """
    Drop repeated text across sources. Each collector only dedups WITHIN
    itself (on post/comment id), so a crosspost or a review mirrored across
    platforms would otherwise survive an id-only check and inflate the
    credible count against N_MIN=20 -- a product could clear the refusal
    gate on duplicated evidence, the one direction that gate exists to
    prevent.
    """
    from src.collect.reddit_loader import _dedup_key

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
        print(f"  dropped {dropped} duplicate unit(s)")
    return out


def _product_counts(session):
    return (
        session.query(OpinionUnitRecord.product_id, func.count())
        .group_by(OpinionUnitRecord.product_id)
        .order_by(func.count().desc())
        .all()
    )


_FACTOR_STATUS = """Factor status in this build:
  f1 Authenticity             live since 2026-08-20, via a label-free
                              heuristic (src/intelligence/heuristic_
                              fabrication.py), not a trained classifier.
                              The Ott-trained detector never worked here
                              (0.905 AUC on hotel reviews, 0.550 on
                              ours -- human-confirmed, chance) and stays
                              off permanently. This factor instead flags
                              cross-account duplicate text, extreme
                              rating/sentiment mismatches, templated
                              language and arrival bursts. UNDER-counts:
                              a unit touching none of the four checks is
                              unflagged, not confirmed genuine.
  f2 Reviewer Credibility     live, but near-flat: it varies ~7 score
                              points across the whole corpus (E8).
  f3 Sponsorship Independence REBUILT 2026-08-04 (E12) on YouTube's
                              creator-declared paid-promotion flag --
                              GROUND TRUTH, not a classifier. Needs
                              >= 10 YouTube units. It UNDER-counts:
                              the flag is self-declared, so a high f3
                              means 'no DECLARED sponsorship', never
                              'no sponsorship'.
  f4 Cross-Platform Agreement live, needs >= 2 sources
  f5 Temporal Consistency     live. Zero point corrected 2026-08-03;
                              a low f5 means concentrated arrival,
                              not a proven campaign. Units whose
                              timestamp was inherited from a parent
                              post (Reddit via OpenCLI) are excluded,
                              which can leave that source out of f5.
  f6 Evidence Sufficiency     live, saturated for ~56% of products
Unavailable factors are dropped and the remaining weights renormalised."""


def _report(units, title: str, subject: str, footer: str = "",
            video_meta: dict | None = None) -> None:
    """
    Run the intelligence pipeline over `units` and print the assessment.
    """
    print("=" * 62)
    print(f"TRUTHIFIED AI - {title}")
    print("=" * 62)
    print(subject)
    print(f"Opinion units: {len(units)}")
    print(f"Sources: {dict(Counter(u.source for u in units))}")

    from src.intelligence import (absa, credibility, heuristic_fabrication,
                                   informativeness, relevance, sponsorship)
    from src.intelligence import sentiment as sentiment_mod

    sentiment_mod.apply_sentiment(units)
    credibility.apply_credibility(units)
    heuristic_fabrication.apply_heuristic_fabrication(units)
    relevance.apply_relevance_filter(units)
    informativeness.apply_informativeness(units)
    # f3 reads the video-level paid-promotion declaration, passed in-memory
    # from collect_live_units rather than a disk cache -- there is no disk
    # cache in this pipeline at all.
    sponsorship.apply_sponsorship(units, cache=video_meta or {})
    # Populates aspect_polarities, which per-aspect f4 (FR22) reads.
    absa.apply_absa(units)

    sentiment = Counter(u.sentiment_label for u in units if u.sentiment_label)
    if sentiment:
        total = sum(sentiment.values())
        parts = [
            f"{label.capitalize()}: {sentiment.get(label, 0) / total * 100:.0f}%"
            for label in ("positive", "neutral", "negative")
        ]
        print("Sentiment: " + "   ".join(parts))
    else:
        print("Sentiment: not available")
    print()

    result = compute_trust_score(units)
    print(explain(result))
    print()
    print("-" * 62)
    if footer:
        print(footer)
    got = {k: v for k, v in (result.get("factors") or {}).items() if v is not None}
    print(f"For THIS product: computed {sorted(got)}, "
          f"unavailable {sorted(result.get('factors_unavailable') or [])}")
    print()
    print(_FACTOR_STATUS)
    print("=" * 62)


def assess_live(name: str) -> None:
    """
    The one assessment path: mint an id, collect Amazon.in + Reddit +
    YouTube live, and score it. Nothing here is written anywhere -- there is
    no database and no catalogue file in this pipeline.
    """
    print(f'Collecting live evidence for "{name}" (Amazon.in + Reddit + '
          f'YouTube -- this can take 30-90s)...\n')
    product_id, title = mint_ephemeral_product(name)
    units, video_meta = collect_live_units(product_id, title)

    if not units:
        print(f"\nNo live opinion units found for {name!r}. This can mean "
              f"no source has discussion of it, or that a source could not "
              f"be reached from this machine -- check YOUTUBE_API_KEY in "
              f".env and `opencli doctor` if this is unexpected.")
        return

    footer = ("[!] LIVE MODE: Flipkart is a static snapshot with no live\n"
              "    query path (see flipkart_loader.py's header) -- this used\n"
              "    Amazon.in + Reddit + YouTube. Nothing here was persisted.")
    _report(units, "Trust Assessment (LIVE)", f"Query: {name!r}",
            footer=footer, video_meta=video_meta)


def _load_catalogue() -> list[dict]:
    """
    Product metadata for the OFFLINE research corpus (data/meta_cache.jsonl)
    -- still used by the batch/corpus-building tools (reddit_backfill.py,
    amazon_opencli.py, flipkart_opencli.py) and src/eval/*, which this
    change does not touch. The live assessment path above never calls this;
    it has no catalogue to look anything up in.
    """
    path = Path(__file__).resolve().parent / "data" / "meta_cache.jsonl"
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")


def main():
    parser = argparse.ArgumentParser(
        description="Truthified AI trust assessment demo -- live query, "
                    "no database needed")
    parser.add_argument("query", help='product name to assess, '
                        'e.g. "noise buds vs202"')
    args = parser.parse_args()

    if not args.query.strip():
        raise SystemExit('A product name is required, e.g. '
                         'python demo.py "noise buds vs202"')
    assess_live(args.query)


if __name__ == "__main__":
    main()
