"""
End-to-end CLI demo for Truthified AI.

Usage:
    python demo.py                             # most-reviewed product in the DB
    python demo.py --name "boat airdopes 141"  # by typed product name
    python demo.py --product B0XXXXXXXX        # by explicit product id
    python demo.py --all                       # every product, including refusals
    python demo.py --live "noise buds vs202"   # live query, no DB/corpus needed

`--name` goes through src/resolve/. An ambiguous name prints its candidates and
exits rather than guessing -- assessing the wrong product confidently is a worse
demo failure than assessing none.

`--live` does not touch the database or data/meta_cache.jsonl at all: it
collects fresh Reddit + YouTube evidence for whatever string you type, right
now, and scores that. See src/collect/live.py for what "live" covers (Reddit +
YouTube only -- Amazon/Flipkart have no live query path) and does not. Takes
30-90s; a product with too little live discussion correctly reports
INSUFFICIENT EVIDENCE rather than guessing.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from sqlalchemy import func

from src.db.models import OpinionUnitRecord, SessionLocal, UnitAnalysisRecord
from src.preprocess.schema import OpinionUnit
from src.resolve import resolve_query
from src.trust.score import compute_trust_score, explain


def _to_opinion_units(session, product_id: str, live_reddit: bool = True) -> list[OpinionUnit]:
    """
    Join evidence to its analysis and rebuild OpinionUnit objects.

    The trust module works on the shared OpinionUnit contract, never on ORM rows
    directly -- that is what lets the same code score live API evidence and
    database rows without a second implementation.

    `live_reddit=True` (the default) means: before reading, make sure a live
    Reddit search has been TRIED at least once for this product -- see
    src/collect/reddit_live.py. Cached after the first call (a progress file
    on disk, shared with the batch sweep), so this is a no-op on every
    subsequent one for the same product. Both demo.assess() and the API's
    _assess() call this function, which is what keeps Reddit-as-a-source
    covered by the same "one scoring path" guarantee as everything else.

    Callers that must stay fast and offline regardless pass False: the --all
    sweep over every product (a live search per product would take hours,
    not seconds) and the API's own test suite (which must not touch the
    network or a real browser session).
    """
    if live_reddit:
        entry = next((p for p in _load_catalogue() if p.get("product_id") == product_id), None)
        if entry:
            from src.collect.reddit_live import ensure_reddit_collected

            ensure_reddit_collected(session, product_id,
                                     entry.get("canonical_title", ""), entry.get("brand"))

    rows = (
        session.query(OpinionUnitRecord, UnitAnalysisRecord)
        .outerjoin(UnitAnalysisRecord, OpinionUnitRecord.id == UnitAnalysisRecord.unit_id)
        .filter(OpinionUnitRecord.product_id == product_id)
        .all()
    )
    units = []
    for row, analysis in rows:
        units.append(
            OpinionUnit(
                text=row.text,
                source=row.source,
                timestamp=row.timestamp,
                author_hash=row.author_hash,
                rating=row.rating,
                product_id=row.product_id,
                source_url=row.source_url,
                verified_purchase=row.verified_purchase,
                helpful_vote=row.helpful_vote,
                # Without this the demo's f2 is CRED_PRIOR for every YouTube
                # unit, and the demo disagrees with the report on every
                # YouTube-only product -- which is all of the India demo set.
                like_count=row.like_count,
                # Without THIS, every reddit_live.py unit comes back from the
                # database looking like it has its own timestamp -- f5 would
                # read a 25-comment thread as 25 independent arrivals. See
                # OpinionUnitRecord.timestamp_inherited's column comment.
                timestamp_inherited=bool(row.timestamp_inherited),
                sentiment_label=analysis.sentiment_label if analysis else None,
                sentiment_scores=analysis.sentiment_scores if analysis else None,
                aspect_polarities=analysis.aspect_polarities if analysis else None,
                fabrication_prob=analysis.fabrication_prob if analysis else None,
                promo_prob=analysis.promo_prob if analysis else None,
                is_disclosed=bool(analysis.is_disclosed) if analysis else False,
                author_credibility=analysis.author_credibility if analysis else None,
            )
        )
    return units


def _product_counts(session):
    return (
        session.query(OpinionUnitRecord.product_id, func.count())
        .group_by(OpinionUnitRecord.product_id)
        .order_by(func.count().desc())
        .all()
    )


_FACTOR_STATUS = """Factor status in this build:
  f1 Authenticity             UNAVAILABLE since 2026-08-04 (E9b). The
                              Ott-trained detector scores 0.905 AUC on
                              hotel reviews and 0.550 [0.419, 0.681]
                              on ours -- chance. Switched off rather
                              than reported, because phi also sets the
                              credible subset for f2/f4/f5/f6.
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

    ONE implementation, two screens. `_to_opinion_units`'s docstring above says
    the OpinionUnit contract exists so that live evidence and database rows are
    scored "without a second implementation" -- this function is where that
    stops being aspirational. assess() and assess_live() were near-identical
    copies of this block and had already drifted three ways in one commit: the
    live screen printed a hand-written factor list instead of the derived one,
    skipped the sentiment summary, and ran an apply_* step the database screen
    did not. Every one of those is a panel seeing two different answers for the
    same product, so the block is shared and the differences are parameters.
    """
    print("=" * 62)
    print(f"TRUTHIFIED AI - {title}")
    print("=" * 62)
    print(subject)
    print(f"Opinion units: {len(units)}")
    print(f"Sources: {dict(Counter(u.source for u in units))}")

    # Whatever the DB does or does not already carry. run_sentiment_batch
    # stores sentiment for units it has seen; anything collected since -- a
    # product added for a demo, or anything from --live, which has no database
    # row at all -- arrives with sentiment, credibility and phi unset, and the
    # factors then silently report unavailable. Filling them here costs nothing
    # when they are already set and is the difference between a demo that
    # scores and one that says INSUFFICIENT EVIDENCE for 56 perfectly good
    # units. All five run on BOTH paths: a factor must not depend on which
    # screen you reached it from.
    from src.intelligence import absa, credibility, fake_detect, sponsorship
    from src.intelligence import sentiment as sentiment_mod

    sentiment_mod.apply_sentiment(units)
    credibility.apply_credibility(units)
    fake_detect.apply_fabrication(units)
    # f3 reads the video-level paid-promotion declaration, which lives in
    # data/youtube_video_cache.jsonl rather than in the DB -- so it has to be
    # attached here, from source_url, exactly like credibility and phi. The
    # live path has no disk cache and passes an in-memory one instead.
    if video_meta is not None:
        sponsorship.apply_sponsorship(units, cache=video_meta)
    else:
        sponsorship.apply_sponsorship(units)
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
    # DERIVED from what this product actually produced, not hand-written. The
    # previous static block still called f3 "UNAVAILABLE, by decision (E11)"
    # after f3 was rebuilt (E12) and was printing that line directly underneath
    # f3's contribution -- the same failure score_corpus's caveat block was
    # derived to prevent, on the one screen a panel actually looks at.
    got = {k: v for k, v in (result.get("factors") or {}).items() if v is not None}
    print(f"For THIS product: computed {sorted(got)}, "
          f"unavailable {sorted(result.get('factors_unavailable') or [])}")
    print()
    print(_FACTOR_STATUS)
    print("=" * 62)


def assess(session, product_id: str) -> None:
    units = _to_opinion_units(session, product_id)
    if not units:
        print(f"No opinion units found for product {product_id!r}.")
        return
    _report(units, "Trust Assessment", f"Product: {product_id}")


def assess_live(name: str) -> None:
    """
    Same intelligence pipeline as assess(), built from a live cross-source
    query instead of the database. See src/collect/live.py's docstring for
    exactly what "live" covers (Reddit + YouTube; Amazon/Flipkart have no
    live path) and does not. Nothing here is written to the database.
    """
    from src.collect.live import collect_live

    print(f'Collecting live evidence for "{name}" (Reddit + YouTube -- '
          f'this can take 30-90s)...\n')
    product_id, units, video_meta, failures = collect_live(name)

    if not units:
        # "Both collectors are broken" and "nobody discusses this product" are
        # the same empty list, and printing one message for both told a panel
        # that a missing YOUTUBE_API_KEY was a fact about the product.
        if failures:
            print(f"\nCould not collect live evidence for {name!r} -- "
                  f"{len(failures)} source(s) failed:")
            for f in failures:
                print(f"    {f}")
            print("\nThis is a collection failure, NOT a finding about the "
                  "product. Check YOUTUBE_API_KEY in .env and `opencli doctor`.")
        else:
            print(f"\nNo live opinion units found for {name!r}. "
                  f"Both sources responded; neither has discussion of it.")
        return

    footer = ("[!] LIVE MODE: Amazon/Flipkart are static snapshots with no live\n"
              "    query path (src/collect/live.py) -- this used Reddit + YouTube\n"
              "    only. Nothing here was written to the database.")
    if failures:
        # Partial collection changes what the score MEANS -- a single-source
        # assessment is not the same evidence base -- so it goes above the
        # numbers, not into a log line already scrolled past.
        footer = ("[!] PARTIAL: " + "; ".join(failures) + "\n"
                  "    The assessment below rests on the remaining source only.\n"
                  + footer)
    _report(units, "Trust Assessment (LIVE)", f"Query: {name!r}",
            footer=footer, video_meta=video_meta)


def _load_catalogue() -> list[dict]:
    """Product metadata, for resolving typed names to ids."""
    path = Path(__file__).resolve().parent / "data" / "meta_cache.jsonl"
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def _resolve_or_exit(name: str) -> str:
    """
    Turn a typed product name into a product_id, or explain why not.

    An ambiguous or unrecognised name prints the candidates and stops. It does
    NOT fall through to a best guess: the whole point of the resolver's
    ambiguity margin is that showing a confident assessment of the wrong product
    is worse than showing none.
    """
    catalogue = _load_catalogue()
    if not catalogue:
        raise SystemExit("No data/meta_cache.jsonl -- cannot resolve names. "
                         "Use --product with an explicit id.")

    result = resolve_query(name, catalogue)
    if result.resolved:
        title = next((p["canonical_title"] for p in catalogue
                      if p["product_id"] == result.product_id), "")
        print(f'Resolved "{name}" -> {result.product_id}  ({result.method}, '
              f'{result.score:.2f})\n  {title}\n')
        return result.product_id

    print(f'Could not resolve "{name}" to a single product.')
    if result.candidates:
        print("Closest candidates:")
        for c in result.candidates:
            print(f"  {c.product_id:24} {c.score:.2f} [{c.method}]  {c.title[:52]}")
        print("\nNarrow the name, or pass --product <id> directly.")
    else:
        print("Nothing in the catalogue is close to that name.")
    raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description="Truthified AI trust assessment demo")
    # Mutually exclusive rather than first-one-wins. `--all --live "x"` used to
    # run live and ignore --all silently; argparse now says so.
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--product", help="product id to assess (e.g. B0XXXXXXXX)")
    mode.add_argument("--name", help='product NAME, e.g. --name "boat airdopes 141"')
    mode.add_argument("--all", action="store_true", help="assess every product")
    mode.add_argument("--live", help='assess by live query, no DB needed, '
                      'e.g. --live "noise buds vs202"')
    args = parser.parse_args()

    # `is not None`, not truthiness. `--live ""` used to fall through to the
    # database path and assess counts[0][0] -- the most-reviewed product in the
    # corpus -- presenting an unrelated product's trust score as the answer to
    # what was typed. Assessing the wrong product confidently is the one
    # failure this demo's resolver exists to prevent.
    if args.live is not None:
        if not args.live.strip():
            raise SystemExit('--live needs a product name, e.g. --live "noise buds vs202"')
        assess_live(args.live)
        return

    session = SessionLocal()
    try:
        counts = _product_counts(session)
        if not counts:
            raise SystemExit("No data in the database. Run: python -m src.db.load")

        if args.all:
            scored = refused = 0
            for product_id, n in counts:
                # live_reddit=False: a live search per product, times ~300
                # products, is hours -- not a sweep, a batch collection run
                # that belongs behind `python -m src.collect.reddit_opencli`.
                units = _to_opinion_units(session, product_id, live_reddit=False)
                result = compute_trust_score(units, n_iterations=200)
                if result["refused"]:
                    refused += 1
                    print(f"  {product_id}  n={n:<4} REFUSED  ({result['refusal_reason']})")
                else:
                    scored += 1
                    ci = result["confidence_interval"]
                    ci_txt = f"[{ci[0]:.1f}, {ci[1]:.1f}]" if ci else "n/a"
                    print(f"  {product_id}  n={n:<4} TS={result['trust_score']:5.1f}  "
                          f"CI={ci_txt:<16} {result['band']}")
            print(f"\n{scored} scored, {refused} refused, {len(counts)} products total.")
            return

        if args.name:
            assess(session, _resolve_or_exit(args.name))
        else:
            assess(session, args.product or counts[0][0])
    finally:
        session.close()


if __name__ == "__main__":
    main()
