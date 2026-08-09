"""
End-to-end CLI demo for Truthified AI.

Usage:
    python demo.py                             # most-reviewed product in the DB
    python demo.py --name "boat airdopes 141"  # by typed product name
    python demo.py --product B0XXXXXXXX        # by explicit product id
    python demo.py --all                       # every product, including refusals

`--name` goes through src/resolve/. An ambiguous name prints its candidates and
exits rather than guessing -- assessing the wrong product confidently is a worse
demo failure than assessing none.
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


def _to_opinion_units(session, product_id: str) -> list[OpinionUnit]:
    """
    Join evidence to its analysis and rebuild OpinionUnit objects.

    The trust module works on the shared OpinionUnit contract, never on ORM rows
    directly -- that is what lets the same code score live API evidence and
    database rows without a second implementation.
    """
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


def assess(session, product_id: str) -> None:
    units = _to_opinion_units(session, product_id)
    if not units:
        print(f"No opinion units found for product {product_id!r}.")
        return

    print("=" * 62)
    print("TRUTHIFIED AI - Trust Assessment")
    print("=" * 62)
    print(f"Product: {product_id}")
    print(f"Opinion units: {len(units)}")

    by_source = Counter(u.source for u in units)
    print(f"Sources: {dict(by_source)}")

    sentiment = Counter(u.sentiment_label for u in units if u.sentiment_label)
    if sentiment:
        total = sum(sentiment.values())
        parts = [
            f"{label.capitalize()}: {sentiment.get(label, 0) / total * 100:.0f}%"
            for label in ("positive", "neutral", "negative")
        ]
        print("Sentiment: " + "   ".join(parts))
    else:
        print("Sentiment: not available "
              "(run python -m src.intelligence.run_sentiment_batch)")
    print()

    # The DB carries whatever run_sentiment_batch stored. Anything it has not
    # analysed yet -- a product collected after the last batch, which is the
    # normal case when a new product is added for a demo -- arrives with
    # credibility and phi unset, and f1/f2 then silently report unavailable.
    # Filling them here costs nothing when they are already set and is the
    # difference between a demo that scores and one that says INSUFFICIENT
    # EVIDENCE for a product with 56 perfectly good units.
    from src.intelligence import absa, credibility, fake_detect, sponsorship

    credibility.apply_credibility(units)
    fake_detect.apply_fabrication(units)
    # f3 reads the video-level paid-promotion declaration, which lives in
    # data/youtube_video_cache.jsonl rather than in the DB -- so it has to be
    # attached here, from source_url, exactly like credibility and phi.
    sponsorship.apply_sponsorship(units)
    # Populates aspect_polarities, which per-aspect f4 (FR22) reads.
    absa.apply_absa(units)

    result = compute_trust_score(units)
    print(explain(result))
    print()
    print("-" * 62)
    # DERIVED from what this product actually produced, not hand-written. The
    # previous static block still called f3 "UNAVAILABLE, by decision (E11)"
    # after f3 was rebuilt (E12) and was printing that line directly underneath
    # f3's contribution -- the same failure score_corpus's caveat block was
    # derived to prevent, on the one screen a panel actually looks at.
    got = {k: v for k, v in (result.get("factors") or {}).items() if v is not None}
    print(f"For THIS product: computed {sorted(got)}, "
          f"unavailable {sorted(result.get('factors_unavailable') or [])}")
    print()
    print("Factor status in this build:")
    print("  f1 Authenticity             UNAVAILABLE since 2026-08-04 (E9b). The")
    print("                              Ott-trained detector scores 0.905 AUC on")
    print("                              hotel reviews and 0.550 [0.419, 0.681]")
    print("                              on ours -- chance. Switched off rather")
    print("                              than reported, because phi also sets the")
    print("                              credible subset for f2/f4/f5/f6.")
    print("  f2 Reviewer Credibility     live, but near-flat: it varies ~7 score")
    print("                              points across the whole corpus (E8).")
    print("  f3 Sponsorship Independence REBUILT 2026-08-04 (E12) on YouTube's")
    print("                              creator-declared paid-promotion flag --")
    print("                              GROUND TRUTH, not a classifier. Needs")
    print("                              >= 10 YouTube units. It UNDER-counts:")
    print("                              the flag is self-declared, so a high f3")
    print("                              means 'no DECLARED sponsorship', never")
    print("                              'no sponsorship'.")
    print("  f4 Cross-Platform Agreement live, needs >= 2 sources")
    print("  f5 Temporal Consistency     live. Zero point corrected 2026-08-03;")
    print("                              a low f5 means concentrated arrival,")
    print("                              not a proven campaign.")
    print("  f6 Evidence Sufficiency     live, saturated for ~56% of products")
    print("Unavailable factors are dropped and the remaining weights renormalised.")
    print("=" * 62)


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
    parser.add_argument("--product", help="product id to assess (e.g. B0XXXXXXXX)")
    parser.add_argument("--name", help='product NAME, e.g. --name "boat airdopes 141"')
    parser.add_argument("--all", action="store_true", help="assess every product")
    args = parser.parse_args()

    session = SessionLocal()
    try:
        counts = _product_counts(session)
        if not counts:
            raise SystemExit("No data in the database. Run: python -m src.db.load")

        if args.all:
            scored = refused = 0
            for product_id, n in counts:
                units = _to_opinion_units(session, product_id)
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
