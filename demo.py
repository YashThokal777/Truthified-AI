"""
End-to-end CLI demo for Truthified AI (20% milestone).

Usage:
    python demo.py                          # auto-picks the most-reviewed product
    python demo.py --product B08XYZ123ABC    # uses Amazon's parent_asin as the product id
"""

import argparse
from collections import Counter

from sqlalchemy import func

from src.db.models import OpinionUnitRecord, SessionLocal
from src.trust.score import compute_trust_score


def _pick_default_product(session) -> str:
    row = (
        session.query(OpinionUnitRecord.product_id, func.count())
        .group_by(OpinionUnitRecord.product_id)
        .order_by(func.count().desc())
        .first()
    )
    if row is None:
        raise SystemExit("No data in the database yet. Run src/db/load.py first.")
    return row[0]


def main():
    parser = argparse.ArgumentParser(description="Truthified AI trust assessment demo")
    parser.add_argument(
        "--product",
        help="Amazon parent_asin to assess. Defaults to the most-reviewed product in the DB.",
    )
    args = parser.parse_args()

    session = SessionLocal()
    try:
        product_id = args.product or _pick_default_product(session)
        rows = (
            session.query(OpinionUnitRecord)
            .filter(OpinionUnitRecord.product_id == product_id)
            .all()
        )
        if not rows:
            raise SystemExit(f"No reviews found for product '{product_id}'.")

        sentiment_counts = Counter(r.sentiment_label for r in rows if r.sentiment_label)
        total_sentiment = sum(sentiment_counts.values())

        # compute_trust_score expects OpinionUnit-like objects; the ORM rows
        # already have the fields the trust module reads (product_id etc.),
        # so we pass them straight through.
        result = compute_trust_score(rows)
        lower, upper = result["confidence_interval"]

        print("=" * 50)
        print("TRUTHIFIED AI — Trust Assessment")
        print("=" * 50)
        print(f"Product: {product_id}")
        print(f"Reviews analyzed: {len(rows)}")
        print()

        if total_sentiment:
            pos = sentiment_counts.get("positive", 0) / total_sentiment * 100
            neu = sentiment_counts.get("neutral", 0) / total_sentiment * 100
            neg = sentiment_counts.get("negative", 0) / total_sentiment * 100
            print("Sentiment breakdown:")
            print(f"  Positive: {pos:.0f}%   Neutral: {neu:.0f}%   Negative: {neg:.0f}%")
        else:
            print("Sentiment breakdown: not available (run src/intelligence/run_sentiment_batch.py)")
        print()

        print(f"TRUST SCORE: {result['trust_score']:.1f}  (95% CI: {lower:.1f} - {upper:.1f})")
        print()
        print("Factor breakdown:")
        print(f"  [x] Authenticity:            {result['factors']['authenticity']:.2f}  (placeholder input — model pending)")
        print("  [ ] Reviewer Credibility:    not yet implemented")
        print("  [ ] Sponsorship Independence: not yet implemented")
        print("  [ ] Cross-Platform Agreement: not yet implemented")
        print("  [ ] Temporal Consistency:    not yet implemented")
        print("  [ ] Evidence Sufficiency:    not yet implemented")
        print("=" * 50)
    finally:
        session.close()


if __name__ == "__main__":
    main()
