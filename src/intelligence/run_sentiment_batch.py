"""
Runs batched sentiment inference over every opinion unit that does not have it
yet, writing results into `unit_analysis`.

Idempotent by design: a unit with a sentiment_label is never re-scored, so this
can be re-run freely and interrupted safely.
"""

import time
from collections import Counter

from src.db.models import (
    OpinionUnitRecord,
    SessionLocal,
    UnitAnalysisRecord,
    init_db,
)
from src.intelligence.sentiment import MODEL_NAME, analyze_sentiment_batch

BATCH_SIZE = 32


def run_sentiment_batch() -> None:
    init_db()
    session = SessionLocal()
    try:
        rows = (
            session.query(OpinionUnitRecord)
            .outerjoin(UnitAnalysisRecord)
            .filter(
                (UnitAnalysisRecord.unit_id.is_(None))
                | (UnitAnalysisRecord.sentiment_label.is_(None))
            )
            .all()
        )
        if not rows:
            print("No rows need sentiment analysis.")
            return

        print(f"Running sentiment inference on {len(rows)} units "
              f"using {MODEL_NAME}...")
        start = time.time()
        counts: Counter = Counter()

        for i in range(0, len(rows), BATCH_SIZE):
            batch = rows[i : i + BATCH_SIZE]
            results = analyze_sentiment_batch([r.text for r in batch], batch_size=BATCH_SIZE)

            for row, result in zip(batch, results):
                analysis = session.get(UnitAnalysisRecord, row.id)
                if analysis is None:
                    analysis = UnitAnalysisRecord(unit_id=row.id)
                    session.add(analysis)
                analysis.sentiment_label = result["label"]
                analysis.sentiment_scores = result["scores"]  # JSONB: dict, not a string
                analysis.model_version = MODEL_NAME
                counts[result["label"]] += 1

            session.commit()
            print(f"Processed {min(i + BATCH_SIZE, len(rows))}/{len(rows)}...")

        elapsed = time.time() - start
        total = sum(counts.values())
        print("--- Sentiment Summary ---")
        for label in ("positive", "neutral", "negative"):
            n = counts.get(label, 0)
            print(f"{label.capitalize()}: {n} ({(n / total * 100) if total else 0:.1f}%)")
        print(f"Inference took {elapsed:.1f}s for {total} units.")
        print()
        print("NOTE: this model is trained on tweets, not product reviews. Reviews")
        print("contain mixed opinions ('great sound but the app is terrible'), a")
        print("pattern that barely exists on Twitter. The 0.92 accuracy target is")
        print("NOT established until evaluated on the 300-unit gold set (E3).")
    finally:
        session.close()


if __name__ == "__main__":
    run_sentiment_batch()
