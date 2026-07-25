"""
Pulls all opinion_units without a sentiment_label, runs batched sentiment
inference, and writes the results back to the database.
"""

import json
import time
from collections import Counter

from src.db.models import OpinionUnitRecord, SessionLocal
from src.intelligence.sentiment import analyze_sentiment_batch

BATCH_SIZE = 32


def run_sentiment_batch() -> None:
    session = SessionLocal()
    try:
        rows = (
            session.query(OpinionUnitRecord)
            .filter(OpinionUnitRecord.sentiment_label.is_(None))
            .all()
        )
        if not rows:
            print("No rows need sentiment analysis.")
            return

        print(f"Running sentiment inference on {len(rows)} reviews...")
        start = time.time()
        texts = [row.text for row in rows]

        counts = Counter()
        for i in range(0, len(rows), BATCH_SIZE):
            batch_rows = rows[i : i + BATCH_SIZE]
            batch_texts = texts[i : i + BATCH_SIZE]
            results = analyze_sentiment_batch(batch_texts, batch_size=BATCH_SIZE)

            for row, result in zip(batch_rows, results):
                row.sentiment_label = result["label"]
                row.sentiment_scores = json.dumps(result["scores"])
                counts[result["label"]] += 1

            session.commit()
            print(f"Processed {min(i + BATCH_SIZE, len(rows))}/{len(rows)} reviews...")

        elapsed = time.time() - start
        total = sum(counts.values())
        print("--- Sentiment Summary ---")
        for label in ("positive", "neutral", "negative"):
            n = counts.get(label, 0)
            pct = (n / total * 100) if total else 0
            print(f"{label.capitalize()}: {n} ({pct:.1f}%)")
        print(f"Inference took {elapsed:.1f}s for {total} reviews.")
    finally:
        session.close()


if __name__ == "__main__":
    run_sentiment_batch()
