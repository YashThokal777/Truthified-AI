"""
Sentiment inference using cardiffnlp/twitter-roberta-base-sentiment-latest.
"""

from functools import lru_cache
from typing import Sequence

from transformers import pipeline

MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"

_LABEL_MAP = {
    "positive": "positive",
    "neutral": "neutral",
    "negative": "negative",
    # cardiffnlp's raw labels are LABEL_0/1/2; the "latest" checkpoint
    # already returns human-readable labels, but map defensively anyway.
    "label_0": "negative",
    "label_1": "neutral",
    "label_2": "positive",
}


@lru_cache(maxsize=1)
def _get_pipeline():
    return pipeline(
        "text-classification",
        model=MODEL_NAME,
        top_k=None,  # return scores for all classes
        truncation=True,
        # cardiffnlp's tokenizer config leaves model_max_length unset, so
        # truncation=True alone is a no-op -- reviews longer than RoBERTa's
        # 512-token position embedding limit crash the batch. Force it.
        max_length=512,
    )


def analyze_sentiment(text: str) -> dict:
    """Single-text convenience wrapper around analyze_sentiment_batch."""
    return analyze_sentiment_batch([text])[0]


def analyze_sentiment_batch(texts: list[str], batch_size: int = 32) -> list[dict]:
    """Runs batched inference and returns [{"label": ..., "scores": {...}}, ...]."""
    clf = _get_pipeline()
    raw_results = clf(texts, batch_size=batch_size)

    results = []
    for per_text_scores in raw_results:
        scores = {}
        for entry in per_text_scores:
            label = _LABEL_MAP.get(entry["label"].lower(), entry["label"].lower())
            scores[label] = entry["score"]
        top_label = max(scores, key=scores.get)
        results.append({"label": top_label, "scores": scores})
    return results


def apply_sentiment(units: Sequence, batch_size: int = 32) -> int:
    """
    Set sentiment_label/sentiment_scores directly on OpinionUnit objects.

    run_sentiment_batch.py does this same computation but writes it into
    UnitAnalysisRecord, for units read back from the database. This is the
    same step for callers with no database row to write to (live collection,
    src/collect/live.py) -- mirrors credibility.apply_credibility /
    fake_detect.apply_fabrication / sponsorship.apply_sponsorship: a separate,
    explicit step the caller runs, not a hidden default inside
    compute_trust_score.

    Existing values are never overwritten. Returns how many units were scored.

    The two guards below are the ones the functions this mirrors already carry,
    and they are here for the same reasons: fake_detect.apply_fabrication
    filters on `getattr(u, "text", None)` because an empty/None text is a
    TypeError inside the tokenizer, and absa/sponsorship catch AttributeError
    on the write because a frozen unit must cost one skipped unit, not the
    whole run. A live demo is the worst place to learn that difference.
    """
    to_score = [u for u in units
                if getattr(u, "sentiment_label", None) is None
                and getattr(u, "text", None)]
    if not to_score:
        return 0
    n = 0
    for i in range(0, len(to_score), batch_size):
        batch = to_score[i : i + batch_size]
        results = analyze_sentiment_batch([u.text for u in batch], batch_size=batch_size)
        # zip() would truncate silently and leave the tail unscored while n
        # under-reported it -- the caller would see a plausible number and a
        # partially-scored corpus. A short result list is a bug in the
        # pipeline, so say so.
        if len(results) != len(batch):
            raise RuntimeError(
                f"sentiment pipeline returned {len(results)} results for "
                f"{len(batch)} texts"
            )
        for u, r in zip(batch, results):
            try:
                u.sentiment_label = r["label"]
                u.sentiment_scores = r["scores"]
            except AttributeError:  # frozen/immutable objects
                continue
            n += 1
    return n
