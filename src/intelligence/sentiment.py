"""
Sentiment inference using cardiffnlp/twitter-roberta-base-sentiment-latest.
"""

from functools import lru_cache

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
