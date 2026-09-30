"""
Sentiment inference using cardiffnlp/twitter-roberta-base-sentiment-latest.

MULTILINGUAL ROUTING (2026-09-26, OPT-IN)
    With MULTILINGUAL_SENTIMENT = True, each text is first language-tagged
    (src/preprocess/langid.py) and anything that is not English -- Hindi,
    Hinglish, Tamil, ... -- goes to cardiffnlp/twitter-xlm-roberta-base-
    sentiment (XLM-RoBERTa, trained on tweets in eight languages including
    Hindi) instead of the English model, which returns a confident-looking
    `neutral` for text it cannot read (language.py's docstring, E4a).

    OFF BY DEFAULT because sentiment feeds f4 (cross-platform agreement),
    and the E19 held-out protocol freezes every Trust Score input until that
    analysis is done -- the same reason credibility.py's v2 is opt-in. The
    multilingual model is still used, display-only, by the insights
    endpoint (src/intelligence/insights.py), which reports what it would
    change without changing the score. Also falls back to English when the
    XLM-R weights are not in data/models/xlmr_sentiment.
"""

import threading
from functools import lru_cache
from typing import Optional, Sequence

from transformers import pipeline

MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
MULTILINGUAL_MODEL_NAME = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
MULTILINGUAL_SENTIMENT = False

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


# lru_cache does not stop two threads that miss at the same moment from
# BOTH loading the model -- which the server's startup warm-up
# (src.api.warmup) racing a first request would do. Every caller goes
# through this lock, so the second waits and then hits the cache.
_PIPELINE_LOCK = threading.Lock()


def _pipeline_once():
    with _PIPELINE_LOCK:
        return _get_pipeline()


def _load_multilingual(path):
    return pipeline("text-classification", model=str(path), tokenizer=str(path),
                    top_k=None, truncation=True, max_length=512)


def multilingual_pipeline():
    """The XLM-R pipeline, or None when its weights are not downloaded."""
    from src.intelligence import local_models

    return local_models.get("xlmr_sentiment", _load_multilingual)


def analyze_sentiment_multilingual(texts: list[str], batch_size: int = 32) -> Optional[list[dict]]:
    """Same output shape as analyze_sentiment_batch, from XLM-R. None when
    the multilingual model is unavailable."""
    clf = multilingual_pipeline()
    if clf is None:
        return None
    return _to_results(clf(texts, batch_size=batch_size))


def analyze_sentiment_routed(texts: list[str], batch_size: int = 32) -> list[dict]:
    """
    analyze_sentiment_batch, but non-English text goes to XLM-R. Each result
    also carries "language" and "model". English, unknown, and everything
    when XLM-R is unavailable go to the English model, as before.
    """
    from src.preprocess.langid import detect_language, needs_multilingual_model

    langs = [detect_language(t) for t in texts]
    foreign = [i for i, lang in enumerate(langs) if needs_multilingual_model(lang)]
    out: list[Optional[dict]] = [None] * len(texts)
    if foreign:
        multi = analyze_sentiment_multilingual([texts[i] for i in foreign], batch_size)
        if multi is not None:
            for i, r in zip(foreign, multi):
                out[i] = {**r, "language": langs[i], "model": MULTILINGUAL_MODEL_NAME}
    rest = [i for i in range(len(texts)) if out[i] is None]
    if rest:
        english = analyze_sentiment_batch([texts[i] for i in rest], batch_size)
        for i, r in zip(rest, english):
            out[i] = {**r, "language": langs[i], "model": MODEL_NAME}
    return out  # type: ignore[return-value]


def analyze_sentiment_batch(texts: list[str], batch_size: int = 32) -> list[dict]:
    """Runs batched inference and returns [{"label": ..., "scores": {...}}, ...]."""
    clf = _pipeline_once()
    return _to_results(clf(texts, batch_size=batch_size))


def _to_results(raw_results) -> list[dict]:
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
        score = analyze_sentiment_routed if MULTILINGUAL_SENTIMENT else analyze_sentiment_batch
        results = score([u.text for u in batch], batch_size=batch_size)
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
