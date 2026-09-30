"""
The ML insights panel: everything added on 2026-09-26 that describes a
product's reviews without changing any score.

    languages   which languages the reviews are in (langid.py), and what the
                multilingual sentiment model (XLM-R) says about the
                non-English ones next to what the English model said
    topics      what reviewers talk about, discovered by clustering
                (aspect_discovery.py)
    anomalies   reviews an Isolation Forest finds unusual (review_anomaly.py)
    sarcasm     positive-labelled reviews that are probably sarcastic
                (sarcasm.py)
    similar     products reviewers describe the same way (similar_products.py)

Each part carries its own `available` and `reason`, so one missing model
costs one section, never the panel. Nothing here writes to a unit: the
Trust Score and Product Score read exactly what they read before.
"""

from __future__ import annotations

import time
from collections import Counter
from typing import Sequence

_CACHE: dict[tuple[str, str], tuple[float, dict]] = {}
_TTL_S = 6 * 60 * 60  # same as services._ASSESS_CACHE_TTL_S


def language_mix(units: Sequence) -> dict:
    from src.intelligence import sentiment
    from src.preprocess.langid import detect_language, needs_multilingual_model

    tagged = [(u, detect_language(getattr(u, "text", "") or "")) for u in units]
    counts = Counter(lang for _, lang in tagged)
    foreign = [(u, lang) for u, lang in tagged if needs_multilingual_model(lang)]
    out = {"available": True, "reason": None, "counts": dict(counts.most_common()),
           "n_non_english": len(foreign), "rescored": None}
    if not foreign:
        return out
    multi = sentiment.analyze_sentiment_multilingual([u.text for u, _ in foreign])
    if multi is None:
        out["rescored"] = {"available": False,
                           "reason": "The multilingual sentiment model is not installed."}
        return out
    changed = []
    for (u, lang), r in zip(foreign, multi):
        before = getattr(u, "sentiment_label", None)
        if before is not None and before != r["label"]:
            changed.append({"text": u.text[:200], "language": lang,
                            "english_model": before, "multilingual_model": r["label"]})
    out["rescored"] = {
        "available": True, "reason": None,
        "model": sentiment.MULTILINGUAL_MODEL_NAME,
        "labels": dict(Counter(r["label"] for r in multi)),
        "n_changed": len(changed), "examples": changed[:5],
        "applied_to_score": sentiment.MULTILINGUAL_SENTIMENT,
    }
    return out


def compute_insights(product_id: str, title: str, units: Sequence, result: dict,
                     aspects: Sequence[dict], use_cache: bool = True) -> dict:
    key = (product_id, title)
    hit = _CACHE.get(key)
    if use_cache and hit and time.monotonic() - hit[0] < _TTL_S:
        return hit[1]

    from src.intelligence import local_models
    from src.intelligence.aspect_discovery import discover_topics
    from src.intelligence.aspect_taxonomy import detect_category, taxonomy_for
    from src.intelligence.review_anomaly import score_anomalies
    from src.intelligence.sarcasm import flag_sarcasm
    from src.intelligence.similar_products import profile_from, similar_products
    from src.trust import factors as F

    category = detect_category(title)
    credible = F.credible_subset(units)

    def safe(fn, *a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:  # noqa: BLE001 -- one section, never the panel
            return {"available": False, "reason": f"{type(e).__name__}: {e}"}

    out = {
        "product_id": product_id,
        "languages": safe(language_mix, units),
        "topics": safe(discover_topics, credible, taxonomy_for(category), title=title),
        "anomalies": safe(score_anomalies, units),
        "sarcasm": safe(flag_sarcasm, credible),
        "similar": ({"available": False, "items": [],
                     "reason": "No credible evidence base to compare."}
                    if result.get("refused") else
                    safe(similar_products,
                         profile_from(product_id, title, category, aspects, result.get("band")))),
        "models": local_models.status(),
    }
    _CACHE[key] = (time.monotonic(), out)
    return out
