"""
Product Score, FALLBACK FORMULA (EXPERIMENTAL): how good trusted reviewers
and experts say the product is -- the question the Trust Score deliberately
does not answer.

NO LONGER THE SHIPPED PRODUCT SCORE (since 2026-09-26)
    The shipped score is the flash.co-style verdict in
    src/intelligence/verdict.py. This formula is what the page falls back to
    when the verdict can't be worked out (no LLM configured, too little
    fact-checked evidence, a failed call), marked `method: "formula"`, and
    it is what E24 (docs/e24_product_score_prereg.md, hash-locked) was
    pre-registered against -- so its weights and BANDS stay as they are.

TWO SCORES, TWO QUESTIONS
    Trust Score (src/trust)  -- "can I believe these reviews?"
    Product Score (here)     -- "what do the believable ones say about it?"
    They never feed each other's number. This module lives outside src/trust
    on purpose: the E19 held-out protocol freezes everything in there, and
    nothing here changes it (tests/test_trust_golden.py pins that). It only
    READS the Trust Score's result -- to refuse when the Trust Score
    refused, and to mark the number unreliable when trust is Low.

ONLY TRUSTED EVIDENCE
    Built from src.trust.factors.credible_subset -- the reviews left after
    the fabrication, promotion and relevance filters -- so a fake-review
    campaign can't inflate it the way it inflates a star rating.

FOUR PARTS (each 0-100), FIXED PUBLISHED WEIGHTS
    experts    0.35  mean of the reviewers' own published ratings (schema.org
                     JSON-LD reviewRating, src.collect.expert_reviews), as
                     value / best. Counts in full from EXPERT_FULL_AT ratings;
                     one rating carries a third of this weight, two carry two
                     thirds, so a single outlet can't dominate.
    sentiment  0.30  share of positive among positive + negative trusted
                     opinions, per platform, platforms weighted EQUALLY (a
                     platform with more reviews doesn't outvote the others --
                     the same reasoning as the Trust Score's cross-platform
                     agreement factor). Neutral abstains.
    aspects    0.25  the per-feature "% positive" scores (_aspect_breakdown),
                     averaged weighted by how often each feature came up.
    stars      0.10  mean star rating of the trusted Amazon.in reviews only.
                     Low weight on purpose: star ratings are skewed high
                     (J-shaped) everywhere, so they separate products least.
    A missing part drops out and the others share its weight -- the same
    renormalisation the Trust Score uses for a missing factor. Sentiment is
    required: with no trusted directional opinion there is no score.

SMALL SAMPLES ARE PULLED TO THE MIDDLE
    Every review-based part is a Bayesian average toward 50 (stars toward
    3.0) with PRIOR_K pseudo-reviews, so 3 glowing reviews read ~62, not
    100. The same idea as the Trust Score's credibility shrinkage (K_SHRINK).

WHY THE WEIGHTS ARE A RUBRIC, NOT FITTED
    There is no ground truth for "how good is this product" to fit against.
    Fitting to the expert ratings would make the score circular, since they
    are an input. So the weights are stated, fixed and tested for
    sensitivity (E24, docs/e24_product_score_prereg.md), and the score is
    labelled Experimental until E24 has run. (E24 covers this formula only,
    not the verdict.)
"""

from __future__ import annotations

from typing import Optional

WEIGHTS = {"experts": 0.35, "sentiment": 0.30, "aspects": 0.25, "stars": 0.10}
PRIOR_K = 10
EXPERT_FULL_AT = 3
MIN_STAR_RATINGS = 5
DISAGREE_GAP = 25  # expert vs buyer points apart before the page says they disagree
BANDS = [(80, "Excellent"), (65, "Good"), (50, "Average"), (35, "Below average"), (0, "Poor")]
# Colour cut-offs for the frontend, from BANDS: blue from "Good", orange
# below "Average". Sent with the score so the page never hardcodes them.
LEVELS = {"good": 65, "weak": 50}
LABELS = {"experts": "Expert ratings", "sentiment": "Trusted review sentiment",
          "aspects": "Feature scores", "stars": "Trusted star rating"}


def band_for(score: float) -> str:
    return next(label for floor, label in BANDS if score >= floor)


def _shrunk(share: float, n: int, prior: float = 0.5, k: int = PRIOR_K) -> float:
    return (share * n + prior * k) / (n + k)


def _platform(source: str) -> str:
    return "youtube" if source.startswith("youtube") else source


def sentiment_part(credible) -> Optional[dict]:
    per: dict[str, list[int]] = {}
    for u in credible:
        label = getattr(u, "sentiment_label", None)
        if label not in ("positive", "negative"):
            continue
        pos_neg = per.setdefault(_platform(u.source), [0, 0])
        pos_neg[0 if label == "positive" else 1] += 1
    if not per:
        return None
    scores = {src: 100 * _shrunk(pos / (pos + neg), pos + neg) for src, (pos, neg) in per.items()}
    return {"value": sum(scores.values()) / len(scores), "n": sum(sum(v) for v in per.values()),
            "detail": {src: {"positive": pos, "negative": neg, "score": round(scores[src])}
                       for src, (pos, neg) in per.items()}}


def aspects_part(aspects) -> Optional[dict]:
    items = [(a["score"], a.get("n_units") or 0) for a in aspects or []
             if a.get("score") is not None and (a.get("n_units") or 0) > 0]
    if not items:
        return None
    total = sum(n for _s, n in items)
    value = sum(100 * _shrunk(s / 100, n) * n for s, n in items) / total
    return {"value": value, "n": total, "detail": {"features": len(items)}}


def stars_part(credible) -> Optional[dict]:
    stars = [u.rating for u in credible
             if _platform(u.source) == "amazon" and isinstance(getattr(u, "rating", None), (int, float))]
    if len(stars) < MIN_STAR_RATINGS:
        return None
    mean = sum(stars) / len(stars)
    shrunk = (mean * len(stars) + 3.0 * PRIOR_K) / (len(stars) + PRIOR_K)
    return {"value": 100 * (shrunk - 1) / 4, "n": len(stars), "detail": {"mean_stars": round(mean, 2)}}


def experts_part(experts: Optional[dict]) -> Optional[dict]:
    ratings = ((experts or {}).get("ratings") or {}).get("items") or []
    if not ratings:
        return None
    return {"value": sum(r["score"] for r in ratings) / len(ratings), "n": len(ratings),
            "weight_factor": min(len(ratings), EXPERT_FULL_AT) / EXPERT_FULL_AT,
            "detail": {"ratings": [{"outlet": r["outlet"], "value": r["value"], "best": r["best"]}
                                   for r in ratings]}}


def compute_product_score(units, result: dict, aspects, experts: Optional[dict] = None) -> dict:
    """The Product Score payload -- always well-formed, never raises on
    missing inputs. `available: False` with a `reason` when there's no
    number to give."""
    base = {"experimental": True,
            "note": "What trusted reviewers and experts say about the product — not a lab test. "
                    "Separate from the Review Trust, which says how far the reviews can be believed."}
    if result.get("refused") or result.get("trust_score") is None:
        return {**base, "available": False, "reason": "No Review Trust score, so there are no trusted reviews to rate the product from."}

    from src.trust import factors as F

    credible = F.credible_subset(units)
    parts = {"experts": experts_part(experts), "sentiment": sentiment_part(credible),
             "aspects": aspects_part(aspects), "stars": stars_part(credible)}
    if parts["sentiment"] is None:
        return {**base, "available": False,
                "reason": "None of the trusted reviews expressed a clear positive or negative opinion."}

    weights = {k: WEIGHTS[k] * (p.get("weight_factor", 1.0)) for k, p in parts.items() if p}
    total = sum(weights.values())
    score = sum(weights[k] * parts[k]["value"] for k in weights) / total
    score = round(score)

    trust_band = result.get("band") or ""
    reliable = not trust_band.lower().startswith("low") and result.get("display_number", True)

    disagreement = None
    if parts["experts"] and parts["sentiment"]:
        e, b = round(parts["experts"]["value"]), round(parts["sentiment"]["value"])
        if abs(e - b) >= DISAGREE_GAP:
            disagreement = {"experts": e, "buyers": b,
                            "text": ("Experts rate it well above what buyers say." if e > b
                                     else "Buyers rate it well above what experts say.")}

    return {
        **base,
        "available": True,
        "score": score,
        "band": band_for(score), "levels": LEVELS,
        "reliable": bool(reliable),
        "reliability_note": None if reliable else (
            "The reviews behind this number aren’t trustworthy enough to rely on it — see the Review Trust."),
        "components": [
            {"key": k, "label": LABELS[k], "value": round(p["value"]), "n": p["n"],
             "weight": round(weights[k] / total, 3), "detail": p.get("detail")}
            for k, p in parts.items() if p
        ],
        "missing": [LABELS[k] for k, p in parts.items() if not p],
        "n_reviews": parts["sentiment"]["n"],
        "n_expert_ratings": parts["experts"]["n"] if parts["experts"] else 0,
        "disagreement": disagreement,
    }
