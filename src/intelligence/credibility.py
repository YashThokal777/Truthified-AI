"""
c(u) -- per-author credibility, the input f2 has been missing.

`factors.f2_reviewer_credibility` already aggregates per author, caps prolific
authors, and weights by omega. It returns None because nothing ever set
`author_credibility` on a unit. This module is that step.

Formulas are `docs/trust_score_spec.md` ("f2 Reviewer Credibility"), reproduced
here only where a decision had to be made that the spec left open.

THE SHRINKAGE IS THE POINT
    Raw credibility is a weighted sum of whatever signals are available. On its
    own it is indefensible: a brand-new account with one verified purchase and
    no other history scores near 1.0, which would say the evidence is
    trustworthy because we know nothing bad about it. Shrinking toward a neutral
    prior in proportion to how little we know fixes both directions --

        1 signal,  c_raw 0.95  ->  c 0.575
        30 signals, c_raw 0.90 ->  c 0.843
        1 signal,  c_raw 0.10  ->  c 0.433

    -- so an unknown author cannot look highly credible, and equally cannot be
    condemned on a single number. `factors.shrink_credibility` implements it.

WHAT `n_signals` COUNTS
    The number of signals actually OBSERVED for that author, not the number the
    rubric defines. This is the whole mechanism: a source that supplies three
    signals earns more confidence than one supplying zero, automatically, with
    no per-source special-casing. It is also why the YouTube numbers below are
    honest rather than flattering.

SOURCE ASYMMETRY -- read this before trusting f2 across sources
    Amazon supplies four real signals per unit. YouTube supplies two since
    2026-08-20 -- comment likes (persisted since 2026-07-28) and channel age
    (src/collect/author_profiles.py, a `channels.list` lookup cached per
    author in `author_profiles`, 1 quota unit per 50 channels) -- still
    missing the spec's third, custom_name (0.20 weight), which is not built.
    Reddit supplies two of its own four as of the same date -- account age
    and karma (`opencli reddit user`, same author_profiles cache) --
    subreddit diversity and posting-rate anomaly are not built.

    So f2 is asymmetric across sources by DESIGN, not oversight: shrinkage
    toward 0.5 is precisely "we do not know," and a source supplying fewer
    signals correctly sits closer to the prior. This means f2 must NOT be
    read as comparing platforms. It is not a cross-platform factor; f4 is.
"""

from __future__ import annotations

import json
from bisect import bisect_left, bisect_right
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

from src.trust.factors import log_scale, shrink_credibility

# Caps for g(x, cap) = log(1+x)/log(1+cap). Each is the point of saturation --
# the value beyond which more of the same signal says nothing further.
CAP_N_REVIEWS = 50       # a 50-review history is established; 500 is not 10x better
CAP_HELPFUL_VOTES = 100
CAP_COMMENT_LIKES = 50
CAP_ACCOUNT_AGE_DAYS = 1825   # 5 years
CAP_KARMA = 10_000

# Amazon rubric weights (docs/trust_score_spec.md)
W_VERIFIED = 0.40
W_N_REVIEWS = 0.25
W_HELPFUL = 0.20
W_RATING_MODERATION = 0.15

# YouTube rubric weights. The spec allocates 0.50 channel_age + 0.30 likes +
# 0.20 custom_name. channel_age is live since 2026-08-20
# (src/collect/author_profiles.py, a channels.list lookup, cached per author
# in author_profiles); custom_name is not built. The available weights are
# renormalised over what is present rather than treating an unobtainable
# signal as a zero score.
W_YT_LIKES = 0.30
W_YT_AGE = 0.50

# Reddit rubric weights. age/karma are live since 2026-08-20
# (src/collect/author_profiles.py, an `opencli reddit user` lookup, cached
# per author in author_profiles); diversity/rate are not built -- kept here,
# same as before, so the collector can switch them on without a second
# implementation appearing elsewhere.
W_RD_AGE = 0.35
W_RD_KARMA = 0.35
W_RD_DIVERSITY = 0.15
W_RD_RATE = 0.15


def rating_extremity(rating: Optional[float]) -> Optional[float]:
    """
    0.0 for a 3-star rating, 1.0 for 1 or 5.

    Extremity is a mild NEGATIVE credibility signal, not a fraud signal: an
    author who only ever rates 1 or 5 is less informative than one who uses the
    scale. It must stay mild -- plenty of honest reviews are 5 stars, and
    weighting this heavily would penalise genuine enthusiasm.
    """
    if rating is None:
        return None
    return min(1.0, abs(float(rating) - 3.0) / 2.0)


def author_review_counts(units: Sequence) -> Counter:
    """
    How many units each author contributed, used as the `n_reviews` signal.

    Counted over the units passed in, which is one product's evidence -- NOT a
    global history across the corpus. An author appearing 20 times under one
    product is a different and more suspicious phenomenon than one with 20
    reviews spread across 20 products, and this count deliberately measures the
    former, because it is what the evidence in hand can actually support.
    """
    return Counter(getattr(u, "author_hash", None) for u in units)


def _amazon_signals(unit, n_reviews: int) -> list[tuple[float, float]]:
    """(weight, value) pairs for every signal actually observed on this unit."""
    out: list[tuple[float, float]] = []

    verified = getattr(unit, "verified_purchase", None)
    if verified is not None:
        out.append((W_VERIFIED, 1.0 if verified else 0.0))

    if n_reviews > 0:
        out.append((W_N_REVIEWS, log_scale(n_reviews, CAP_N_REVIEWS)))

    helpful = getattr(unit, "helpful_vote", None)
    if helpful is not None:
        out.append((W_HELPFUL, log_scale(helpful, CAP_HELPFUL_VOTES)))

    extremity = rating_extremity(getattr(unit, "rating", None))
    if extremity is not None:
        out.append((W_RATING_MODERATION, 1.0 - extremity))

    return out


def _youtube_signals(unit) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    likes = getattr(unit, "like_count", None)
    if likes is not None:
        out.append((W_YT_LIKES, log_scale(likes, CAP_COMMENT_LIKES)))
    age = getattr(unit, "account_age_days", None)
    if age is not None:
        out.append((W_YT_AGE, log_scale(age, CAP_ACCOUNT_AGE_DAYS)))
    return out


def _reddit_signals(unit) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    age = getattr(unit, "account_age_days", None)
    if age is not None:
        out.append((W_RD_AGE, log_scale(age, CAP_ACCOUNT_AGE_DAYS)))
    karma = getattr(unit, "author_karma", None)
    if karma is not None:
        out.append((W_RD_KARMA, log_scale(karma, CAP_KARMA)))
    diversity = getattr(unit, "subreddit_diversity", None)
    if diversity is not None:
        out.append((W_RD_DIVERSITY, float(diversity)))
    anomaly = getattr(unit, "posting_rate_anomaly", None)
    if anomaly is not None:
        out.append((W_RD_RATE, 1.0 - float(anomaly)))
    return out


_BY_SOURCE = {
    "youtube": lambda u, n: _youtube_signals(u),
    "reddit": lambda u, n: _reddit_signals(u),
}


def raw_credibility(unit, n_reviews: int = 0) -> tuple[Optional[float], int]:
    """
    Returns (c_raw, n_signals). c_raw is None when nothing was observed.

    Weights are renormalised over the signals PRESENT rather than divided by the
    rubric's full weight, so a missing signal is not silently scored as zero. A
    zero would say "this author has no verified purchases"; absence says "we did
    not look". Conflating them is the difference between a factor that measures
    credibility and one that measures data coverage -- and the shrinkage step
    already handles low coverage, honestly, via n_signals.
    """
    source = getattr(unit, "source", "amazon")
    handler = _BY_SOURCE.get(source)
    signals = handler(unit, n_reviews) if handler else _amazon_signals(unit, n_reviews)
    if not signals:
        return None, 0
    total_w = sum(w for w, _ in signals)
    if total_w <= 0:
        return None, 0
    return sum(w * v for w, v in signals) / total_w, len(signals)


def score_unit(unit, n_reviews: int = 0) -> float:
    """
    Shrunk credibility for one unit. An author with no observable signals gets
    the neutral prior exactly -- never a default that looks like a measurement.
    """
    c_raw, n_signals = raw_credibility(unit, n_reviews)
    if c_raw is None:
        return shrink_credibility(0.5, 0)  # == CRED_PRIOR
    return shrink_credibility(c_raw, n_signals)


def apply_credibility(units: Sequence) -> int:
    """
    Set `author_credibility` on every unit in place; returns how many were
    scored from at least one real signal.

    Idempotent: re-running recomputes rather than accumulating, so this is safe
    to call before every scoring pass -- including after switching
    CREDIBILITY_MODEL, since both paths overwrite both fields.
    """
    if CREDIBILITY_MODEL == "v2":
        return _apply_credibility_v2(units)
    counts = author_review_counts(units)
    scored_from_signal = 0
    for u in units:
        u.author_credibility_confidence = None
        n_reviews = counts.get(getattr(u, "author_hash", None), 0)
        c_raw, n_signals = raw_credibility(u, n_reviews)
        if c_raw is None:
            u.author_credibility = shrink_credibility(0.5, 0)
        else:
            u.author_credibility = shrink_credibility(c_raw, n_signals)
            scored_from_signal += 1
    return scored_from_signal


# =========================================================== v2 (opt-in)
#
# Built 2026-09-22 against src/eval/diagnose_f2.py's (E8) three findings:
# shrinkage dominates (K_SHRINK=5 > every author's n, so every c is pulled
# into [0.278, 0.722]); the rubric has a ceiling (c_raw averages 0.421 -- the
# best product in the corpus scores exactly the prior); and every platform is
# scored against an Amazon-shaped rubric, so non-Amazon authors sit at the
# prior by missingness rather than by evidence.
#
# What v2 changes, one fix per finding:
#   1. NO SHRINKAGE OF THE VALUE. c(u) is the plain weighted mean of the
#      signals present. Uncertainty moves into a separate confidence,
#      k = n / (n + M_CONFIDENCE), which scales the author's VOTE in f2
#      (factors.f2_reviewer_credibility). An unknown author has no say
#      instead of a fake middling score.
#   2. PLATFORM-RELATIVE SCALING. Heavy-tailed counts (Amazon helpful votes,
#      YouTube comment likes) are mapped through that platform's own
#      empirical CDF, mid-rank for ties, so each platform can reach 1.0 on
#      its own terms. Zero helpful votes is the typical Amazon case (82% of
#      reviews) and lands mid-scale, not at 0 -- nobody voting is not
#      evidence against the reviewer.
#   3. A CONTENT SIGNAL EVERY PLATFORM HAS. Review depth -- the
#      informativeness tier (informativeness.classify; LOW-tier precision
#      0.917 on its own dev set) -- is present for every unit with text,
#      which is the only reviewer-level signal Flipkart supplies at all.
#
# Deliberately NOT used, though they were proposed:
#   - sponsorship/disclosure: f3 already scores it; counting it here too
#     double-weights one fact.
#   - posting-burst anomaly: f1 signal (d) already scores it.
#   - per-product review count (v1's n_reviews): many posts by one author on
#     ONE product is suspicious, not credible, and it is ~1 for 93% of authors.
#   - rating extremity: penalises honest 5-star enthusiasm (63% of Amazon).
#   - subscriber counts, badges, certified-buyer, upvote/downvote deltas,
#     media attachments: not present in any collector's output.
#
# Weights: the proposal's per-platform weights for the signals that exist,
# renormalised over the signals present (same rule as v1). Argued, not fitted
# -- no human label was used to set anything here.

CREDIBILITY_MODEL = "v1"  # "v2" opts in; v1 stays the default until E19 is done

# 25th percentile of v2's n_signals across the scored historical corpus
# (72,720 units, measured 2026-09-22 via --fit-ecdf): the proposal's "set M
# to the 25th percentile of observed interactions".
M_CONFIDENCE = 2

DEPTH_VALUE = {"high": 1.0, "moderate": 0.5, "low": 0.0}

V2_WEIGHTS = {
    "amazon": {"verified": 0.35, "helpful": 0.25, "depth": 0.15},
    "youtube": {"age": 0.25, "likes": 0.25, "depth": 0.20},
    "reddit": {"age": 0.35, "karma": 0.35, "depth": 0.30},
    "flipkart": {"depth": 1.0},
}

ECDF_PATH = Path(__file__).with_name("credibility_ecdf.json")
_ECDF: Optional[dict] = None


def _ecdf() -> dict:
    global _ECDF
    if _ECDF is None:
        _ECDF = json.loads(ECDF_PATH.read_text(encoding="utf-8"))
    return _ECDF


def ecdf_mid(key: str, x: float) -> float:
    """Mid-rank empirical CDF of `x` against the fitted quantile table `key`:
    P(X < x) + P(X = x)/2, so a heavily tied value sits in the middle of its
    tie block rather than at either end of it."""
    q = _ecdf()[key]
    return (bisect_left(q, x) + bisect_right(q, x)) / (2.0 * len(q))


def _v2_signals(unit) -> list[tuple[float, float]]:
    from src.intelligence.informativeness import classify

    source = getattr(unit, "source", "amazon")
    w = V2_WEIGHTS.get(source)
    if w is None:
        return []
    out: list[tuple[float, float]] = []
    if "verified" in w and getattr(unit, "verified_purchase", None) is not None:
        out.append((w["verified"], 1.0 if unit.verified_purchase else 0.0))
    if "helpful" in w and getattr(unit, "helpful_vote", None) is not None:
        out.append((w["helpful"], ecdf_mid("amazon_helpful_vote", unit.helpful_vote)))
    if "likes" in w and getattr(unit, "like_count", None) is not None:
        out.append((w["likes"], ecdf_mid("youtube_like_count", unit.like_count)))
    # No corpus distribution exists for these (the historical corpus carries
    # no account profiles), so they keep v1's log scaling and caps.
    if "age" in w and getattr(unit, "account_age_days", None) is not None:
        out.append((w["age"], log_scale(unit.account_age_days, CAP_ACCOUNT_AGE_DAYS)))
    if "karma" in w and getattr(unit, "author_karma", None) is not None:
        out.append((w["karma"], log_scale(unit.author_karma, CAP_KARMA)))
    tier = classify(getattr(unit, "text", None)) if "depth" in w else None
    if tier is not None:
        out.append((w["depth"], DEPTH_VALUE[tier]))
    return out


def raw_credibility_v2(unit) -> tuple[Optional[float], int]:
    """(c, n_signals). c is the unshrunk weighted mean; None when nothing
    was observed -- that author then carries no vote in f2 at all."""
    signals = _v2_signals(unit)
    total_w = sum(w for w, _ in signals)
    if not signals or total_w <= 0:
        return None, 0
    return sum(w * v for w, v in signals) / total_w, len(signals)


def confidence(n_signals: int) -> float:
    n = max(0, int(n_signals))
    return n / (n + M_CONFIDENCE)


def _apply_credibility_v2(units: Sequence) -> int:
    scored = 0
    for u in units:
        c, n = raw_credibility_v2(u)
        u.author_credibility = c
        u.author_credibility_confidence = confidence(n) if c is not None else None
        scored += c is not None
    return scored


def fit_ecdf(units: Sequence, n_quantiles: int = 201) -> dict:
    """The quantile tables ecdf_mid reads, from real units. method='lower'
    keeps every knot an observed value, so tie blocks survive intact."""
    def table(vals):
        return [float(v) for v in np.quantile(np.asarray(vals, dtype=float),
                                              np.linspace(0, 1, n_quantiles), method="lower")]
    helpful = [u.helpful_vote for u in units
               if u.source == "amazon" and getattr(u, "helpful_vote", None) is not None]
    likes = [u.like_count for u in units
             if u.source == "youtube" and getattr(u, "like_count", None) is not None]
    return {"amazon_helpful_vote": table(helpful), "youtube_like_count": table(likes),
            "n_amazon": len(helpful), "n_youtube": len(likes)}


def describe(units: Sequence) -> str:
    """One-paragraph summary for the scoring report."""
    from statistics import mean

    by_source: dict[str, list[float]] = {}
    unobserved = 0
    for u in units:
        c = getattr(u, "author_credibility", None)
        if c is None:
            continue
        by_source.setdefault(getattr(u, "source", "?"), []).append(c)
        if raw_credibility(u, 0)[0] is None and getattr(u, "source", "") != "amazon":
            unobserved += 1

    lines = []
    for src, vals in sorted(by_source.items()):
        lines.append(f"    {src:<9} n={len(vals):<6} mean c={mean(vals):.3f}  "
                     f"min={min(vals):.3f} max={max(vals):.3f}")
    if unobserved:
        lines.append(f"    {unobserved} unit(s) had no observable signal and sit at "
                     f"the prior -- f2 is an Amazon-credibility factor today.")
    return "\n".join(lines)


def _signal_names(units: Iterable) -> set[str]:
    """Diagnostic helper: which signals are actually present in this corpus."""
    present = set()
    for u in units:
        for attr in ("verified_purchase", "helpful_vote", "rating", "like_count",
                     "account_age_days", "author_karma"):
            if getattr(u, attr, None) is not None:
                present.add(attr)
    return present


def _fit_ecdf_main() -> int:
    """Refit credibility_ecdf.json from the scored historical corpus and
    re-measure the 25th percentile M_CONFIDENCE is set to."""
    global _ECDF
    from src.collect.amazon_loader import opinion_unit_from_cache_dict
    from src.data.audit import _load_corpus
    from src.trust.constants import N_MIN

    rows, _ = _load_corpus()
    counts = Counter(r["product_id"] for r in rows)
    units = [opinion_unit_from_cache_dict(r) for r in rows if counts[r["product_id"]] >= N_MIN]
    table = fit_ecdf(units)
    ECDF_PATH.write_text(json.dumps(table), encoding="utf-8")
    _ECDF = None
    ns = [raw_credibility_v2(u)[1] for u in units]
    print(f"wrote {ECDF_PATH.name}: {table['n_amazon']:,} Amazon helpful votes, "
          f"{table['n_youtube']:,} YouTube like counts")
    print(f"v2 n_signals 25th percentile over {len(ns):,} units: "
          f"{np.percentile(ns, 25):.0f} (M_CONFIDENCE = {M_CONFIDENCE})")
    return 0


if __name__ == "__main__":
    import sys
    if "--fit-ecdf" in sys.argv:
        raise SystemExit(_fit_ecdf_main())
    print("python -m src.intelligence.credibility --fit-ecdf")
