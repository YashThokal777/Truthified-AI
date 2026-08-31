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

from collections import Counter
from typing import Iterable, Optional, Sequence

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
    to call before every scoring pass.
    """
    counts = author_review_counts(units)
    scored_from_signal = 0
    for u in units:
        n_reviews = counts.get(getattr(u, "author_hash", None), 0)
        c_raw, n_signals = raw_credibility(u, n_reviews)
        if c_raw is None:
            u.author_credibility = shrink_credibility(0.5, 0)
        else:
            u.author_credibility = shrink_credibility(c_raw, n_signals)
            scored_from_signal += 1
    return scored_from_signal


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
