"""
The six Trust Score factors.

Contract: every factor function takes the evidence and returns a float in [0, 1],
or **None** when it cannot be computed from the evidence available. Returning
None rather than raising is what lets score.py drop the factor and renormalise
the remaining weights (FR23), instead of inventing a value.

Never impute 0.5 for a missing factor. Imputing invents an observation;
dropping and renormalising honestly reports "we measured five things".

Formulas and worked examples: docs/trust_score_spec.md
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from typing import Iterable, Optional, Sequence

import numpy as np

from src.trust.constants import (
    CRED_PRIOR,
    D0,
    F5_BURST_WEIGHT,
    F5_SPIKE_DIVISOR,
    F5_SPIKE_WEIGHT,
    F5_SPIKE_WINDOW_DAYS,
    F5_SRC_MIN,
    K_SHRINK,
    KAPPA,
    LAMBDA,
    N_SRC,
    OMEGA_CAP_MULTIPLE,
    TAU_FAB,
    TAU_PROMO,
)

SENTIMENT_KEYS = ("positive", "neutral", "negative")


# ===================================================================== helpers
def source_weight(unit) -> float:
    """lambda_s -- used on its own ONLY for f1."""
    return LAMBDA.get(unit.source, min(LAMBDA.values()))


def effective_weight(unit) -> float:
    """
    omega(u) = lambda_s * (1 - phi(u)) -- used for f2, f3, f5, f6 and all
    source sentiment distributions.

    f1 must NOT use this: it measures the fabricated share, so weighting it by
    (1 - phi) would use phi to weight phi. Circular, and it biases f1 upward.
    """
    phi = getattr(unit, "fabrication_prob", None)
    if phi is None:
        return source_weight(unit)
    return source_weight(unit) * (1.0 - phi)


def credible_subset(units: Sequence) -> list:
    """
    C(p) = units passing BOTH thresholds.

    Units missing an estimate are kept: absence of evidence of fabrication is
    not evidence of fabrication, and f6/the CI already penalise thin evidence.
    """
    out = []
    for u in units:
        phi = getattr(u, "fabrication_prob", None)
        sig = getattr(u, "promo_prob", None)
        if phi is not None and phi > TAU_FAB:
            continue
        if sig is not None and sig > TAU_PROMO:
            continue
        out.append(u)
    return out


def kish_effective_n(weights: Iterable[float]) -> float:
    """
    N_eff = (sum w)^2 / sum w^2.

    Equals N exactly when all weights are equal, and falls as weights become
    unequal. It is a penalty for unequal weighting, NOT a diversity bonus.
    """
    w = np.asarray(list(weights), dtype=float)
    if w.size == 0 or float((w ** 2).sum()) == 0.0:
        return 0.0
    return float(w.sum() ** 2 / (w ** 2).sum())


def shannon_entropy(p: Sequence[float], base: float = 2.0) -> float:
    arr = np.asarray(p, dtype=float)
    arr = arr[arr > 0]
    if arr.size == 0:
        return 0.0
    return float(-(arr * np.log(arr)).sum() / math.log(base))


def jensen_shannon_divergence(P: Sequence[float], Q: Sequence[float]) -> float:
    """JSD = H(M) - 0.5[H(P) + H(Q)], M = 0.5(P+Q). In [0, 1] bits, symmetric."""
    p = np.asarray(P, dtype=float)
    q = np.asarray(Q, dtype=float)
    m = 0.5 * (p + q)
    return max(0.0, shannon_entropy(m) - 0.5 * (shannon_entropy(p) + shannon_entropy(q)))


def jensen_shannon_distance(P: Sequence[float], Q: Sequence[float]) -> float:
    """sqrt(JSD) -- a true metric on [0,1], and far better spread at the low end."""
    return math.sqrt(jensen_shannon_divergence(P, Q))


def log_scale(x: Optional[float], cap: float) -> float:
    """g(x, cap) = log(1+x) / log(1+cap), clipped to [0, 1]."""
    if x is None or x < 0:
        return 0.0
    return min(1.0, math.log1p(x) / math.log1p(cap))


def shrink_credibility(c_raw: float, n_signals: int) -> float:
    """
    Pull a raw credibility estimate toward the neutral prior in proportion to
    how little we actually know about the author.

    This is the step that makes f2 defensible: a brand-new account with two
    healthy-looking numbers scores 0.575, not 0.95. It cuts both ways -- you
    also cannot condemn an author on a single signal.
    """
    n = max(0, int(n_signals))
    return (n * c_raw + K_SHRINK * CRED_PRIOR) / (n + K_SHRINK)


# ======================================================================= f1
def f1_authenticity(units: Sequence) -> Optional[float]:
    """
    f1 = 1 - sum_R(lambda * phi) / sum_R(lambda)

    Computed over ALL units, not the credible subset. Dropping the suspicious
    units first and then measuring the fabricated share of the remainder gives
    a high f1 for every product and makes the factor meaningless.
    """
    scored = [u for u in units if getattr(u, "fabrication_prob", None) is not None]
    if not scored:
        return None
    lam = np.array([source_weight(u) for u in scored], dtype=float)
    phi = np.array([u.fabrication_prob for u in scored], dtype=float)
    if lam.sum() == 0:
        return None
    return 1.0 - float((lam * phi).sum() / lam.sum())


# ======================================================================= f2
def f2_reviewer_credibility(credible: Sequence) -> Optional[float]:
    """
    Aggregated per AUTHOR, not per unit, then capped -- one author writing 30 of
    100 units should not get 30 votes.

        omega_a = min(sum_{u: author(u)=a} omega(u), cap)
        f2      = sum_a omega_a * c_a / sum_a omega_a
    """
    by_author: dict[str, float] = defaultdict(float)
    cred: dict[str, float] = {}
    unit_weights: list[float] = []
    for u in credible:
        c = getattr(u, "author_credibility", None)
        if c is None:
            continue
        w = effective_weight(u)
        by_author[u.author_hash] += w
        unit_weights.append(w)
        cred[u.author_hash] = c
    if not by_author:
        return None

    # The cap is a multiple of the median PER-UNIT weight, not the median
    # per-author weight. With only a handful of distinct authors the per-author
    # median sits halfway between them, so the cap never binds -- exactly the
    # case (one prolific author plus one ordinary one) it exists to handle.
    # Per-unit median is stable regardless of how the units are distributed.
    #
    # Reads as: no single author may count for more than 5 typical units.
    cap = OMEGA_CAP_MULTIPLE * statistics.median(unit_weights)
    capped = {a: min(w, cap) for a, w in by_author.items()}
    total = sum(capped.values())
    if total == 0:
        return None
    return float(sum(capped[a] * cred[a] for a in capped) / total)


# ======================================================================= f3
def f3_sponsorship_independence(credible: Sequence) -> Optional[float]:
    """
    f3 = 1 - sum_C(omega * sigma) / sum_C(omega),  sigma = P(promo) * (1 - disclosed)

    Disclosed promotion does not count against f3 -- the reader can discount it
    themselves. It IS still excluded from the sentiment distributions and from
    RAG retrieval (see source_sentiment_distributions), because disclosure fixes
    honesty, not commercial independence.
    """
    scored = [u for u in credible if getattr(u, "promo_prob", None) is not None]
    if not scored:
        return None
    om = np.array([effective_weight(u) for u in scored], dtype=float)
    sig = np.array(
        [
            u.promo_prob * (0.0 if getattr(u, "is_disclosed", False) else 1.0)
            for u in scored
        ],
        dtype=float,
    )
    if om.sum() == 0:
        return None
    return 1.0 - float((om * sig).sum() / om.sum())


# ======================================================================= f4
def _scored_units(credible: Sequence, aspect: Optional[str] = None):
    """
    Yields (source, omega, scores) for units that may enter a source
    distribution. Shared by the three-bin and two-bin forms so the exclusion
    rules cannot drift apart between them.

    Units judged promotional are excluded whether or not they disclosed.
    """
    for u in credible:
        promo = getattr(u, "promo_prob", None)
        if promo is not None and promo > 0.5:
            continue  # excluded even if disclosed
        if aspect is not None:
            polarity = (getattr(u, "aspect_polarities", None) or {}).get(aspect)
            if polarity is None:
                continue
            dist = {
                "positive": (1.0, 0.0, 0.0),
                "neutral": (0.0, 1.0, 0.0),
                "negative": (0.0, 0.0, 1.0),
            }.get(polarity)
            if dist is None:
                continue
            scores = dict(zip(SENTIMENT_KEYS, dist))
        else:
            scores = getattr(u, "sentiment_scores", None)
            if not scores:
                continue
        yield u.source, effective_weight(u), scores


def source_sentiment_distributions(
    credible: Sequence, aspect: Optional[str] = None, min_units: int = N_SRC
) -> dict[str, tuple[float, float, float]]:
    """
    Q_s(k) = sum_{u in C_s} omega(u) * P_u(k) / sum_{u in C_s} omega(u)

    Three-bin, including neutral. This is the REPORTING view -- it is what
    score_corpus prints and what a reader needs to see to understand a product.
    f4 itself no longer uses it; see source_direction_distributions.

    Soft distributions, not hard labels: JSD is defined between distributions,
    and collapsing to argmax first throws away exactly the resolution the
    divergence measure exists to detect.

    Sources with fewer than `min_units` qualifying units are excluded entirely.
    """
    acc: dict[str, list] = defaultdict(list)
    for src, w, scores in _scored_units(credible, aspect):
        acc[src].append((w, scores))

    out: dict[str, tuple[float, float, float]] = {}
    for src, entries in acc.items():
        if len(entries) < min_units:
            continue
        wsum = sum(w for w, _ in entries)
        if wsum <= 0:
            continue
        dist = [
            sum(w * float(s.get(k, 0.0)) for w, s in entries) / wsum
            for k in SENTIMENT_KEYS
        ]
        total = sum(dist)
        if total <= 0:
            continue
        out[src] = tuple(v / total for v in dist)  # renormalise against rounding
    return out


def source_direction_distributions(
    credible: Sequence, aspect: Optional[str] = None, min_effective: int = N_SRC
) -> dict[str, tuple[float, float]]:
    """
    Q_s = ( sum_u omega(u) P_u(pos), sum_u omega(u) P_u(neg) ), normalised.

    The two-bin basis f4 is computed on. Equivalently, the conditional
    distribution P(valence | the unit expressed a valence).

    WHY NEUTRAL IS NOT A THIRD POSITION
        f4 asks whether independent sources CORROBORATE one another -- whether
        they agree about the direction of the verdict. Abstention is not
        contradiction. A source that declines to take a position is not saying
        the opposite of one that does, but three-bin JSD scores it as though it
        were, and that is a category error rather than a tuning problem.

    THE EVIDENCE (46 f4-eligible products, measured 2026-07-28)
        neutral rate    amazon  mean 0.159 (sd 0.044)
                        youtube mean 0.478 (sd 0.140)
        corr(amazon neutral rate, youtube neutral rate) = -0.032

        Near-zero correlation is the finding. If "this product provokes no
        strong opinion" were a property of the PRODUCT, both platforms would
        see it on the same products. They see it on unrelated ones. What the
        neutral bin carries is a 3x platform level offset -- comment length,
        chattiness, and whether an English model can read the text at all --
        which adds a roughly constant divergence floor to every product's score.
        A constant offset that looks like signal is worse than noise.

    NOT IMPLEMENTED AS "DROP THE NEUTRAL UNITS"
        Renormalising each unit to (pos, neg) first would give a unit that is
        95% neutral the same vote as a confidently positive one -- trading the
        platform artefact for a noise-amplification one. Aggregating first and
        normalising once means each unit's neutral mass ABSTAINS in proportion
        to its size: 95% neutral contributes 5% of a vote. That is the natural
        marginalisation, not a heuristic.

    THE GATE MOVES WITH THE BASIS
        `min_effective` counts EFFECTIVE DIRECTIONAL UNITS, sum_u (pos + neg) --
        "how many units' worth of expressed valence is there", rather than how
        many units exist. A source with 30 units that are 90% neutral supplies 3
        units of direction, and must not clear a gate meant to guarantee 10.
        This costs some products their f4, and that cost is honest: they never
        had the evidence, and the three-bin form was hiding that behind neutral
        mass.

    CAVEAT THAT MUST TRAVEL WITH THIS
        Two-bin closes the route by which unreadable text inflated DISAGREEMENT
        (an English model returns confident `neutral` on Hinglish). It does NOT
        close the off-topic route: "great video!" scores POSITIVE, so an
        off-topic comment now inflates false AGREEMENT instead. That is subtler
        and more dangerous than the failure it replaces. Collection quality
        matters more under this basis, not less -- see the language gate and
        video relevance check in src/collect/youtube_loader.py.
    """
    acc: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
    for src, w, scores in _scored_units(credible, aspect):
        pos = float(scores.get("positive", 0.0))
        neg = float(scores.get("negative", 0.0))
        a = acc[src]
        a[0] += w * pos
        a[1] += w * neg
        a[2] += pos + neg  # effective directional units, unweighted

    out: dict[str, tuple[float, float]] = {}
    for src, (wp, wn, effective) in acc.items():
        if effective < min_effective:
            continue
        total = wp + wn
        if total <= 0:
            continue
        out[src] = (wp / total, wn / total)
    return out


def f4_cross_platform_agreement(
    credible: Sequence, aspect: Optional[str] = None
) -> Optional[float]:
    """
    d_bar = mean over source pairs of sqrt(JSD(Q_a, Q_b))
    f4    = exp(-d_bar / D0)

    Q is the TWO-BIN direction distribution, not the three-bin sentiment one --
    neutral mass abstains rather than counting as a third position. The full
    argument and the measurement behind it are in
    source_direction_distributions; the short version is that abstention is not
    contradiction, and the neutral rate was measured to be a platform constant
    (corr between the two sources' neutral rates across products: -0.032).

    Returns None with fewer than two qualifying sources -- single-source mode.
    See constants.WHY_NOT_1_MINUS_JSD for why this is not 1 - JSD.
    """
    dists = source_direction_distributions(credible, aspect=aspect)
    keys = sorted(dists)
    if len(keys) < 2:
        return None
    pair_distances = [
        jensen_shannon_distance(dists[a], dists[b])
        for i, a in enumerate(keys)
        for b in keys[i + 1:]
    ]
    return math.exp(-float(np.mean(pair_distances)) / D0)


def per_aspect_divergence(credible: Sequence, aspects: Iterable[str]) -> dict[str, dict]:
    """
    Per-aspect cross-platform comparison for the dashboard, e.g.
    "battery life: Amazon 88% positive, Reddit 41% positive, d_JS = 0.42".

    Nearly free once f4 exists, and the most directly useful output for a shopper.

    `agreement` is computed on the same two-bin direction basis as f4, so a
    per-aspect number and the headline number mean the same thing. An
    annotator-assigned `neutral` aspect polarity is one-hot (0, 1, 0) and so
    contributes zero directional mass -- it abstains, exactly as a
    model-assigned neutral does. `distributions` stays three-bin because that is
    the reporting view a reader needs ("battery: Amazon 88% positive").
    """
    out: dict[str, dict] = {}
    for aspect in aspects:
        dists = source_sentiment_distributions(credible, aspect=aspect)
        directions = source_direction_distributions(credible, aspect=aspect)
        keys = sorted(directions)
        if len(keys) < 2:
            continue
        pairs = {
            f"{a}|{b}": jensen_shannon_distance(directions[a], directions[b])
            for i, a in enumerate(keys)
            for b in keys[i + 1:]
        }
        out[aspect] = {
            "distributions": dists,
            "pairwise_js_distance": pairs,
            "agreement": math.exp(-float(np.mean(list(pairs.values()))) / D0),
        }
    return out


# ======================================================================= f5
def burstiness(timestamps: Sequence) -> Optional[float]:
    """
    Finite-size corrected burstiness (Kim & Jo 2016), on inter-arrival gaps:

        B_n = [sqrt(n+1) r - sqrt(n-1)] / [(sqrt(n+1) - 2) r + sqrt(n-1)],  r = sd/mean

    -1 = perfectly regular, 0 = random/Poisson, +1 = extremely bursty.
    The textbook (sd - mean)/(sd + mean) form is biased at small n, which is
    exactly our regime, hence the correction. Needs >= 4 gaps (5 units).
    """
    if len(timestamps) < 5:
        return None
    days = np.sort(np.array([t.timestamp() for t in timestamps], dtype=float)) / 86400.0
    gaps = np.diff(days)
    n = gaps.size
    if n < 4:
        return None
    mu = float(gaps.mean())
    if mu == 0.0:
        return 1.0
    sd = float(gaps.std(ddof=1))
    r = sd / mu
    numerator = math.sqrt(n + 1) * r - math.sqrt(n - 1)
    denominator = (math.sqrt(n + 1) - 2) * r + math.sqrt(n - 1)
    if denominator == 0:
        return None
    return numerator / denominator


def spike_ratio(timestamps: Sequence, window_days: float = F5_SPIKE_WINDOW_DAYS):
    """
    Fullest window compared with what a uniform arrival rate would predict.

    Burstiness looks at gap variability, so it can miss a single large spike
    inside otherwise normal traffic. This covers that case.
    """
    if len(timestamps) < 2:
        return None
    days = np.sort(np.array([t.timestamp() for t in timestamps], dtype=float)) / 86400.0
    span = float(days[-1] - days[0])
    if span <= window_days:
        return None
    busiest = max(int(((days >= s) & (days < s + window_days)).sum()) for s in days)
    expected = len(days) * window_days / span
    if expected <= 0:
        return None
    return busiest / expected


def _f5_penalty(units: Sequence) -> Optional[float]:
    """
    penalty = clip(0.6 * max(0, B_n) + 0.4 * clip((spike - 1)/3, 0, 1), 0, 1)

    Only POSITIVE burstiness is penalised: suspiciously regular arrival is odd
    but is not a review campaign.

    Computed on positive-sentiment units and on all units, reporting the WORSE
    of the two. A burst of praise is a campaign; a burst of complaints after a
    bad firmware update is real signal about the product. Taking the max is safe
    here because it is always exactly two views of ONE stream -- unlike the
    across-source combination below, where a max would be biased by how many
    sources happen to exist.
    """
    def one(subset) -> Optional[float]:
        stamps = [u.timestamp for u in subset if getattr(u, "timestamp", None)]
        b = burstiness(stamps)
        if b is None:
            return None
        sp = spike_ratio(stamps)
        s = 0.0 if sp is None else min(1.0, max(0.0, (sp - 1.0) / F5_SPIKE_DIVISOR))
        return min(1.0, max(0.0, F5_BURST_WEIGHT * max(0.0, b) + F5_SPIKE_WEIGHT * s))

    overall = one(units)
    positive = one(
        [u for u in units if getattr(u, "sentiment_label", None) == "positive"]
    )
    penalties = [p for p in (overall, positive) if p is not None]
    return max(penalties) if penalties else None


def f5_temporal_consistency(
    credible: Sequence, min_units: int = F5_SRC_MIN
) -> Optional[float]:
    """
    f5 = 1 - sum_s W_s * penalty_s / sum_s W_s,   W_s = sum_{u in C_s} omega(u)

    PER SOURCE, then combined. It must NOT be computed on the pooled timestamp
    stream, and this is not a stylistic preference -- pooling was measured to
    manufacture the signal the factor exists to detect.

    Sources do not occupy the same window. Amazon accumulates from launch over
    years; YouTube comments cluster around whenever a review video was uploaded.
    Pooling leaves a gap in the middle and burstiness reads that gap as a
    campaign. `src.eval.diagnose_f5` measured pooled burstiness at 0.581 against
    0.319 (Amazon alone) and 0.396 (YouTube alone), exceeding the mean of its own
    sources in 39 of 46 products. Burstiness cannot legitimately appear from
    combining two streams that each lack it, so that excess was arithmetic on how
    the corpus was collected.

    The fix mirrors f4, which never pools sources -- it computes each source
    separately and combines. Both factors therefore gate a source at `min_units`
    and neither lets one platform's collection schedule speak for another's.

    COMBINED BY EVIDENCE MASS, not by max or by plain mean:
      - max ("worst source wins") would mean adding a source can only ever lower
        f5, so a product's score would fall for being better covered. That is the
        same class of collection artefact being removed here.
      - a plain mean would give a barely-qualifying 10-comment stream the same
        say as 3,000 Amazon reviews, and the small stream's burstiness estimate
        is the far noisier of the two.
      Weighting by sum(omega) -- the same weight used for f2, f3 and the source
      sentiment distributions -- makes each source count for as much of the
      evidence base as it actually is, and approximately down-weights the noisiest
      estimates for free.

    Returns None when no source clears `min_units`. That is the honest answer:
    the old pooled version would have returned a number for 8 Amazon + 8 YouTube
    units, and that number was the artefact.

    NOTE the basis is fixed but the CALIBRATION is not. Per-source f5 averages
    ~0.302 with nothing above 0.51, because the burstiness and spike thresholds
    were set on synthetic data with smooth arrival and real review streams are
    genuinely bursty. See NEXT_STEPS.md -- f5 is not reportable on thresholds
    alone.
    """
    by_source: dict[str, list] = defaultdict(list)
    for u in credible:
        if getattr(u, "timestamp", None) is None:
            continue
        by_source[getattr(u, "source", "unknown")].append(u)

    weighted: list[tuple[float, float]] = []
    for units in by_source.values():
        if len(units) < min_units:
            continue
        p = _f5_penalty(units)
        if p is None:
            continue
        w = sum(effective_weight(u) for u in units)
        if w > 0:
            weighted.append((w, p))

    if not weighted:
        return None
    total = sum(w for w, _ in weighted)
    return 1.0 - sum(w * p for w, p in weighted) / total


# ======================================================================= f6
def f6_evidence_sufficiency(credible: Sequence) -> Optional[float]:
    """
    f6 = 1 - exp(-N_eff / KAPPA),  N_eff = Kish effective sample size

    Saturating is the right shape: 10 -> 50 reviews changes what you know
    enormously, 250 -> 300 changes almost nothing.

    NOTE f6 being low is NOT the same as refusing to score. f6 gently penalises
    thin evidence; the N_MIN gate in score.py hard-stops on evidence too thin
    for any number to be honest.
    """
    if not credible:
        return 0.0
    n_eff = kish_effective_n(effective_weight(u) for u in credible)
    return 1.0 - math.exp(-n_eff / KAPPA)


# ================================================================== all six
def compute_all_factors(units: Sequence, credible: Optional[Sequence] = None) -> dict:
    """
    Returns {"f1": float|None, ..., "f6": float|None}.

    None means "not computable from the evidence available" and the score layer
    will drop it and renormalise.
    """
    if credible is None:
        credible = credible_subset(units)
    return {
        "f1": f1_authenticity(units),
        "f2": f2_reviewer_credibility(credible),
        "f3": f3_sponsorship_independence(credible),
        "f4": f4_cross_platform_agreement(credible),
        "f5": f5_temporal_consistency(credible),
        "f6": f6_evidence_sufficiency(credible),
    }
