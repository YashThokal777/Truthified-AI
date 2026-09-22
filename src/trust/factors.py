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
from functools import lru_cache
from typing import Iterable, Optional, Sequence

import numpy as np

from src.trust.constants import (
    CRED_PRIOR,
    D0,
    F3_SRC_MIN,
    F4_BASELINE_PAIR_DISTANCE,
    F5_BURST_WEIGHT,
    F5_NULL_SIMS,
    F5_SPIKE_DIVISOR,
    F5_SPIKE_WEIGHT,
    F5_SPIKE_WINDOW_DAYS,
    F5_SRC_MIN,
    K_SHRINK,
    KAPPA,
    LAMBDA,
    LAMBDA_TRANSCRIPT_DISCLOSED,
    N_SRC,
    OMEGA_CAP_MULTIPLE,
    SEED,
    TAU_FAB,
    TAU_PROMO,
    TAU_RELEVANCE,
)

SENTIMENT_KEYS = ("positive", "neutral", "negative")


# ===================================================================== helpers
# A creator's video and the comment section underneath it are NOT independent
# platforms: same site, same self-selected audience, one drawn directly by the
# other. f4 measures whether INDEPENDENT sources corroborate each other, so
# counting them as two would manufacture cross-platform agreement out of one
# platform talking to itself -- and would let a product with a single video
# escape `single_source` without a second real source existing.
#
# Deliberately NOT applied to f5 (which groups by raw source, so a handful of
# transcripts form their own group and fall below F5_SRC_MIN rather than
# polluting comment arrival times with video publication dates) or to the
# per-source counts the UI shows, where the distinction is the whole point.
PLATFORM_OF = {"youtube_transcript": "youtube"}


def platform_of(source: str) -> str:
    """The PLATFORM a source belongs to, for cross-platform independence."""
    return PLATFORM_OF.get(source, source)


def source_weight(unit) -> float:
    """
    lambda_s -- used on its own ONLY for f1.

    Transcripts are the one source whose weight depends on a property of the
    unit rather than the source alone: a creator who disclosed a commercial
    relationship is weighted down (LAMBDA_TRANSCRIPT_DISCLOSED) rather than
    dropped, because disclosure makes evidence interpretable, not worthless.
    See constants.LAMBDA's rubric table for the derivation of both values.
    """
    if unit.source == "youtube_transcript" and getattr(
            unit, "sponsorship_disclosure", None):
        return LAMBDA_TRANSCRIPT_DISCLOSED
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
    C(p) = units passing all three thresholds.

    Units missing an estimate are kept: absence of evidence of fabrication is
    not evidence of fabrication, and f6/the CI already penalise thin evidence.
    Same rule for irrelevance_prob (src/intelligence/relevance.py) -- a unit
    no relevance signal could evaluate is kept, not assumed off-topic.
    """
    out = []
    for u in units:
        phi = getattr(u, "fabrication_prob", None)
        sig = getattr(u, "promo_prob", None)
        irr = getattr(u, "irrelevance_prob", None)
        if phi is not None and phi > TAU_FAB:
            continue
        if sig is not None and sig > TAU_PROMO:
            continue
        if irr is not None and irr > TAU_RELEVANCE:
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

    Under credibility.py's opt-in v2, c_a is NOT shrunk toward the prior;
    instead each author's vote is scaled by a confidence k_a = n/(n+M), so an
    author we know little about has little voting power rather than a score
    dragged to 0.5:

        f2 = sum_a k_a * omega_a * c_a / sum_a k_a * omega_a
    """
    by_author: dict[str, float] = defaultdict(float)
    cred: dict[str, float] = {}
    conf: dict[str, float] = {}
    unit_weights: list[float] = []
    for u in credible:
        c = getattr(u, "author_credibility", None)
        if c is None:
            continue
        w = effective_weight(u)
        by_author[u.author_hash] += w
        unit_weights.append(w)
        cred[u.author_hash] = c
        k = getattr(u, "author_credibility_confidence", None)
        if k is not None:
            conf[u.author_hash] = k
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
    if conf:
        capped = {a: w * conf.get(a, 0.0) for a, w in capped.items()}
    total = sum(capped.values())
    if total == 0:
        return None
    return float(sum(capped[a] * cred[a] for a in capped) / total)


# ======================================================================= f3
def f3_sponsorship_independence(units: Sequence) -> Optional[float]:
    """
    f3 = 1 - sum_C(omega * sigma) / sum_C(omega),  sigma = P(promo) * (1 - disclosed)

    Disclosed promotion does not count against f3 -- the reader can discount it
    themselves. It IS still excluded from the sentiment distributions and from
    RAG retrieval (see source_sentiment_distributions), because disclosure fixes
    honesty, not commercial independence.

    RETURNS None ON THIS CORPUS, AND THAT IS THE DECISION -- but NOT for the
    reason this docstring gave until 2026-08-04. The old text cited E3b's
    disclosure prevalence (15 units in 66,689) and concluded "there is nothing
    to measure". That is the wrong term and it would not survive an examiner who
    greps the corpus for hype language, because there IS some and it does vary.

    WHY IT ACTUALLY RETURNS None. sigma has two factors and E3b measured the
    second one. The first, P(promo), IS SIMPLY NEVER COMPUTED -- `promo_prob` is
    declared in the schema, the DB model and the bootstrap, and no code in the
    project assigns it. Note also that near-zero disclosure does not kill f3, it
    SIMPLIFIES it: (1 - disclosed) ~ 1, so sigma ~ P(promo).

    WHAT E11 MEASURED (`src.eval.diagnose_f3_promo`, 66,689 units, 286 products).
    Three lexicons, three different answers, and the differences are the result:

        hype ("game-changer", "blown away")   1.34% of units, and it VARIES
              per-product rate sd 0.0169, range 0.000-0.138, 26.2% at zero
        affiliate ("use my link", promo code) 0.03%, 93.0% of products at ZERO
        disclosure                            0.03%, 93.7% at zero (confirms E3b)

    So the tempting alternative -- rebuild f3 on commercial INTENT, which is
    closer to what "sponsorship independence" actually names than tone is -- is
    dead on arrival: there is no affiliate content in retail reviews.

    AND f3 IS NOT A RESTATEMENT OF f1. This was the real risk, since the Ott
    detector learned "written by someone who never used the product" and hype is
    a plausible surface form of that. Measured, and it is not:

        product level  r(hype rate, f1) = +0.043   n=286
        unit level     r(hype flag, phi) = -0.004  n=12,000
        mean phi       flagged 0.161   clean 0.169

    phi is blind to promotional register. f3-on-hype would be genuinely
    independent information. That is why this is a harder call than E3b made it.

    IT IS STILL NOT WORTH ITS WEIGHT, and that is the decision. Running
    f3 = 1 - hype_rate through the production weights over all 286 products:

        f3            mean 0.9867   sd 0.0169   range 0.862-1.000
        weight taken  0.1697        (renormalise redistributes to it)
        contributes   16.75 points, sd 0.287
        VARIANCE SHARE                    0.33%
        effect on TS  +5.69 points flat, and the spread SHRINKS 13.6%

    17% of the weight for 0.33% of the discrimination, bought by compressing
    every product's score toward the mean. This is the same failure the old
    docstring correctly identified for "assert f3 = 1.0" -- the weight floor
    W_FLOOR = 0.10 means a near-constant cannot be neutralised by entropy
    weighting, only diluted into. A real but tiny factor triggers it just as a
    fake one does.

    AND IT CANNOT BE RESCALED HONESTLY. f5 escaped exactly this trap by taking
    its zero point from OUTSIDE the corpus (a Poisson null), so the obvious move
    is an external anchor: what hype rate does text known to be written to sell
    actually have? Measured on both labelled corpora, and there is no anchor
    there:

        Ott       deceptive 5.88%  vs truthful 4.25%   ratio 1.38x
        Salminen  fake      1.75%  vs real     1.61%   ratio 1.09x

    People paid to write convincing fake reviews are barely hypier than people
    describing a real stay. The lexicon does not separate deception from
    enthusiasm, so normalising by it would be normalising by noise -- and
    rescaling to this corpus's own spread instead is the "define normal as
    whatever this corpus does" trap that calibrate_f5 exists to refuse.

    (Salminen's DISCLOSURE rate does separate its classes, 2.64% vs 0.98%. Not
    usable: Salminen's fake half is GPT-2 output, so that is a language model
    reproducing disclosure boilerplate, not evidence about human sponsorship.)

    So None is right ON THE HYPE BASIS, and for a reason that holds: promotional
    register is real, is independent of f1, and is too rare to carry a factor --
    not absent.

    ================================================================
    REBUILT 2026-08-04 ON DECLARED VIDEO SPONSORSHIP -- f3 NOW RETURNS A NUMBER
    ================================================================

    E11 asked "is this TEXT promotional". That is the wrong object. Sponsorship
    is a property of the CREATOR and it is declared on the VIDEO, so f3 now reads
    YouTube's own `paidProductPlacementDetails.hasPaidProductPlacement` --
    the creator's declaration -- joined to comments by video id:

        sigma(u) = 1 if u's video declared paid promotion else 0
        f3       = 1 - sum(omega * sigma) / sum(omega),  over YouTube units

    GROUND TRUTH, NOT A CLASSIFIER. No threshold, no lexicon, no calibration --
    which is why this escapes the trap E11 documented above. Measured over the
    corpus: 10 of 374 videos declared (2.7%), and at product level over the 134
    products with >= 10 YouTube units:

        f3   mean 0.991   sd 0.0614   min 0.401     (VARY_SD_MIN = 0.01)

        B07B3TX6MF            91/152 units sponsored   f3 = 0.401
        IN-BOAT-RKZ255PRO     22/75                    f3 = 0.707
        IN-SONY-WHCH520       17/67                    f3 = 0.746
        IN-PTRON-BASSBUDSDUO   1/17                    f3 = 0.941

    SPARSE AND STRONG, WHERE THE HYPE BASIS WAS DENSE AND WEAK. That is the
    distinction that reverses E11's verdict, and it is not a matter of degree.
    Hype gave every product 0.986-1.000 with sd 0.017 -- a constant wearing a
    factor's name, discriminating between nothing. This gives exactly 1.0 to 130
    of 134 products and then drops to 0.40, because those four products really
    do draw most of their second-source evidence from advertising. A factor that
    is silent until it has something to say is not the same defect as a factor
    that never has anything to say.

    COMPUTED OVER ALL UNITS, NOT THE CREDIBLE SUBSET -- same reason f1 is.
    `credible_subset` drops units with promo_prob > TAU_PROMO; measuring the
    sponsored share of a set the sponsored units were already removed from
    returns 1.0 for everyone. (Video sponsorship is carried on `video_sponsored`
    rather than `promo_prob` precisely so it does NOT evict units from f2/f4/f5/
    f6 -- see src/intelligence/sponsorship.py.)

    THE DISCLOSURE EXEMPTION IS DELIBERATELY NOT APPLIED. `(1 - disclosed)`
    exempts a unit whose OWN AUTHOR disclosed, on the reasoning that the reader
    can discount it. Here the declaration belongs to the video's creator, not to
    the commenter, who disclosed nothing and whose sentiment is still measured
    under an ad. Applying it literally is also self-defeating: the declaration IS
    the detector, so disclosed = 1 exactly when sponsorship is detected, sigma
    collapses to 0, and f3 is 1.0 everywhere.

    IT UNDER-COUNTS, AND THAT CAVEAT IS PART OF THE NUMBER. The flag is
    self-declared: a creator who takes money and does not tick the box is
    invisible. So a high f3 means "no DECLARED sponsorship", never "no
    sponsorship". The error direction is the safe one -- sponsorship is never
    invented -- but the claim must be stated in the weaker form.

    THE DESCRIPTION-REGEX ALTERNATIVE WAS MEASURED AND REJECTED. Over the 364
    videos without the flag, AFFILIATE_RE matches 171 (47%) because every tech
    channel links Amazon, and SPONSORED_RE's 20 hits are negations and business
    solicitations -- "I am in NO WAY affiliated or sponsored by Logitech". Do not
    add it back as a recall improvement; its hits are the opposite of its
    construct.

    SCOPED TO YOUTUBE ONLY (decision, 2026-08-04). Amazon's incentivised-review
    population was removed by FTC-driven platform policy in October 2016 --
    before this project existed. There is no structural way for undisclosed
    sponsorship to appear in Amazon review text: the population that would
    carry it was deleted at the source, years ago. Any nonzero promo_prob a
    future classifier assigned to an Amazon unit would be noise, not signal,
    and folding it into sigma would let false positives on a source that
    cannot carry the phenomenon dilute a factor meant to measure a source that
    can. YouTube is different: sponsorship disclosure is a live, ongoing
    practice on that platform (a creator's video description, "#ad" / "sponsored
    by"), so a promo_prob computed there is measuring something that can
    actually occur. Filtering to source == "youtube" here is what makes that
    distinction structural rather than a note in a docstring someone can miss.
    """
    scored = [
        u for u in units
        if getattr(u, "source", None) == "youtube"
        and getattr(u, "video_sponsored", None) is not None
    ]
    # f3 is a SHARE, so its resolution is 1/n: ungated, three comments on one
    # sponsored video score 0.000 -- the factor's most extreme value, off three
    # units. Same gate, same value and same reason as N_SRC and F5_SRC_MIN.
    if len(scored) < F3_SRC_MIN:
        return None
    om = np.array([effective_weight(u) for u in scored], dtype=float)
    sig = np.array([1.0 if u.video_sponsored else 0.0 for u in scored], dtype=float)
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
        # PLATFORM, not raw source -- every consumer of this generator is a
        # cross-platform view (f4's distributions, per-aspect divergence), and
        # those must not treat a video and its own comments as two independent
        # sources. See PLATFORM_OF.
        yield platform_of(u.source), effective_weight(u), scores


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


def _excess_pair_distance(source_a: str, source_b: str, raw_distance: float) -> float:
    """
    raw_distance minus this pair's MEASURED baseline JS distance
    (F4_BASELINE_PAIR_DISTANCE), floored at 0 -- "how much MORE these two
    platforms disagree about this product than they typically disagree
    about any product", not the raw disagreement itself. See that
    constant's own comment for what it corrects, the measurement behind
    it, and why a pair naming "reddit" is deliberately absent.

    An unmeasured pair (currently anything involving reddit) gets baseline
    0.0 -- raw_distance passes through unchanged, i.e. exactly today's
    uncalibrated behaviour -- rather than a guessed correction for a
    platform this was never measured against.

    Floored at 0, never negative: two sources CAN disagree less than their
    own baseline (an unusually consistent product), and that is real
    evidence of agreement, not a quantity to be inflated back up.
    """
    baseline = F4_BASELINE_PAIR_DISTANCE.get(frozenset({source_a, source_b}), 0.0)
    return max(0.0, raw_distance - baseline)


def f4_cross_platform_agreement(
    credible: Sequence, aspect: Optional[str] = None
) -> Optional[float]:
    """
    d_bar = mean over source pairs of EXCESS sqrt(JSD(Q_a, Q_b))
    f4    = exp(-d_bar / D0)

    Q is the TWO-BIN direction distribution, not the three-bin sentiment one --
    neutral mass abstains rather than counting as a third position. The full
    argument and the measurement behind it are in
    source_direction_distributions; the short version is that abstention is not
    contradiction, and the neutral rate was measured to be a platform constant
    (corr between the two sources' neutral rates across products: -0.032).

    EXCESS, NOT RAW, DISTANCE -- baseline-calibrated per source pair. Even two
    sources that agreed perfectly about a product still show a nonzero raw JS
    distance from their own structural selection effects (a purchase-gated
    marketplace reads more positive than an open comment section, independent
    of any one product) -- see F4_BASELINE_PAIR_DISTANCE for the measurement.
    Charging every product that same roughly-constant amount is not a
    property of the product. _excess_pair_distance subtracts it per pair,
    floored at 0, and passes an unmeasured pair through unchanged.

    Returns None with fewer than two qualifying sources -- single-source mode.
    See constants.WHY_NOT_1_MINUS_JSD for why this is not 1 - JSD.
    """
    dists = source_direction_distributions(credible, aspect=aspect)
    keys = sorted(dists)
    if len(keys) < 2:
        return None
    pair_distances = [
        _excess_pair_distance(a, b, jensen_shannon_distance(dists[a], dists[b]))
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


def aspect_overall_distribution(
    credible: Sequence, aspect: str, min_units: int = N_SRC
) -> Optional[tuple[tuple[float, float, float], int]]:
    """
    ONE merged (positive, neutral, negative) distribution for an aspect,
    pooled across every qualifying unit regardless of source -- the
    single-set counterpart to source_sentiment_distributions.

    per_aspect_divergence needs TWO sources clearing N_SRC each, which is why
    it exists for a ceiling of 33 of 330 products (absa.py's own measured
    number). Most products that mention an aspect at all still fail that gate
    on ONE source alone. This function answers a narrower, more available
    question -- "what does the evidence say about the battery", not "do our
    two platforms agree about it" -- for a dashboard section that would
    otherwise be blank for the other ~90% of products.

    Returns (distribution, n_units), or None below `min_units` qualifying
    units. Same N_SRC gate as everywhere else pooled evidence is thin.
    """
    entries = [(w, scores) for _, w, scores in _scored_units(credible, aspect)]
    if len(entries) < min_units:
        return None
    wsum = sum(w for w, _ in entries)
    if wsum <= 0:
        return None
    dist = [
        sum(w * float(s.get(k, 0.0)) for w, s in entries) / wsum
        for k in SENTIMENT_KEYS
    ]
    total = sum(dist)
    if total <= 0:
        return None
    return tuple(v / total for v in dist), len(entries)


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

    NOT USED BY f5 SINCE 2026-08-02 (E7) -- `spike_excess` replaced it. Retained
    as the standing witness for why, the same way diagnose_f5 still computes the
    pooled basis it argued against.

    IT COMPARES AN OBSERVED MAXIMUM AGAINST A MEAN EXPECTATION, and those are
    not comparable. `busiest` is a maximum over n overlapping windows; `expected`
    is the average count per window. A maximum over many windows exceeds the
    mean by construction, so this exceeds 1.0 for a stream with nothing whatever
    wrong with it. Measured over 378 real product-sources with matched Poisson
    nulls (`src.eval.calibrate_f5`):

        spike_ratio under a POISSON null   mean 10.15   median 7.70
        share of null streams above 1.0    100.0%

    The penalty applied clip((spike - 1) / 3, 0, 1), which saturates at spike >=
    4, so 98.7% of real sources took the FULL 0.4 weight as a constant -- which
    is why nothing scored above 0.6 and why the factor did not discriminate. It
    accounted for 96.3% of f5's misplaced zero point; burstiness, over the same
    nulls, came out at -0.0015, i.e. correct.

    Its residual variation tracked source DENSITY, not manipulation: the only 5
    sources that escaped saturation were the densest (n ~ 300 over 360-825 days,
    against a median span of 1655 days), because max/mean falls as the expected
    per-window count rises.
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


def _busiest_window(days: np.ndarray, window_days: float) -> int:
    """Most arrivals in any window of `window_days` starting at an arrival."""
    d = np.sort(days)
    ends = np.searchsorted(d, d + window_days, side="left")
    return int((ends - np.arange(d.size)).max())


def _quantise_windows(x: float) -> float:
    """Round to 2 significant figures, so nearby spans share a cache entry."""
    if x <= 0:
        return 0.0
    return round(x, -math.floor(math.log10(x)) + 1)


@lru_cache(maxsize=8192)
def _expected_busiest_window(n: int, n_windows_q: float, window_days: float) -> float:
    """
    E[busiest window] for n arrivals spread UNIFORMLY over n_windows_q windows.

    This is the denominator `spike_ratio` should always have had. It is
    estimated by simulation because the scan-statistic expectation has no
    convenient closed form at these sample sizes, and simulation is honest about
    what it is doing where an asymptotic approximation would not be.

    DETERMINISTIC. The seed is fixed and derived from the arguments, so the same
    stream always yields the same score -- a trust score that changed between
    two runs on identical evidence would be indefensible. Memoised because a
    demo rescoring the same product must not pay for it twice. Measured cost:
    2.5 ms per source, 0.9 s for the whole 378-source corpus, 12 ms for the
    largest source in it (n=1386 over 3,000 days).

    `n_windows_q` is span/window quantised by `_quantise_windows` to 2
    significant figures. The expectation varies smoothly and sub-linearly in it,
    so <=0.5% of quantisation error sits well under the ~1% sampling error --
    and without it the cache is useless in exactly the case that needs it most.
    Measured: at 3 decimal places, 40 null draws of ONE source produced 40
    misses and 0 hits, because each draw's random span differs in the third
    decimal. That turned a 200-sim estimate into a 200-sim estimate PER DRAW.
    """
    if n < 2 or n_windows_q <= 1.0:
        return float(n)
    span = n_windows_q * window_days
    rng = np.random.default_rng(SEED + n * 1_000_003 + int(n_windows_q * 1000))
    return float(np.mean([
        _busiest_window(rng.uniform(0.0, span, size=n), window_days)
        for _ in range(F5_NULL_SIMS)
    ]))


def spike_excess(timestamps: Sequence,
                 window_days: float = F5_SPIKE_WINDOW_DAYS) -> Optional[float]:
    """
    Busiest window, against what the busiest window would be if arrival were
    uniform. 1.0 = exactly as concentrated as chance predicts.

    THE FIX TO `spike_ratio` (E7, 2026-08-02), and it is a like-for-like
    correction rather than a retuning: the observed value is a MAXIMUM, so the
    reference it is divided by has to be the expected MAXIMUM, not the expected
    mean. See `spike_ratio` for what the old denominator did.

    Burstiness looks at gap variability and can miss a single large spike inside
    otherwise normal traffic, which is why a spike term exists at all. That
    rationale was right and the measurement supports keeping it -- against
    planted campaigns (60 uniform arrivals over a year, plus k inside one day):

        k                          0      10      20      40      80
        f5, spike term FIXED    0.982   0.809   0.562   0.464   0.393
        f5, spike term DROPPED  0.961   0.928   0.872   0.780   0.654

    A +40 campaign sits 25.7 sd below the honest mean with the term fixed, and
    2.9 sd below it without. Dropping the term was measured and rejected on
    exactly this: it ties on the null and on corpus spread, and corpus spread is
    separation among mostly-HONEST streams, which is not detection power.
    """
    if len(timestamps) < 2:
        return None
    days = np.sort(np.array([t.timestamp() for t in timestamps], dtype=float)) / 86400.0
    span = float(days[-1] - days[0])
    if span <= window_days:
        return None  # one window cannot be busier than itself
    expected = _expected_busiest_window(
        len(days), _quantise_windows(span / window_days), window_days
    )
    if expected <= 0:
        return None
    return _busiest_window(days, window_days) / expected


def f5_penalty(timestamps: Sequence) -> Optional[float]:
    """
    THE f5 penalty term, on a bare timestamp list. ONE definition, three callers.

        penalty = clip(0.6 * max(0, B_n) + 0.4 * clip((excess - 1)/3, 0, 1), 0, 1)

    Only POSITIVE burstiness is penalised: suspiciously regular arrival is odd
    but is not a review campaign.

    Production f5, `src.eval.diagnose_f5` and `src.eval.calibrate_f5` all call
    THIS, rather than restating the arithmetic as all three previously did. Three
    copies of one formula is the drift each of their docstrings warns about, and
    when the spike denominator changed here it was what made two of them silently
    start measuring a formula that no longer existed.

    WHAT CHANGED (E7, 2026-08-02): the spike denominator, and nothing else. The
    weights are untouched -- they were never the problem. Over 378 real
    product-sources with matched Poisson nulls:

        f5 on a POISSON null    0.594  ->  0.974
        f5 observed, mean       0.391  ->  0.681
        f5 observed, sd         0.144  ->  0.226      (it discriminates now)
        f5 observed, range   0.02-0.66 -> 0.05-1.00

    The residual 0.026 between the null and a perfect 1.0 is the rectification
    bias of max(0, B): B_n is centred on 0 under the null, and clipping the
    negative half leaves E[max(0, B_n)] = 0.0253 > 0. That is the only floor
    left, it is small, and it is stated rather than absorbed into a weight.

    WHAT THIS DOES NOT SETTLE. Observed mean 0.681 against a null of 0.974: real
    review arrival is genuinely, systematically more bursty than random, because
    launches, sales and solicitation emails are real and are not campaigns. The
    null fixes WHERE ZERO IS, provably and independently of this corpus. It does
    not say what NORMAL organic arrival looks like, and there is no null to
    appeal to for that -- see NEXT_STEPS.md.
    """
    stamps = list(timestamps)
    b = burstiness(stamps)
    if b is None:
        return None
    excess = spike_excess(stamps)
    s = 0.0 if excess is None else min(1.0, max(0.0, (excess - 1.0) / F5_SPIKE_DIVISOR))
    return min(1.0, max(0.0, F5_BURST_WEIGHT * max(0.0, b) + F5_SPIKE_WEIGHT * s))


def _f5_penalty(units: Sequence) -> Optional[float]:
    """
    Computed on positive-sentiment units and on all units, reporting the WORSE
    of the two. A burst of praise is a campaign; a burst of complaints after a
    bad firmware update is real signal about the product. Taking the max is safe
    here because it is always exactly two views of ONE stream -- unlike the
    across-source combination below, where a max would be biased by how many
    sources happen to exist.
    """
    def one(subset) -> Optional[float]:
        return f5_penalty(
            [u.timestamp for u in subset if getattr(u, "timestamp", None)]
        )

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

    ZERO POINT FIXED 2026-08-02 (E7). The old note here said the basis was fixed
    but the calibration was not, and that per-source f5 averaged ~0.35 with
    nothing above ~0.53. The cause was not a threshold: `spike_ratio` compared a
    maximum against a mean and saturated for 98.7% of sources, pinning a flat
    0.4 penalty on everything and capping f5 at 1 - 0.4 = 0.6. It is gone; see
    `burst_penalty`. A Poisson stream now scores 0.974 rather than 0.594, and
    observed f5 spans 0.03-1.00 with sd 0.236 rather than 0.02-0.66 with sd
    0.144.

    STILL OPEN, and it must travel with any reported f5: observed mean 0.649
    against a null of 0.974. Real review arrival IS genuinely more bursty than
    random -- launches, sales and solicitation emails are real and are not
    campaigns -- so a low f5 is not by itself evidence of a campaign. The null
    settles where zero is; nothing settles what normal is.

    BORROWED TIMESTAMPS ARE EXCLUDED (`timestamp_inherited`, schema.py). Same
    principle as the no-pooling rule above, one level down: a unit whose time
    came from its container carries no independent arrival event, and 26 copies
    of one post's time read as a 26-unit burst fired in zero seconds. That is
    manufactured signal of exactly the kind this factor exists to detect, so it
    is removed at the input rather than corrected for afterwards. The unit
    still counts everywhere else; only f5 declines to place it in time. No unit
    in the batch corpus sets the flag, so every figure quoted above stands.
    """
    by_source: dict[str, list] = defaultdict(list)
    for u in credible:
        if getattr(u, "timestamp", None) is None:
            continue
        if getattr(u, "timestamp_inherited", False):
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


def _f6_informativeness_weight(unit) -> float:
    """1.0 for a unit with no informativeness estimate -- absence of an
    estimate is not evidence of low value, same rule fabrication_prob/
    irrelevance_prob already follow. Only a unit informativeness.py actually
    scored gets discounted or boosted."""
    w = getattr(unit, "informativeness_weight", None)
    return w if w is not None else 1.0


def f6_evidence_sufficiency_weighted(credible: Sequence) -> Optional[float]:
    """
    ABLATION VARIANT of f6, NOT the production factor. Never called from
    compute_all_factors/compute_trust_score -- see src/eval/
    e18_informativeness_ablation.py, which is the only caller, and this
    function's own reason for existing.

    NOT simply "fold informativeness into the same per-unit weight Kish
    already uses", and that was tried first -- caught by this module's own
    test suite (test_informativeness.py), not by inspection. Kish's N_eff
    is SCALE-INVARIANT to a uniform reweighting: N_eff = (sum w)^2 / sum(w^2)
    depends only on the RELATIVE spread of weights, so multiplying every
    unit's weight by the same 0.15 (all-LOW-tier) changes nothing -- a
    product with 30 units of "Excellent!" got IDENTICAL N_eff to 30 detailed
    reviews under that first version. That is exactly backwards from "150
    reviews saying 'Excellent!' do not provide 150 pieces of evidence",
    which is the whole reason this ablation exists.

    So the two effects are computed separately and multiplied, not fused
    into one Kish call:
      - `base_n_eff`: Kish effective N on effective_weight ALONE, identical
        to the baseline f6 -- still captures source-mixing inequality
        (a product split across low- and high-lambda sources) exactly as
        before.
      - `avg_info`: the mean informativeness weight across credible units,
        itself weighted by effective_weight (so a high-lambda source's
        informativeness counts for more, consistent with every other
        average in this project) -- THIS is what actually scales down a
        uniformly low-information product, because it is a plain weighted
        mean, not a Kish ratio, and plain means are not scale-invariant.

    A unit with no informativeness estimate contributes weight 1.0 to
    avg_info (_f6_informativeness_weight's own rule) -- absence of an
    estimate is not evidence of low value, so a product where nothing was
    ever scored reproduces baseline f6 exactly, verified in
    test_informativeness.py.

    WHY A SEPARATE FUNCTION, NOT A CHANGE TO f6 ITSELF: the whole point of
    an ablation is comparing two versions against the SAME held-out target
    (once E5 has real annotator data). Overwriting f6_evidence_sufficiency
    directly would make that comparison impossible to run after the fact --
    there would be no baseline left to compare against, and every existing
    corpus_scores.json number computed with the old f6 would become
    silently incomparable to anything computed after the change. This
    function is deliberately inert in production until measured.
    """
    if not credible:
        return 0.0
    base_n_eff = kish_effective_n(effective_weight(u) for u in credible)
    total_w = sum(effective_weight(u) for u in credible)
    if total_w <= 0:
        return 0.0
    avg_info = sum(effective_weight(u) * _f6_informativeness_weight(u)
                   for u in credible) / total_w
    n_eff = base_n_eff * avg_info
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
        # ALL units, like f1 -- measuring the sponsored share of a set the
        # sponsored units were already filtered out of returns 1.0 for everyone.
        "f3": f3_sponsorship_independence(units),
        "f4": f4_cross_platform_agreement(credible),
        "f5": f5_temporal_consistency(credible),
        "f6": f6_evidence_sufficiency(credible),
    }
