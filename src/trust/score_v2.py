"""
Trust Score v2: evidence sufficiency as a gate, over on-topic evidence.

OPT-IN. The production score is src.trust.score.compute_trust_score and stays
exactly as it is: the held-out protocol (data/annotation_heldout/
PROTOCOL_frozen_before_annotation.json, rule 4) forbids changing it until E19
has run. v2 is selected with TRUTHIFIED_TRUST_MODEL=v2 and is registered as a
secondary hypothesis in docs/e19_amendment_2_trust_v2.md.

WHAT E5 SAID WAS WRONG WITH v1, AND WHAT EACH CHANGE ANSWERS

  1. Off-topic evidence counted as evidence. Whole Reddit threads about a
     different subject sat in the credible set at the highest source weight.
     -> src.intelligence.topicality removes off-topic threads and gives every
        conversational unit a relevance weight. Calibrated without human
        labels, on products no annotator rated.

  2. Evidence Sufficiency was an additive 12% term. A product with three
     on-topic reviews could score 60+ because five "quality" factors computed
     on those three reviews looked fine. The paper's own reading of f6 is that
     it "measures how much we know, not how believable it is" -- which is an
     argument for it to LIMIT the score, not to be averaged into it.
     -> S = 100 * g * Q, where g is sufficiency of usable evidence and Q is
        the weighted mean of the quality factors f1..f5.

  3. Reviewer Credibility was flat by construction.
     -> credibility.CREDIBILITY_MODEL = "v2" (already built and pre-registered
        as E19 amendment 1). The caller selects it; this module does not flip
        a global.

WHAT DID NOT CHANGE
    The factor weights. Q uses DEFAULT_WEIGHTS for f1..f5, renormalised over
    the factors available, exactly as v1 does. No weight, threshold or
    constant in v2 was fitted to a human rating.

THE EXPLANATION IS STILL EXACT
    S/100 = g * sum_i w'_i f_i = sum_i (g w'_i) f_i. Each quality factor's
    contribution is g * w'_i * f_i and the contributions sum to the score, so
    the breakdown remains the computation itself rather than an estimate of
    it. g and every f_i lie in [0, 1] and the w'_i sum to 1, so S is in
    [0, 100].
"""

from __future__ import annotations

import math
import os
from typing import Optional, Sequence

from src.trust import factors as F
from src.trust.bootstrap import bootstrap_confidence_interval
from src.trust.constants import (
    B_BOOT,
    CI_MAX,
    F_MIN,
    FACTOR_KEYS,
    KAPPA,
    N_MIN,
    N_SRC,
    SIGMA_CAL,
)
from src.trust.score import band_for, compute_trust_score
from src.trust.weights import DEFAULT_WEIGHTS

QUALITY_KEYS = ("f1", "f2", "f3", "f4", "f5")
GATE_KEY = "f6"


def trust_model() -> str:
    """'v1' unless TRUTHIFIED_TRUST_MODEL=v2. Read each call so a test or a
    script can switch without re-importing."""
    return "v2" if os.environ.get("TRUTHIFIED_TRUST_MODEL", "v1").strip().lower() == "v2" else "v1"


def _relevance_weight(unit) -> float:
    """1.0 for a unit topicality never scored: absence of an estimate is not
    evidence of irrelevance, the rule every other per-unit estimate follows."""
    w = getattr(unit, "relevance_weight", None)
    return 1.0 if w is None else float(w)


def f6_usable_evidence(credible: Sequence) -> float:
    """
    g = 1 - exp(-N_use / KAPPA),  N_use = N_eff * mean relevance weight.

    N_eff is the same Kish effective sample size v1's f6 uses. It is
    scale-invariant, so multiplying every unit's weight by its relevance
    would change nothing for a product whose units are all equally doubtful;
    the mean relevance is therefore applied as a separate factor, the same
    construction factors.f6_evidence_sufficiency_weighted uses for
    informativeness. With every relevance weight at 1.0 this is v1's f6
    exactly.
    """
    if not credible:
        return 0.0
    weights = [F.effective_weight(u) for u in credible]
    total = sum(weights)
    if total <= 0:
        return 0.0
    n_eff = F.kish_effective_n(weights)
    mean_rel = sum(w * _relevance_weight(u) for w, u in zip(weights, credible)) / total
    return 1.0 - math.exp(-n_eff * mean_rel / KAPPA)


def quality_weights(available: Sequence[str], weights: Optional[dict] = None) -> dict[str, float]:
    """DEFAULT_WEIGHTS restricted to the available quality factors, summing to 1."""
    weights = weights or DEFAULT_WEIGHTS
    keys = [k for k in QUALITY_KEYS if k in available]
    total = sum(weights[k] for k in keys)
    if not keys or total <= 0:
        return {}
    return {k: weights[k] / total for k in keys}


def gated_score(factor_values: dict, gate: float,
                weights: Optional[dict] = None) -> tuple[Optional[float], dict[str, float]]:
    """(S, w') with S = 100 * gate * sum_i w'_i f_i over available f1..f5."""
    available = [k for k in QUALITY_KEYS if factor_values.get(k) is not None]
    w = quality_weights(available, weights)
    if not w:
        return None, {}
    quality = sum(w[k] * factor_values[k] for k in w)
    return 100.0 * gate * quality, w


def compute_trust_score_v2(
    opinion_units: Sequence,
    weights: Optional[dict] = None,
    n_iterations: int = B_BOOT,
    sigma_cal: float = SIGMA_CAL,
) -> dict:
    """
    Same result shape as compute_trust_score, plus `trust_model`, `gate`,
    `quality` and `raw_score`.

    Expects the caller to have run the v2 pipeline order:
    sentiment -> topicality.apply_topicality -> fabrication -> relevance ->
    informativeness -> sponsorship -> credibility (v2).

    `raw_score` is the gated score computed whenever any quality factor
    exists, including for products the refusal gate declines. It is what the
    evaluation correlates against human judgement, so that v1 and v2 are
    compared on the same products; `trust_score` is None on a refusal, as in
    v1.
    """
    units = list(opinion_units)
    # Everything that is not the number -- counts, ledgers, the refusal gate --
    # is v1's, computed once and without its bootstrap.
    result = compute_trust_score(units, weights=weights, n_iterations=0, sigma_cal=sigma_cal)
    result["trust_model"] = "v2"

    credible = F.credible_subset(units)
    factor_values = F.compute_all_factors(units, credible)
    gate = f6_usable_evidence(credible)
    factor_values[GATE_KEY] = gate
    score, w_used = gated_score(factor_values, gate, weights)

    result["factors"] = {k: factor_values[k] for k in FACTOR_KEYS}
    result["gate"] = gate
    result["quality"] = (score / (100.0 * gate)) if score is not None and gate > 0 else None
    result["raw_score"] = score
    result["trust_score"] = None
    result["confidence_interval"] = None
    result["ci_width"] = None
    result["contributions"] = {}
    result["weights_used"] = {}

    if result["refused"]:
        return result
    available = [k for k in FACTOR_KEYS if factor_values.get(k) is not None]
    if score is None or len(available) < F_MIN:
        result["refused"] = True
        result["refusal_reason"] = (
            f"Only {len(available)} of {len(FACTOR_KEYS)} factors are computable; "
            f"at least {F_MIN} are required."
        )
        return result

    result["factors_available"] = available
    result["factors_unavailable"] = [k for k in FACTOR_KEYS if k not in available]
    result["trust_score"] = score
    # The weight a quality factor carries in the final number is g * w'_i.
    result["weights_used"] = {k: gate * w for k, w in w_used.items()}
    result["contributions"] = {
        k: {
            "weight": gate * w_used[k],
            "value": factor_values[k],
            "contribution": gate * w_used[k] * factor_values[k],
            "share_of_score": (100.0 * w_used[k] * factor_values[k] / result["quality"])
            if result["quality"] else 0.0,
        }
        for k in w_used
    }

    def score_sample(sample) -> Optional[float]:
        sub = F.credible_subset(sample)
        if not sub:
            return None
        vals = F.compute_all_factors(sample, sub)
        vals["f5"] = factor_values["f5"]  # pinned, for the reason score.py gives
        value, _ = gated_score(vals, f6_usable_evidence(sub), weights)
        return value

    if n_iterations > 0:
        ci = bootstrap_confidence_interval(units, score_sample,
                                           n_iterations=n_iterations, sigma_cal=sigma_cal)
        if ci:
            result["confidence_interval"] = ci
            result["ci_width"] = ci[1] - ci[0]

    band, blurb = band_for(score)
    result["band"] = band
    result["band_blurb"] = blurb
    result["display_number"] = result["ci_width"] is None or result["ci_width"] <= CI_MAX
    return result


# ------------------------------------------------------------ live pipeline
# Two calls a pipeline makes so that v2 is one environment variable away and
# v1 is byte-for-byte what it was: both are no-ops / pass-throughs under v1.

def prepare_units(units: Sequence, title: Optional[str]) -> Optional[dict]:
    """
    Call after sentiment and BEFORE relevance.apply_relevance_filter.

    Under v2: marks off-topic threads, sets relevance weights and re-applies
    reviewer credibility with the v2 estimator. Under v1: does nothing and
    returns None.
    """
    if trust_model() != "v2":
        return None
    from src.intelligence import credibility, topicality

    ledger = topicality.apply_topicality(units, title or "")
    previous = credibility.CREDIBILITY_MODEL
    credibility.CREDIBILITY_MODEL = "v2"
    try:
        credibility.apply_credibility(units)
    finally:
        credibility.CREDIBILITY_MODEL = previous
    return ledger


def score_units(units: Sequence, **kwargs) -> dict:
    """compute_trust_score under v1, compute_trust_score_v2 under v2."""
    if trust_model() == "v2":
        return compute_trust_score_v2(units, **kwargs)
    return compute_trust_score(units, **kwargs)


__all__ = [
    "compute_trust_score_v2", "f6_usable_evidence", "gated_score",
    "prepare_units", "quality_weights", "score_units", "trust_model",
]
