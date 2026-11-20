"""
The Explainable Trust Score.

    TS(p) = 100 * sum_{i in available} w_i * f_i(p) / sum_{i in available} w_i

Factors live in factors.py, weights in weights.py, the interval in bootstrap.py,
and every constant in constants.py. This module only orchestrates and enforces
the refusal gate.

Status of the six factors right now:

  f1 Authenticity            LIVE, but on a PLACEHOLDER phi (see below)
  f2 Reviewer Credibility    returns None until credibility.py exists
  f3 Sponsorship Independence returns None until sponsorship.py exists
  f4 Cross-Platform Agreement LIVE -- but needs >= 2 sources, so None until the
                              Reddit/YouTube collectors land
  f5 Temporal Consistency    LIVE and real (needs only timestamps)
  f6 Evidence Sufficiency    LIVE and real

Unavailable factors are dropped and the remaining weights renormalised, so the
score is always well-formed and always reports which factors it used.
"""

from __future__ import annotations

import hashlib
from typing import Optional, Sequence

from src.trust import factors as F
from src.trust.bootstrap import bootstrap_confidence_interval
from src.trust.constants import (
    B_BOOT,
    CI_MAX,
    F_MIN,
    FACTOR_KEYS,
    FACTOR_MEANING,
    FACTOR_NAMES,
    N_MIN,
    N_SRC,
    SCORE_BANDS,
    SIGMA_CAL,
    TAU_FAB,
    TAU_PROMO,
    TAU_RELEVANCE,
)
from src.trust.weights import DEFAULT_WEIGHTS, renormalise

# --------------------------------------------------------------------------
# PLACEHOLDER fabrication probability -- OFF by default (use_placeholder=False
# since 2026-08-02), kept only for demos and old tests.
#
# Live f1 comes from src/intelligence/heuristic_fabrication.py (label-free
# signals). The XGBoost detector this once waited for (fake_detect.py) was
# built, failed the cross-domain transfer test (Ott, ROC-AUC 0.52) and is not
# used in production -- see services.FACTOR_INFO["f1"]. When enabled, this
# placeholder is DETERMINISTIC, derived by hashing
# the unit's identity. That matters: the previous implementation drew a fresh
# random value on every call, including inside every bootstrap iteration, so the
# confidence interval measured the random number generator instead of the data.
#
# A placeholder must be stable for the same unit. This one is.
# --------------------------------------------------------------------------
PLACEHOLDER_FABRICATION_MEAN = 0.15
PLACEHOLDER_FABRICATION_JITTER = 0.05


def placeholder_fabrication_probability(unit) -> float:
    """Deterministic pseudo-random phi in [mean-jitter, mean+jitter] for one unit."""
    # `timestamp` is Optional. Calling .isoformat() on None raised AttributeError,
    # which apply_placeholder_fabrication then swallowed via an `except
    # AttributeError` written for frozen dataclasses -- so phi silently stayed
    # None for every timestamp-less unit and f1 reported "not available".
    # Measured 2026-07-30 on the Flipkart source (no timestamps at all): every
    # Flipkart-only product lost f1, leaving f6 alone to carry the score, and
    # the Hindware chimney came out at exactly 100.0. Only the SEED is affected
    # by using a sentinel here; phi's distribution is unchanged.
    stamp = unit.timestamp.isoformat() if unit.timestamp is not None else "no-timestamp"
    key = f"{unit.source}|{unit.author_hash}|{stamp}"
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    fraction = int.from_bytes(digest[:8], "big") / float(1 << 64)  # in [0, 1)
    lo = max(0.0, PLACEHOLDER_FABRICATION_MEAN - PLACEHOLDER_FABRICATION_JITTER)
    hi = PLACEHOLDER_FABRICATION_MEAN + PLACEHOLDER_FABRICATION_JITTER
    return lo + fraction * (hi - lo)


def apply_placeholder_fabrication(units: Sequence) -> None:
    """Fill in phi for any unit the real detector has not scored yet."""
    for u in units:
        if getattr(u, "fabrication_prob", None) is None:
            try:
                u.fabrication_prob = placeholder_fabrication_probability(u)
            except AttributeError:
                pass  # frozen/immutable objects: leave phi as None


def band_for(score: float) -> tuple[str, str]:
    # Match on the lower bound only. The bands are integer-valued and contiguous
    # (0-39, 40-59, 60-79, 80-100), so testing `low <= score <= high` left every
    # FRACTIONAL score between two bands unmatched: 59.4 was neither "Mixed"
    # (<= 59) nor "Reasonably trustworthy" (>= 60), and fell through to
    # "Unknown". Real scores are floats, so the gaps at 39-40, 59-60 and 79-80
    # were reachable -- two of the five India demo products landed in one.
    # SCORE_BANDS is ordered high-to-low, so the first lower bound the score
    # clears is its band.
    for low, _high, label, blurb in SCORE_BANDS:
        if score >= low:
            return label, blurb
    return "Unknown", ""


def _weighted_sum(factor_values: dict, weights: dict) -> tuple[Optional[float], list[str]]:
    available = [k for k in FACTOR_KEYS if factor_values.get(k) is not None]
    if not available:
        return None, []
    w = renormalise(weights, available)
    return 100.0 * sum(w[k] * factor_values[k] for k in available), available


def compute_trust_score(
    opinion_units: Sequence,
    weights: Optional[dict] = None,
    n_iterations: int = B_BOOT,
    sigma_cal: float = SIGMA_CAL,
    use_placeholder: bool = False,
    weight_version_id: Optional[int] = None,
) -> dict:
    """
    Assess one product's evidence base.

    Returns a dict that is always well-formed. When the refusal gate trips,
    `refused` is True and `trust_score` is None -- a refusal is a first-class
    outcome recorded with its reason, not an error.

    `use_placeholder` DEFAULTS TO FALSE SINCE 2026-08-02, so f1 is reported as
    unavailable rather than computed from an invented phi. It was True, which
    meant every score silently included an authenticity factor derived from a
    hash of the author id.

    The detector is still deliberately NOT wired in here, but THE REASON CHANGED
    TWICE and the current one is not E2's. History, because the two failures
    look alike and are not:

      - Until 2026-08-03 the objection was E2: the Salminen-trained model was a
        machine-generated-text detector, scoring F1 0.017 / ROC-AUC 0.518 on Ott
        -- chance against human beings paid to write convincing lies. What it
        separated was GPT-2 output from human writing, and every unit here is
        human-written.
      - That was answered by RETRAINING on Ott itself (5-fold CV 0.831 accuracy
        / 0.905 ROC-AUC), and f1 was switched on 2026-08-03 with the
        hotels-to-electronics transfer flagged as unvalidated.
      - E9b then measured that transfer: ROC-AUC **0.550**, 95% CI
        [0.419, 0.681], against 100 blind labels of this corpus. The flagged
        band is 30% "not real use" and the clean band 23%. So the retrained
        detector fails too -- not for E2's reason, but because deception cues
        learned on hotel reviews do not appear in electronics reviews.

    Switching it on drops ~8% of units from EVERY factor, not just f1: phi sets
    credible-subset membership and omega = LAMBDA[source] * (1 - phi) for f2,
    f3, f5, f6 and the sentiment distributions. A cut that ranks genuine and
    fabricated text about equally, applied to all of them, is worse than no cut.

    CONSEQUENCE, which must travel with any reported score: the Trust Score runs
    on f2, f3, f4, f5 and f6, with f1 unavailable (E9b). f3 was rebuilt
    2026-08-04 on YouTube's creator-declared paid-promotion flag (E12) and is
    computable wherever a product has enough YouTube evidence. That is still a
    thinner instrument than the six-factor design promises, and saying so is the
    point -- a default that hid the gap behind a number is what this replaced.

    E9b's 100 labels are LLM-produced rather than the specified human
    hand-check, so f1's disablement is the conservative reading of a finding
    that is itself awaiting replication.

    Pass use_placeholder=True to restore the old behaviour for a demo or a
    regression test; nothing in the scoring path does.
    """
    units = list(opinion_units)
    weights = weights or DEFAULT_WEIGHTS

    if use_placeholder:
        apply_placeholder_fabrication(units)

    credible = F.credible_subset(units)
    per_source: dict[str, int] = {}
    for u in credible:
        per_source[u.source] = per_source.get(u.source, 0) + 1
    # Counted over PLATFORMS, not raw sources. A product evidenced only by one
    # video plus that video's own comment section has two `source` values and
    # exactly one independent platform, and reporting it as multi-source would
    # overstate the evidence base in the one place a reader most relies on.
    # per_source itself stays keyed by raw source -- the UI needs to show
    # "creator review" and "viewer comments" separately.
    n_platforms = len({F.platform_of(u.source) for u in credible})

    n_excluded_fab = sum(
        1
        for u in units
        if getattr(u, "fabrication_prob", None) is not None and u.fabrication_prob > TAU_FAB
    )
    n_excluded_promo = sum(
        1
        for u in units
        if getattr(u, "promo_prob", None) is not None and u.promo_prob > TAU_PROMO
    )
    excluded_irrelevant = [
        u
        for u in units
        if getattr(u, "irrelevance_prob", None) is not None
        and u.irrelevance_prob > TAU_RELEVANCE
    ]
    n_excluded_irrelevant = len(excluded_irrelevant)
    # Per-reason ledger. "17 comments excluded" is a number a reader has to
    # take on trust; "12 about the video, 3 giveaway entries, 2 questions" is
    # one they can check against the evidence list.
    irrelevant_by_reason: dict[str, int] = {}
    for u in excluded_irrelevant:
        key = getattr(u, "irrelevance_reason", None) or "unspecified"
        irrelevant_by_reason[key] = irrelevant_by_reason.get(key, 0) + 1

    result = {
        "trust_score": None,
        "confidence_interval": None,
        "ci_width": None,
        "band": None,
        "band_blurb": None,
        "display_number": False,
        "factors": {},
        "contributions": {},
        "factors_available": [],
        "factors_unavailable": [],
        "weights_used": {},
        "n_total": len(units),
        "n_credible": len(credible),
        "n_credible_per_source": per_source,
        "n_eff": F.kish_effective_n(F.effective_weight(u) for u in credible)
        if credible
        else 0.0,
        "n_excluded_fabrication": n_excluded_fab,
        "n_excluded_promotion": n_excluded_promo,
        "n_excluded_irrelevant": n_excluded_irrelevant,
        "excluded_irrelevant_by_reason": irrelevant_by_reason,
        "single_source": n_platforms < 2,
        "n_platforms": n_platforms,
        "refused": False,
        "refusal_reason": None,
        "weight_version_id": weight_version_id,
        "placeholder_factors": ["f1"] if use_placeholder else [],
    }

    # ---------------------------------------------------------- refusal gate
    # Enforced BEFORE scoring, not after. A confident number over 8 reviews
    # misrepresents the system's actual epistemic position.
    if len(credible) < N_MIN:
        result["refused"] = True
        result["refusal_reason"] = (
            f"Only {len(credible)} credible opinion units found; "
            f"at least {N_MIN} are required to issue a score."
        )
        return result

    if per_source and max(per_source.values()) < N_SRC:
        result["refused"] = True
        result["refusal_reason"] = (
            f"No single source has at least {N_SRC} credible opinion units "
            f"(found: {per_source})."
        )
        return result

    # ---------------------------------------------------------- factors
    factor_values = F.compute_all_factors(units, credible)
    score, available = _weighted_sum(factor_values, weights)
    if score is None:
        result["refused"] = True
        result["refusal_reason"] = "No factor could be computed from this evidence."
        return result

    # Too few factors to renormalise over -- see F_MIN. Recorded with the factor
    # list, because "which factors were missing" is the actionable part of this
    # refusal: it says what evidence the product needs, not merely that it failed.
    if len(available) < F_MIN:
        result["factors"] = {k: factor_values[k] for k in FACTOR_KEYS}
        result["factors_available"] = available
        result["factors_unavailable"] = [k for k in FACTOR_KEYS if k not in available]
        result["refused"] = True
        result["refusal_reason"] = (
            f"Only {len(available)} of {len(FACTOR_KEYS)} factors are computable "
            f"({', '.join(available)}); at least {F_MIN} are required. Renormalising "
            f"onto so few would let them stand in for the whole assessment."
        )
        return result

    w_used = renormalise(weights, available)
    result["factors"] = {k: factor_values[k] for k in FACTOR_KEYS}
    result["factors_available"] = available
    result["factors_unavailable"] = [k for k in FACTOR_KEYS if k not in available]
    result["weights_used"] = w_used
    result["trust_score"] = score
    result["contributions"] = {
        k: {
            "name": FACTOR_NAMES[k],
            "meaning": FACTOR_MEANING[k],
            "weight": w_used[k],
            "value": factor_values[k],
            "contribution": w_used[k] * factor_values[k],
            "share_of_score": (100.0 * w_used[k] * factor_values[k] / (score / 100.0))
            if score > 0
            else 0.0,
        }
        for k in available
    }

    # ---------------------------------------------------------- interval
    def score_sample(sample) -> Optional[float]:
        sub_credible = F.credible_subset(sample)
        if not sub_credible:
            return None
        vals = F.compute_all_factors(sample, sub_credible)
        # f5 STAYS PINNED. f4 NO LONGER IS, and the asymmetry is the point.
        #
        # Both were pinned as "properties of the source composition and the
        # arrival process, which stratified resampling preserves by construction
        # rather than re-estimates". That reasoning holds for f5 and does not
        # hold for f4.
        #
        # f5: resampling WITH REPLACEMENT duplicates timestamps, and duplicates
        # are zero-length gaps. Burstiness is a statistic about gaps, so the
        # bootstrap would manufacture bursts that are an artefact of the
        # resampling scheme rather than uncertainty about the product. Pinning
        # it is correct.
        #
        # f4: duplicates create no such artefact -- resampling a distribution is
        # simply re-estimating it, which is what a bootstrap is for. Stratified
        # resampling preserves per-source COUNTS, not each source's sentiment
        # distribution Q_s, and Q_s is exactly what f4 measures. Pinning it meant
        # THE HEADLINE FACTOR CONTRIBUTED ZERO UNCERTAINTY to the interval, and
        # combined with level 2 having gone inert (see bootstrap.shift_sentiment)
        # left every CI reflecting only f2/f3/f6 -- the three most stable
        # factors. That is how the corpus median reached 0.44 points against a
        # 7.7-point corpus spread.
        vals["f5"] = factor_values["f5"]
        value, _ = _weighted_sum(vals, weights)
        return value

    ci = bootstrap_confidence_interval(
        units,
        score_sample,
        n_iterations=n_iterations,
        sigma_cal=sigma_cal,
    )
    if ci:
        result["confidence_interval"] = ci
        result["ci_width"] = ci[1] - ci[0]

    band, blurb = band_for(score)
    result["band"] = band
    result["band_blurb"] = blurb
    # Hide the number when the interval is too wide to support it -- the same
    # principle as the N_MIN gate, applied one level up.
    result["display_number"] = result["ci_width"] is None or result["ci_width"] <= CI_MAX

    return result


def explain(result: dict) -> str:
    """Human-readable breakdown, largest deduction first."""
    if result["refused"]:
        return (
            "INSUFFICIENT EVIDENCE\n"
            f"  {result['refusal_reason']}\n"
            f"  Found {result['n_total']} opinion units, "
            f"{result['n_credible']} credible."
        )

    lines = []
    if result["display_number"]:
        head = f"TRUST SCORE: {result['trust_score']:.1f}  ({result['band']})"
    else:
        head = (
            f"TRUST SCORE: {result['band']} "
            f"(number withheld: interval {result['ci_width']:.1f} pts wide)"
        )
    lines.append(head)
    if result["confidence_interval"]:
        lo, hi = result["confidence_interval"]
        lines.append(f"  95% CI: {lo:.1f} - {hi:.1f}")
    lines.append(
        f"  Evidence: {result['n_credible']}/{result['n_total']} credible units, "
        f"N_eff = {result['n_eff']:.1f}, sources = {result['n_credible_per_source']}"
    )
    if result["single_source"]:
        lines.append("  [!] Single-source mode: reduced evidence basis")
    if (result["n_excluded_fabrication"] or result["n_excluded_promotion"]
            or result["n_excluded_irrelevant"]):
        lines.append(
            f"  Excluded: {result['n_excluded_fabrication']} likely fabricated, "
            f"{result['n_excluded_promotion']} likely promotional, "
            f"{result['n_excluded_irrelevant']} not about the product"
        )

    lines.append("  Factor contributions (largest first):")
    ordered = sorted(
        result["contributions"].items(), key=lambda kv: kv[1]["contribution"], reverse=True
    )
    for key, c in ordered:
        flag = "  [placeholder]" if key in result["placeholder_factors"] else ""
        lines.append(
            f"    {key} {c['name']:<26} w={c['weight']:.4f}  "
            f"f={c['value']:.4f}  w*f={c['contribution']:.4f}{flag}"
        )
    for key in result["factors_unavailable"]:
        lines.append(f"    {key} {FACTOR_NAMES[key]:<26} not available - dropped, weights renormalised")
    return "\n".join(lines)
