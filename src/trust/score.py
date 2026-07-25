"""
This module currently implements 1 of 6 planned Trust Score factors
(Authenticity), using a placeholder fabrication probability until the
XGBoost fake review detection model is trained in the next development
phase. The weighting, aggregation, and confidence interval methodology are
fully implemented and will extend to all six factors without structural
changes once the remaining four intelligence components are added.
"""

import random

from src.preprocess.schema import OpinionUnit

# PLACEHOLDER -- replace with trained XGBoost fake-review-detection model
# output once trained, expected next milestone.
PLACEHOLDER_FABRICATION_PROBABILITY = 0.15

AUTHENTICITY_WEIGHT = 1.0  # w1; only real factor implemented so far


def compute_authenticity_factor(opinion_units: list[OpinionUnit]) -> float:
    if not opinion_units:
        return 0.0
    fabrication_probs = [PLACEHOLDER_FABRICATION_PROBABILITY for _ in opinion_units]
    return 1 - (sum(fabrication_probs) / len(fabrication_probs))


def compute_trust_score(opinion_units: list[OpinionUnit]) -> dict:
    f1 = compute_authenticity_factor(opinion_units)
    trust_score = 100 * (AUTHENTICITY_WEIGHT * f1)
    lower, upper = bootstrap_confidence_interval(opinion_units)
    return {
        "trust_score": trust_score,
        "factors": {"authenticity": f1},
        "n_reviews": len(opinion_units),
        "confidence_interval": (lower, upper),
    }


def bootstrap_confidence_interval(
    opinion_units: list[OpinionUnit], n_iterations: int = 1000
) -> tuple[float, float]:
    if not opinion_units:
        return (0.0, 0.0)

    n = len(opinion_units)
    scores = []
    for _ in range(n_iterations):
        resample = [opinion_units[random.randrange(n)] for _ in range(n)]
        f1 = compute_authenticity_factor(resample)
        scores.append(100 * (AUTHENTICITY_WEIGHT * f1))

    scores.sort()
    lower = scores[int(0.025 * n_iterations)]
    upper = scores[min(int(0.975 * n_iterations), n_iterations - 1)]
    return (lower, upper)
