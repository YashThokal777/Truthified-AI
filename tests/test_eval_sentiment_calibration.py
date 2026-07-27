"""
Guards the confidence basis used for ECE.

The bug this exists to prevent: grading a TWO-class decision (3-star reviews are
discarded, so `neutral` is never a valid answer) while reading confidence off a
THREE-class softmax. Neutral probability mass takes no part in the
positive-vs-negative decision, but counting it makes every reliability bin look
under-confident and inflated ECE from 0.0137 to 0.1115 -- enough to fail the
0.10 limit and send someone off replacing a model that was working correctly.
"""

from src.eval import metrics


def _binary_confidence(scores: dict) -> float:
    """Mirrors the helper in eval_sentiment.run()."""
    pos, neg = scores.get("positive", 0.0), scores.get("negative", 0.0)
    total = pos + neg
    return max(pos, neg) / total if total > 0 else 0.5


class TestBinaryConfidence:
    def test_neutral_mass_is_excluded(self):
        """The exact shape that caused the false failure."""
        scores = {"positive": 0.45, "neutral": 0.35, "negative": 0.20}
        assert max(scores.values()) == 0.45              # what was measured
        assert abs(_binary_confidence(scores) - 0.45 / 0.65) < 1e-9  # what it should be

    def test_confidence_never_below_half(self):
        """A two-class winner is by definition at least 50% of the two-class mass."""
        for scores in (
            {"positive": 0.34, "neutral": 0.33, "negative": 0.33},
            {"positive": 0.01, "neutral": 0.98, "negative": 0.01},
            {"positive": 0.20, "neutral": 0.60, "negative": 0.20},
        ):
            assert _binary_confidence(scores) >= 0.5 - 1e-9

    def test_degenerate_all_neutral_does_not_divide_by_zero(self):
        assert _binary_confidence({"positive": 0.0, "neutral": 1.0, "negative": 0.0}) == 0.5

    def test_unanimous_prediction_is_full_confidence(self):
        assert abs(_binary_confidence({"positive": 0.9, "neutral": 0.0, "negative": 0.0}) - 1.0) < 1e-9


class TestCalibrationDirection:
    def test_three_class_basis_understates_confidence(self):
        """
        The systematic effect: whenever neutral holds any mass, the three-class
        max is strictly lower than the confidence of the decision being graded.
        Uniformly understated confidence is what produced negative gaps in every
        bin -- a measurement artefact, not a model pathology.
        """
        cases = [
            {"positive": 0.45, "neutral": 0.35, "negative": 0.20},
            {"positive": 0.50, "neutral": 0.30, "negative": 0.20},
            {"positive": 0.20, "neutral": 0.40, "negative": 0.40},
        ]
        for scores in cases:
            assert _binary_confidence(scores) > max(scores.values())

    def test_understated_confidence_inflates_ece(self):
        """A model that is right 95% of the time and says so should score ~0 ECE."""
        correct = [True] * 95 + [False] * 5
        honest = [0.95] * 100
        understated = [0.60] * 100  # what the three-class basis reported
        ece_honest, _ = metrics.expected_calibration_error(honest, correct)
        ece_understated, _ = metrics.expected_calibration_error(understated, correct)
        assert ece_honest < ece_understated
        assert ece_understated > 0.10  # i.e. it would fail the gate spuriously
