"""
informativeness.classify's tiering, apply_informativeness's pipeline
contract, and the f6 ablation variant it feeds.
"""

from dataclasses import dataclass
from typing import Optional

import pytest

from src.intelligence import informativeness as I
from src.trust.factors import (
    f6_evidence_sufficiency,
    f6_evidence_sufficiency_weighted,
)


@dataclass
class U:
    text: str
    informativeness: Optional[str] = None
    informativeness_weight: Optional[float] = None
    fabrication_prob: Optional[float] = None
    source: str = "amazon"


class TestClassify:
    def test_bare_star_rating_is_low(self):
        assert I.classify("Five Stars\ngood") == I.TIER_LOW

    def test_bare_single_word_is_low(self):
        assert I.classify("Excellent") == I.TIER_LOW

    def test_grounded_number_is_high(self):
        assert I.classify("Battery lasts around 8 hours.") == I.TIER_HIGH

    def test_timeline_marker_is_high(self):
        assert I.classify(
            "After 6 months, the battery still lasts a full day.") == I.TIER_HIGH

    def test_short_generic_attribute_phrase_is_low(self):
        # The exact case that motivated removing the length gate on the
        # generic-coverage check: 34 chars, no fixed bare-phrase match, but
        # 100% generic-attribute vocabulary.
        assert I.classify("Five Stars\nGreat case, great price") == I.TIER_LOW

    def test_long_generic_attribute_stacking_is_low(self):
        assert I.classify(
            "Great sound quality great battery life great build quality "
            "great design overall great product") == I.TIER_LOW

    def test_real_sentence_containing_a_generic_word_is_not_swept_into_low(self):
        assert I.classify(
            "The build feels nice compared to my old one") == I.TIER_HIGH

    def test_genuine_short_complaint_is_high_not_low(self):
        assert I.classify("Broke after 2 days") == I.TIER_HIGH

    def test_empty_text_is_none(self):
        assert I.classify("") is None
        assert I.classify(None) is None

    def test_moderate_is_the_uncaught_middle(self):
        assert I.classify("Does what it claims. Relatively easy set-up. "
                          "No complaints.") == I.TIER_MODERATE

    def test_every_tier_has_a_documented_weight(self):
        assert set(I.INFORMATIVENESS_WEIGHT) == {I.TIER_LOW, I.TIER_MODERATE,
                                                  I.TIER_HIGH}

    def test_weights_are_ordered_low_lt_moderate_lt_high(self):
        w = I.INFORMATIVENESS_WEIGHT
        assert w[I.TIER_LOW] < w[I.TIER_MODERATE] < w[I.TIER_HIGH]


class TestApplyInformativeness:
    def test_never_overwrites_existing_value(self):
        u = U("Battery lasts 8 hours", informativeness="low",
              informativeness_weight=0.99)
        n = I.apply_informativeness([u])
        assert n == 0
        assert u.informativeness == "low"
        assert u.informativeness_weight == 0.99

    def test_scores_every_unit_with_text(self):
        units = [U("Five Stars\ngood"), U("Battery lasts 8 hours"), U("")]
        n = I.apply_informativeness(units)
        assert n == 2
        assert units[0].informativeness == I.TIER_LOW
        assert units[1].informativeness == I.TIER_HIGH
        assert units[2].informativeness is None

    def test_weight_matches_tier(self):
        u = U("Excellent")
        I.apply_informativeness([u])
        assert u.informativeness_weight == I.INFORMATIVENESS_WEIGHT[I.TIER_LOW]


class TestF6Ablation:
    def test_weighted_never_exceeds_baseline_for_a_low_info_heavy_product(self):
        units = [U("Five Stars\ngood", source="amazon") for _ in range(30)]
        I.apply_informativeness(units)
        baseline = f6_evidence_sufficiency(units)
        weighted = f6_evidence_sufficiency_weighted(units)
        assert weighted < baseline

    def test_unscored_units_do_not_change_f6(self):
        # No informativeness estimate at all -- should match baseline exactly,
        # same "absence of evidence is not evidence" rule fabrication_prob
        # already follows.
        units = [U(f"unit number {i} with some text", source="amazon")
                 for i in range(25)]
        baseline = f6_evidence_sufficiency(units)
        weighted = f6_evidence_sufficiency_weighted(units)
        assert weighted == pytest.approx(baseline)

    def test_empty_credible_set_returns_zero_for_both(self):
        assert f6_evidence_sufficiency([]) == 0.0
        assert f6_evidence_sufficiency_weighted([]) == 0.0

    def test_baseline_f6_is_never_called_by_the_weighted_variant(self):
        # Structural check that these are genuinely independent functions,
        # not one wrapping the other -- the whole point of the ablation is
        # that changing one must never silently move the other.
        import inspect

        src = inspect.getsource(f6_evidence_sufficiency_weighted)
        assert "f6_evidence_sufficiency(" not in src


def test_self_test_script_passes():
    I._self_test()
