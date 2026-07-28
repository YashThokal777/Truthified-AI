"""
Pins the disclosure lexicon used to decide whether f3 is worth building.

The finding this supports -- that explicit disclosure is 25x rarer after
Amazon's October 2016 ban, leaving f3 almost nothing to measure -- rests
entirely on this lexicon being neither too narrow nor too loose. Too narrow
understates the pre-ban rate and makes the discontinuity look smaller than it
is; too loose (the `gifted` trap below) manufactures a sponsorship rate out of
ordinary generosity.
"""

import pytest

from src.eval.diagnose_f3 import disclosure_hits, is_disclosed


class TestGenuineDisclosure:
    @pytest.mark.parametrize("text", [
        "I received this product for free in return for an honest and unbiased review",
        "I received this product at a discount in exchange for my honest opinion",
        "I received a discount on this product in exchange for an honest review",
        "Disclaimer: I received this product at a discount rate in exchange for my "
        "honest and unbiased review",
        "In full disclosure I received this item free from the manufacturer",
    ])
    def test_real_corpus_disclosures_are_caught(self, text):
        """Every string here is taken from the actual collected corpus."""
        assert is_disclosed(text)

    def test_vine_language(self):
        assert is_disclosed("Vine Customer Review of Free Product")

    def test_creator_sponsorship_tags(self):
        assert is_disclosed("Full review here #ad")
        assert is_disclosed("This is a paid partnership with the brand")


class TestFalseFriends:
    def test_gifting_is_not_disclosure(self):
        """
        The trap that motivated FALSE_FRIENDS. `\\bgifted\\b` matched 23 units,
        of which nearly all were the reviewer GIVING a gift. Counting these
        would inflate the measured sponsorship rate by roughly an order of
        magnitude and reverse the study's conclusion.
        """
        for text in [
            "I gifted this to my friend who works from home",
            "She loves it Gifted",
            "I have gifted this little magic device for graduation, birthday",
            "this will be re-gifted to another photographer friend",
        ]:
            assert not is_disclosed(text), text

    def test_being_gifted_by_a_person_is_not_sponsorship(self):
        assert not is_disclosed("I was gifted this by my sister and was skeptical")

    def test_bare_free_is_not_disclosure(self):
        for text in ["free shipping was quick", "love the hands-free mode",
                     "battery-free design is clever"]:
            assert not is_disclosed(text), text

    def test_promo_code_complaint_is_not_disclosure(self):
        assert not is_disclosed("the promo code did not work at checkout")

    def test_ordinary_review_is_not_disclosure(self):
        assert not is_disclosed(
            "Battery life is excellent and the sound is balanced for the price")


class TestHitReporting:
    def test_returns_which_patterns_matched(self):
        hits = disclosure_hits(
            "I received this product for free in exchange for an honest review")
        assert "exchange_for_review" in hits

    def test_no_match_returns_empty(self):
        assert disclosure_hits("great little speaker, very happy with it") == []

    def test_case_insensitive(self):
        assert is_disclosed("IN EXCHANGE FOR AN HONEST REVIEW")
