"""
Pins E11 -- the measurement that closes f3 on the P(promo) term rather than on
E3b's disclosure term.

The conclusion these tests protect is narrow and easy to overstate in either
direction, so both halves are pinned:

  * promotional register IS present and DOES vary across products, so nothing
    here may be read as "the corpus contains no promotional language";
  * it is nonetheless too compressed to carry a factor, and the arithmetic that
    shows it (a near-constant taking >= W_FLOOR of the weight and shrinking the
    score's spread) is the part a later refactor could silently break.

The correlation helpers are pinned on constructed vectors rather than on the
corpus, because the corpus figures are a finding and belong in the docstring
and NEXT_STEPS -- a test that asserts r = +0.043 would fail the moment another
product is collected, which is a maintenance trap, not a regression check.
"""

import numpy as np
import pytest

from src.eval.diagnose_f3_promo import (
    COLLINEAR_MAX,
    LEXICONS,
    VARY_SD_MIN,
    _pearson,
    _spread,
    flag_units,
    per_product_rates,
)


def _rows(*specs):
    """(product_id, text) pairs -> corpus-shaped dicts."""
    return [{"product_id": p, "text": t, "source": "amazon"} for p, t in specs]


class TestLexicons:
    """The three lexicons must stay DISTINCT -- the finding depends on it."""

    @pytest.mark.parametrize("text", [
        "this thing is an absolute game changer",
        "a must-have for anyone who travels",
        "I was blown away by the sound quality",
        "hands down the best I have ever owned",
    ])
    def test_hype_register_is_caught(self, text):
        assert LEXICONS["hype"].search(text)

    @pytest.mark.parametrize("text", [
        "use my code SAVE20 at checkout",
        "grab it here with my discount code",
        "full review and referral link in the description",
    ])
    def test_commercial_intent_is_caught(self, text):
        assert LEXICONS["affiliate"].search(text)

    def test_hype_and_affiliate_are_not_the_same_lexicon(self):
        """
        E11's result turns on these measuring different things: hype varies
        across products and affiliate is zero for 93% of them. If a later edit
        merged them, the two rows of the finding would silently become one.
        """
        hype_only = "this is a total game changer"
        aff_only = "use my link for a better price"
        assert LEXICONS["hype"].search(hype_only)
        assert not LEXICONS["affiliate"].search(hype_only)
        assert LEXICONS["affiliate"].search(aff_only)
        assert not LEXICONS["hype"].search(aff_only)

    def test_ordinary_review_prose_is_not_flagged(self):
        """
        The false-negative direction matters more than it looks: a lexicon that
        fired on ordinary prose would report a promo rate high enough to make
        f3 look worth building, which is precisely the wrong conclusion.
        """
        plain = ("Battery lasts about six hours in my use. The clip broke after "
                 "two months and support replaced it without argument.")
        for name, rx in LEXICONS.items():
            assert not rx.search(plain), name


class TestPerProductRates:
    def test_rate_is_share_of_a_products_units(self):
        rows = _rows(("A", "a total game changer"), ("A", "it works fine"),
                     ("B", "it works fine"), ("B", "it works fine"))
        rates = per_product_rates(rows, flag_units(rows)["hype"])
        assert rates["A"] == pytest.approx(0.5)
        assert rates["B"] == pytest.approx(0.0)

    def test_products_are_not_pooled(self):
        """
        A pooled rate would hide exactly the cross-product variation gate A
        exists to measure -- the same class of error as f5 pooling two source
        windows.
        """
        rows = _rows(*([("A", "an absolute game changer")] * 4
                       + [("B", "it works fine")] * 4))
        rates = per_product_rates(rows, flag_units(rows)["hype"])
        assert rates["A"] == pytest.approx(1.0)
        assert rates["B"] == pytest.approx(0.0)


class TestSpread:
    def test_constant_input_has_zero_sd_and_fails_the_gate(self):
        sp = _spread([0.4] * 20)
        assert sp["sd"] == pytest.approx(0.0)
        assert sp["sd"] < VARY_SD_MIN

    def test_share_zero_counts_products_with_no_flagged_units(self):
        sp = _spread([0.0, 0.0, 0.0, 0.5])
        assert sp["share_zero"] == pytest.approx(0.75)


class TestPearson:
    def test_perfectly_collinear_trips_the_gate(self):
        x = [0.1, 0.2, 0.3, 0.4, 0.5]
        assert abs(_pearson(x, [2 * v for v in x])) > COLLINEAR_MAX

    def test_independent_vectors_do_not(self):
        rng = np.random.default_rng(0)
        r = _pearson(rng.normal(size=500).tolist(), rng.normal(size=500).tolist())
        assert abs(r) < COLLINEAR_MAX

    def test_constant_vector_is_nan_not_zero(self):
        """
        A constant has no correlation DEFINED. Returning 0.0 would read as
        "measured, and independent" -- the same overclaim asserting f3 = 1.0
        would have made.
        """
        assert np.isnan(_pearson([1.0] * 10, list(range(10))))

    def test_sign_is_preserved(self):
        x = [1.0, 2.0, 3.0, 4.0]
        assert _pearson(x, [-v for v in x]) < 0


class TestGateThresholdsAreExplicit:
    def test_thresholds_are_stated_not_eyeballed(self):
        """
        Both gates were fixed before the numbers were seen. Pinning them stops a
        later 'tidy-up' from quietly moving a threshold to fit the result.
        """
        assert VARY_SD_MIN == 0.01
        assert COLLINEAR_MAX == 0.70
