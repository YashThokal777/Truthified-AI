"""
Tests for c(u), the per-author credibility input to f2.

The property that matters most here is not accuracy — there is no ground truth
for "how credible is this reviewer" — it is that the factor cannot be *gamed by
absence*. An author we know nothing about must land on the prior, not near 1.0,
and a missing signal must never be scored as a zero. Most of these tests pin
that boundary rather than any particular number.
"""

from datetime import datetime, timezone

import pytest

from src.intelligence import credibility
from src.preprocess.schema import OpinionUnit
from src.trust.constants import CRED_PRIOR, K_SHRINK


def _unit(source="amazon", **kw):
    base = dict(
        text="a comment long enough to be a real opinion unit",
        source=source,
        timestamp=datetime(2024, 3, 15, tzinfo=timezone.utc),
        author_hash="a1",
        rating=None,
        product_id="P1",
    )
    base.update(kw)
    return OpinionUnit(**base)


class TestRatingExtremity:
    def test_three_star_is_not_extreme(self):
        assert credibility.rating_extremity(3.0) == 0.0

    def test_one_and_five_are_maximally_extreme(self):
        assert credibility.rating_extremity(1.0) == 1.0
        assert credibility.rating_extremity(5.0) == 1.0

    def test_symmetric(self):
        assert credibility.rating_extremity(2.0) == credibility.rating_extremity(4.0)

    def test_absent_rating_is_none_not_zero(self):
        """
        None must propagate as 'not observed'. Returning 0.0 would award every
        YouTube comment full marks on a signal it does not have.
        """
        assert credibility.rating_extremity(None) is None


class TestRawCredibility:
    def test_no_signals_returns_none(self):
        """A YouTube comment with no likes recorded has nothing to score."""
        assert credibility.raw_credibility(_unit(source="youtube")) == (None, 0)

    def test_n_signals_counts_what_was_observed(self):
        u = _unit(verified_purchase=True, helpful_vote=10, rating=4.0)
        c_raw, n = credibility.raw_credibility(u, n_reviews=3)
        assert n == 4  # verified, n_reviews, helpful, rating-moderation
        assert 0.0 <= c_raw <= 1.0

    def test_missing_signal_is_not_scored_as_zero(self):
        """
        The distinction the whole module rests on: 'no verified-purchase flag
        recorded' must not mean 'not a verified purchase'. If it did, c_raw for
        a sparse unit would be dragged toward 0 and f2 would be measuring data
        coverage instead of credibility.
        """
        sparse = _unit(rating=3.0)                      # one signal, value 1.0
        with_zero = _unit(rating=3.0, verified_purchase=False)  # two signals
        c_sparse, n_sparse = credibility.raw_credibility(sparse)
        c_zero, n_zero = credibility.raw_credibility(with_zero)
        assert n_sparse == 1 and n_zero == 2
        assert c_sparse > c_zero

    def test_weights_renormalise_over_present_signals(self):
        """A lone signal at value 1.0 gives c_raw 1.0, not 0.15."""
        c_raw, _ = credibility.raw_credibility(_unit(rating=3.0))
        assert c_raw == pytest.approx(1.0)

    def test_verified_purchase_helps(self):
        yes, _ = credibility.raw_credibility(_unit(verified_purchase=True, rating=3.0))
        no, _ = credibility.raw_credibility(_unit(verified_purchase=False, rating=3.0))
        assert yes > no

    def test_extreme_rating_lowers_credibility(self):
        moderate, _ = credibility.raw_credibility(_unit(rating=3.0))
        extreme, _ = credibility.raw_credibility(_unit(rating=5.0))
        assert moderate > extreme

    def test_helpful_votes_saturate(self):
        """
        g(x, cap) is logarithmic: 100 -> 1000 helpful votes must not be worth
        another 10x, or one viral review dominates the product's f2.
        """
        a, _ = credibility.raw_credibility(_unit(helpful_vote=100))
        b, _ = credibility.raw_credibility(_unit(helpful_vote=1000))
        assert b - a < 0.1

    def test_youtube_likes_are_used_when_present(self):
        c_raw, n = credibility.raw_credibility(_unit(source="youtube", like_count=20))
        assert n == 1
        assert c_raw > 0


class TestShrinkage:
    def test_unknown_author_lands_exactly_on_the_prior(self):
        """
        The single most important behaviour: absence of evidence must produce
        the neutral prior, never a high score and never a low one.
        """
        assert credibility.score_unit(_unit(source="youtube")) == pytest.approx(CRED_PRIOR)

    def test_one_strong_signal_cannot_look_highly_credible(self):
        """Spec table: 1 signal at c_raw 0.95 -> 0.575, not 0.95."""
        c = credibility.score_unit(_unit(rating=3.0))  # c_raw 1.0, n_signals 1
        expected = (1 * 1.0 + K_SHRINK * CRED_PRIOR) / (1 + K_SHRINK)
        assert c == pytest.approx(expected)
        assert c < 0.65

    def test_one_weak_signal_cannot_condemn_either(self):
        c = credibility.score_unit(_unit(rating=5.0, verified_purchase=False))
        assert c > 0.30  # pulled up toward the prior, not left at c_raw

    def test_more_signals_move_further_from_the_prior(self):
        few = credibility.score_unit(_unit(rating=3.0))
        many = credibility.score_unit(
            _unit(rating=3.0, verified_purchase=True, helpful_vote=80), n_reviews=30)
        assert abs(many - CRED_PRIOR) > abs(few - CRED_PRIOR)


class TestApplyCredibility:
    def test_sets_the_attribute_f2_reads(self):
        units = [_unit(verified_purchase=True, rating=4.0)]
        credibility.apply_credibility(units)
        assert units[0].author_credibility is not None

    def test_makes_f2_computable(self):
        """The end-to-end reason this module exists: f2 was returning None."""
        from src.trust import factors as F

        units = [_unit(author_hash=f"a{i}", verified_purchase=True, rating=4.0,
                       helpful_vote=i) for i in range(12)]
        assert F.f2_reviewer_credibility(units) is None  # before
        credibility.apply_credibility(units)
        assert F.f2_reviewer_credibility(units) is not None  # after

    def test_is_idempotent(self):
        units = [_unit(verified_purchase=True, rating=4.0)]
        credibility.apply_credibility(units)
        first = units[0].author_credibility
        credibility.apply_credibility(units)
        assert units[0].author_credibility == pytest.approx(first)

    def test_n_reviews_counts_per_author_within_the_evidence(self):
        prolific = [_unit(author_hash="a1", rating=3.0) for _ in range(20)]
        single = [_unit(author_hash="a2", rating=3.0)]
        credibility.apply_credibility(prolific + single)
        assert prolific[0].author_credibility != single[0].author_credibility

    def test_returns_count_scored_from_real_signal(self):
        units = [_unit(rating=4.0), _unit(source="youtube")]
        assert credibility.apply_credibility(units) == 1

    def test_unobservable_units_still_get_a_value(self):
        """
        f2 skips units where author_credibility is None, so leaving them unset
        would silently drop the entire YouTube side out of f2 rather than
        recording that we do not know.
        """
        units = [_unit(source="youtube")]
        credibility.apply_credibility(units)
        assert units[0].author_credibility == pytest.approx(CRED_PRIOR)
