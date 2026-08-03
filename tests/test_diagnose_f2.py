"""
Tests for the f2 shrinkage diagnostic (E8).

The claim is that f2 contributes a near-constant while holding the largest
weight of any surviving factor, so the arithmetic behind it has to be pinned --
particularly the two properties that make the argument, both of which are about
CONSTRUCTION rather than about this corpus:

  1. K_SHRINK > max(n_signals), so the prior outweighs the data for every author
  2. n is fixed per source, so shrinkage is a uniform contraction rather than
     the adaptive regularisation it is documented as
"""

import pytest

from src.eval.diagnose_f2 import (
    contribution_range,
    f2_with_k,
    signal_decomposition,
    unit_from_row,
)
from src.preprocess.schema import OpinionUnit
from src.trust.constants import CRED_PRIOR, K_SHRINK


class TestShrinkageBound:
    """
    Shrinkage is c = (n*c_raw + K*0.5)/(n+K). The prior's share is K/(n+K), so
    with K=5 and a maximum n of 4 it never falls below 5/9.
    """

    @staticmethod
    def _c(c_raw, n, k):
        return (n * c_raw + k * CRED_PRIOR) / (n + k)

    def test_prior_outweighs_data_at_every_attainable_n(self):
        for n in (1, 2, 3, 4):
            assert K_SHRINK / (n + K_SHRINK) > 0.5, (
                f"n={n}: data should be able to outweigh the prior somewhere"
            )

    def test_c_cannot_leave_a_narrow_band(self):
        """The most and least credible author possible, at the best n available."""
        lo, hi = self._c(0.0, 4, K_SHRINK), self._c(1.0, 4, K_SHRINK)
        assert lo == pytest.approx(0.278, abs=1e-3)
        assert hi == pytest.approx(0.722, abs=1e-3)

    def test_a_smaller_k_widens_the_band(self):
        wide = self._c(1.0, 4, 1) - self._c(0.0, 4, 1)
        narrow = self._c(1.0, 4, K_SHRINK) - self._c(0.0, 4, K_SHRINK)
        assert wide > narrow

    def test_shrinkage_is_affine_when_n_is_fixed(self):
        """
        THE structural point. With n constant, c is an affine function of c_raw,
        so shrinkage stops adapting to how much is known and becomes a uniform
        rescaling -- and Amazon supplies n=4 for 100% of its units.
        """
        n, k = 4, K_SHRINK
        a, b = self._c(0.0, n, k), self._c(1.0, n, k)
        for x in (0.1, 0.37, 0.5, 0.9):
            assert self._c(x, n, k) == pytest.approx(a + x * (b - a), abs=1e-12)


class TestContributionRange:
    def test_reports_points_for_both_availability_cases(self):
        d = contribution_range(0.377, 0.501)
        assert set(d) == {"with f4", "without f4"}
        for v in d.values():
            assert v["hi"] > v["lo"]
            assert v["span"] == pytest.approx(v["hi"] - v["lo"], abs=1e-9)

    def test_f2_weighs_more_when_f4_is_missing(self):
        """f4 is uncomputable for most products, so this is the common case."""
        d = contribution_range(0.377, 0.501)
        assert d["without f4"]["weight"] > d["with f4"]["weight"]

    def test_the_whole_corpus_spans_only_a_few_points(self):
        """A factor holding >50% of the weight moving 7 points end-to-end is
        the finding; if this ever loosens, the diagnostic has served its purpose."""
        d = contribution_range(0.377, 0.501)
        assert d["without f4"]["span"] < 10.0


class TestUnitFromRow:
    def test_null_timestamp_is_legal(self):
        u = unit_from_row({"text": "t", "source": "flipkart", "timestamp": None,
                           "author_hash": "a", "rating": 4.0, "product_id": "p"})
        assert u.timestamp is None

    def test_like_count_is_carried_when_present(self):
        """Without it YouTube reads as 0 signals everywhere, which would
        overstate the argument -- 66% of YouTube units do have one."""
        u = unit_from_row({"text": "t", "source": "youtube", "timestamp": None,
                           "author_hash": "a", "rating": None, "product_id": "p",
                           "like_count": 7})
        assert getattr(u, "like_count", None) == 7


class TestF2WithK:
    @staticmethod
    def _units(n=30):
        out = []
        for i in range(n):
            u = OpinionUnit(text=f"review number {i} about the build quality",
                            source="amazon", timestamp=None,
                            author_hash=f"a{i}", rating=4.0, product_id="p")
            u.verified_purchase = True
            u.helpful_vote = i
            out.append(u)
        return out

    def test_smaller_k_moves_f2_further_from_the_prior(self):
        us = self._units()
        counts = {u.author_hash: 1 for u in us}
        tight = f2_with_k(us, counts, 8)
        loose = f2_with_k(us, counts, 1)
        assert abs(loose - CRED_PRIOR) > abs(tight - CRED_PRIOR)

    def test_a_unit_with_no_signals_scores_exactly_the_prior(self):
        """
        Matches credibility.score_unit: nothing observed means "we do not know",
        which is 0.5 by definition, not None. This is why YouTube sits at the
        prior -- 34% of its units supply no signal at all -- and it is the
        reason f2 must not be read as comparing platforms.
        """
        us = [OpinionUnit(text="t", source="youtube", timestamp=None,
                          author_hash="a", rating=None, product_id="p")]
        assert f2_with_k(us, {}, K_SHRINK) == pytest.approx(CRED_PRIOR)


class TestSignalDecomposition:
    """
    The explanation for E8: f2 is flat because none of its four signals vary,
    not because the rubric is mis-normalised and not because the authors are
    mediocre. raw_credibility renormalises over the signals PRESENT, so a
    maximally credible author scores exactly 1.0 -- verified below.
    """

    @staticmethod
    def _amazon(n=50):
        out = []
        for i in range(n):
            u = OpinionUnit(text=f"review {i} about the build", source="amazon",
                            timestamp=None, author_hash=f"a{i}", rating=4.0,
                            product_id="p")
            u.verified_purchase = True
            u.helpful_vote = 0
            out.append(u)
        return out

    def test_a_perfect_author_scores_one(self):
        """No normalisation bug: the ceiling is reachable in principle."""
        import src.intelligence.credibility as C

        total = (C.W_VERIFIED + C.W_N_REVIEWS + C.W_HELPFUL
                 + C.W_RATING_MODERATION)
        assert total == pytest.approx(1.0, abs=1e-9)

    def test_missing_signals_are_not_scored_as_zero(self):
        """Absence must mean 'we did not look', not 'this author has none' --
        otherwise f2 measures data coverage rather than credibility."""
        import src.intelligence.credibility as C

        u = OpinionUnit(text="t", source="amazon", timestamp=None,
                        author_hash="a", rating=None, product_id="p")
        u.verified_purchase = True          # the only observable signal
        c_raw, n = C.raw_credibility(u, 0)
        assert n == 1
        assert c_raw == pytest.approx(1.0), "one perfect signal must give 1.0"

    def test_reports_every_amazon_signal(self):
        us = self._amazon()
        dec = signal_decomposition(us, {u.author_hash: 1 for u in us})
        assert {d["signal"] for d in dec} == {
            "verified_purchase", "n_reviews", "helpful_vote", "rating_moderation"}
        assert all(0.0 <= d["mean"] <= 1.0 for d in dec)

    def test_weights_in_the_decomposition_match_the_rubric(self):
        import src.intelligence.credibility as C

        us = self._amazon()
        dec = {d["signal"]: d["weight"]
               for d in signal_decomposition(us, {u.author_hash: 1 for u in us})}
        assert dec["verified_purchase"] == C.W_VERIFIED
        assert dec["n_reviews"] == C.W_N_REVIEWS

    def test_n_reviews_signal_is_pinned_low_by_single_appearance(self):
        """
        The defect worth naming: an author seen ONCE scores 0.176 on a signal
        meant to reward an established history. 93% of Amazon units are in that
        state, so this measures our sampling rate, not the author.
        """
        import src.intelligence.credibility as C

        assert C.log_scale(1, C.CAP_N_REVIEWS) < 0.20
        assert C.log_scale(C.CAP_N_REVIEWS, C.CAP_N_REVIEWS) == pytest.approx(1.0)
