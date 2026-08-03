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

from src.eval.diagnose_f2 import contribution_range, f2_with_k, unit_from_row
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
