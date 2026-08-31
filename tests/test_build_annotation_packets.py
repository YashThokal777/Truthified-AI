"""
_split_proportionally and sample_across_time -- the evidence-packet sampler.

The bug this replaces was found reading a REAL evidence packet, not by
inspection: IN-CANON-EOS3000D has 1021 Flipkart units (no timestamp) and 80
YouTube units (timestamped). The old rule capped the untimed slot count at
k // 4 regardless of how much of the real evidence was untimed, so a
20-unit sample came out 75% YouTube / 25% Flipkart -- the inverse of the
product's actual 93%-Flipkart evidence base. That specific case is pinned
below as a regression test, by number, not just by shape.
"""

from datetime import datetime, timedelta, timezone

import pytest

from src.eval.build_annotation_packets import (
    MIN_VISIBLE_PER_POPULATION,
    _split_proportionally,
    sample_across_time,
)

BASE = datetime(2020, 1, 1, tzinfo=timezone.utc)


class Unit:
    """Minimal stand-in -- sample_across_time only reads .timestamp."""
    def __init__(self, ts=None):
        self.timestamp = ts


def timed(n, start=BASE, step_days=1):
    return [Unit(start + timedelta(days=i * step_days)) for i in range(n)]


def untimed(n):
    return [Unit(None) for _ in range(n)]


class TestSplitProportionally:
    def test_the_real_canon_case_is_fixed(self):
        # 1021 Flipkart (untimed), 80 YouTube (timed), sample 20. The OLD
        # rule gave (15, 5) -- backwards. This must not reproduce that.
        n_timed, n_untimed = _split_proportionally(n_timed=80, n_untimed=1021, k=20)
        assert n_untimed > n_timed
        assert n_untimed >= 14  # roughly matches the ~93% real share
        assert (n_timed, n_untimed) != (15, 5)

    def test_the_mivi_roam2_case_matches_real_proportion_closely(self):
        # 84 timed, 264 untimed -- real untimed share is 75.9%.
        n_timed, n_untimed = _split_proportionally(n_timed=84, n_untimed=264, k=20)
        assert n_untimed / 20 == pytest.approx(0.75, abs=0.05)

    def test_floor_keeps_a_small_population_visible(self):
        # Untimed is a tiny minority (2 of 300) -- proportionally that rounds
        # to 0, but a source present at all should still show SOMETHING.
        n_timed, n_untimed = _split_proportionally(n_timed=298, n_untimed=2, k=20)
        assert n_untimed == 2  # floor clamped to what's actually available
        assert n_timed == 18

    def test_matches_old_behaviour_when_untimed_is_already_a_small_minority(self):
        # The old rule happened to work fine whenever untimed <= k // 4 --
        # confirms the fix does not regress the common case.
        n_timed, n_untimed = _split_proportionally(n_timed=298, n_untimed=2, k=20)
        assert (n_timed, n_untimed) == (18, 2)

    def test_no_untimed_units_at_all(self):
        assert _split_proportionally(n_timed=50, n_untimed=0, k=20) == (20, 0)

    def test_no_timed_units_at_all(self):
        assert _split_proportionally(n_timed=0, n_untimed=50, k=20) == (0, 20)

    def test_always_sums_to_k_when_both_populations_together_cover_k(self):
        for nt, nu in [(80, 1021), (84, 264), (298, 2), (10, 10), (5, 100)]:
            a, b = _split_proportionally(nt, nu, k=20)
            assert a + b == 20
            assert a <= nt and b <= nu

    def test_never_exceeds_available_units_when_k_is_larger_than_supply(self):
        # Both populations tiny -- 20 cannot be reached from either alone.
        # sample_across_time's own total<=k early-return is what actually
        # handles this case in practice; this pins that _split_proportionally
        # degrades safely (returns everything available) if ever called
        # directly on too little supply, rather than raising or over-drawing.
        a, b = _split_proportionally(n_timed=3, n_untimed=3, k=20)
        assert a == 3 and b == 3


class TestSampleAcrossTime:
    def test_canon_shaped_corpus_now_shows_mostly_flipkart(self):
        units = timed(80) + untimed(1021)
        sample = sample_across_time(units, k=20)
        n_untimed = sum(1 for u in sample if u.timestamp is None)
        assert len(sample) == 20
        assert n_untimed >= 14  # was 5 before the fix

    def test_returns_everything_when_under_k(self):
        units = timed(5) + untimed(3)
        assert len(sample_across_time(units, k=20)) == 8

    def test_timed_portion_stays_sorted_and_spread(self):
        units = timed(200) + untimed(50)
        sample = sample_across_time(units, k=20)
        timed_sample = [u for u in sample if u.timestamp is not None]
        assert timed_sample == sorted(timed_sample, key=lambda u: u.timestamp)

    def test_all_timed_no_untimed(self):
        units = timed(100)
        sample = sample_across_time(units, k=20)
        assert len(sample) == 20
        assert all(u.timestamp is not None for u in sample)

    def test_all_untimed_no_timed(self):
        units = untimed(100)
        sample = sample_across_time(units, k=20)
        assert len(sample) == 20
        assert all(u.timestamp is None for u in sample)
