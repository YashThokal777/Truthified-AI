"""
Tests for the f5 Poisson-null calibration.

The value of this diagnostic rests entirely on the null being a real null -- a
constant-rate arrival process, matched to the same n and span as the source it
stands in for. If the simulation is wrong, the "thresholds are miscalibrated"
verdict is worth nothing, so these pin the simulation itself rather than the
numbers it happens to produce on today's corpus.

Run:  python -m pytest tests/test_calibrate_f5.py -v
"""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from src.eval import calibrate_f5 as C
from src.trust.constants import SEED

BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _stamps(days):
    return [BASE + timedelta(days=float(d)) for d in days]


class TestPenaltyHelper:
    def test_agrees_with_production_f5_on_the_same_stream(self):
        """
        The diagnostic must not restate f5's arithmetic -- it must call it. A
        regularly-spaced stream is the easiest case to check exactly.
        """
        from src.trust.factors import _f5_penalty

        days = np.arange(0, 60, 2.0)

        class U:
            def __init__(self, t):
                self.timestamp = t
                self.sentiment_label = None

        assert C._penalty_from_days(days) == pytest.approx(
            _f5_penalty([U(t) for t in _stamps(days)]), abs=1e-12)

    def test_survives_day_zero_in_an_eastern_timezone(self):
        """
        Regression, Windows-specific and silent elsewhere. Simulated arrivals
        start at day 0; a NAIVE datetime there is read as local time, so in any
        zone east of UTC it lands before the epoch and .timestamp() raises
        OSError 22. The helper must anchor in UTC.
        """
        assert C._penalty_from_days(np.linspace(0.0, 30.0, 20)) is not None

    def test_regular_arrival_is_penalised_exactly_zero(self):
        """
        Perfectly regular arrival is the opposite of bursty, so the BURSTINESS
        term is exactly zero (B = -1, and only positive B is penalised) -- and
        since E7 the SPIKE term is zero for it too, so the total is zero.

        THIS TEST USED TO PIN A FLOOR OF 0.016. The old `spike_ratio` compared a
        discrete 7-day window count against a continuous MEAN expectation: with
        2-day spacing the busiest window held 4 arrivals where uniform arrival
        predicts 50 * 7 / 98 = 3.57, giving a ratio of 1.12 and a penalty of
        0.4 * (1.12-1)/3 = 0.016 on a metronome. It was pinned so a
        recalibration would have to confront it rather than absorb it.

        E7 confronted it, and the whole floor is gone rather than reduced --
        because the denominator was the bug, not the discretisation. Against the
        EXPECTED MAXIMUM under uniform arrival a metronome scores excess 0.48:
        LESS concentrated than chance, as a metronome should be, so it takes no
        spike penalty at all. A discretisation floor cannot survive a reference
        that is discretised the same way.
        """
        assert C._penalty_from_days(np.arange(0, 100, 2.0)) == pytest.approx(0.0, abs=1e-9)

        from src.trust.factors import burstiness, spike_excess
        stamps = _stamps(np.arange(0, 100, 2.0))
        assert burstiness(stamps) == pytest.approx(-1.0, abs=1e-6)
        assert spike_excess(stamps) < 1.0, "a metronome is less peaked than chance"

    def test_a_clump_is_penalised(self):
        clumped = np.concatenate([np.full(20, 10.0), np.arange(0, 120, 12.0)])
        assert C._penalty_from_days(clumped) > 0.3


class TestPoissonNull:
    def test_null_is_matched_on_n_and_span(self):
        rng = np.random.default_rng(SEED)
        vals = C.poisson_null(n=40, span_days=365.0, rng=rng, n_sim=25)
        assert len(vals) == 25
        assert all(0.0 <= v <= 1.0 for v in vals)

    def test_null_is_reproducible_from_the_project_seed(self):
        a = C.poisson_null(30, 200.0, np.random.default_rng(SEED), n_sim=20)
        b = C.poisson_null(30, 200.0, np.random.default_rng(SEED), n_sim=20)
        assert a == b

    def test_null_scores_above_a_genuine_campaign(self):
        """
        The null must sit ABOVE contrived bursty data, or it is not measuring
        what it claims. A random stream is by construction less suspicious than
        a clump.
        """
        rng = np.random.default_rng(SEED)
        null = C.poisson_null(n=30, span_days=300.0, rng=rng, n_sim=100)
        campaign = np.concatenate([np.full(25, 150.0), np.linspace(0, 300, 5)])
        assert float(np.mean(null)) > 1.0 - C._penalty_from_days(campaign)

    def test_null_scores_below_perfectly_regular_arrival(self):
        """
        And BELOW perfectly regular arrival, which is the other bound. Random is
        between metronomic and clumped -- if the null is not, the simulation is
        not a Poisson process.
        """
        rng = np.random.default_rng(SEED)
        null = C.poisson_null(n=30, span_days=300.0, rng=rng, n_sim=100)
        regular = 1.0 - C._penalty_from_days(np.linspace(0, 300, 30))
        assert float(np.mean(null)) < regular


class TestCalibrate:
    def _corpus(self, n=40, span=400.0):
        rng = np.random.default_rng(7)
        return {
            "P1": {"amazon": _stamps(np.sort(rng.uniform(0, span, n)))},
            "P2": {"amazon": _stamps(np.linspace(0, span, n))},
        }

    def test_thin_sources_are_gated_out(self):
        """Same F5_SRC_MIN gate as production f5; below it the estimate is noise."""
        d = C.calibrate({"P1": {"amazon": _stamps(range(4))}})
        assert d["n_sources"] == 0

    def test_reports_observed_and_null_per_source(self):
        d = C.calibrate(self._corpus())
        assert d["n_sources"] == 2
        assert "amazon" in d["by_source"]
        for r in d["rows"]:
            assert r["f5_null_p05"] <= r["f5_null_p50"] <= r["f5_null_p95"]

    def test_regular_product_scores_above_its_own_null(self):
        """
        A metronomic stream is LESS suspicious than random, so it must land
        above its matched null -- the sign of the comparison has to be right or
        every verdict inverts.

        Compared against the null MEDIAN, not its p95. Since E7 a clean stream
        scores exactly 1.0, and enough null draws also reach 1.0 that the null's
        own p95 is 1.0 -- so a strict `>` against p95 cannot hold at the ceiling
        for any stream whatsoever, however regular. That is saturation, not an
        inverted sign, and the median keeps the directional claim testable.
        """
        d = C.calibrate(self._corpus())
        regular = next(r for r in d["rows"] if r["product_id"] == "P2")
        assert regular["f5_observed"] > regular["f5_null_p50"]
        assert regular["f5_observed"] >= regular["f5_null_p95"]

    def test_constants_are_never_written(self):
        """
        The whole premise is that this measures and does not decide. Pinned
        because 'while we are here, just set the weight' is the obvious next
        edit and it would turn a diagnostic into an unreviewed model change.
        """
        import src.trust.constants as K
        before = (K.F5_BURST_WEIGHT, K.F5_SPIKE_WEIGHT, K.F5_SPIKE_DIVISOR)
        C.calibrate(self._corpus())
        assert (K.F5_BURST_WEIGHT, K.F5_SPIKE_WEIGHT, K.F5_SPIKE_DIVISOR) == before
