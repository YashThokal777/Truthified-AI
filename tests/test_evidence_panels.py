"""
The timeline, burst and freshness panels
(src/api/services._timeline / _burst_breakdown / _collection_freshness).

What is pinned here is what would let a panel say more than the analysis
does: a pooled arrival series (the artefact f5 removed by going per-source),
a burst statistic restated on this side instead of taken from factors.py, or
a collection time invented when the status table cannot be reached.
"""

from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from src.api.services import _burst_breakdown, _collection_freshness, _timeline
from src.preprocess.schema import OpinionUnit
from src.trust import factors as F
from src.trust.constants import F5_SPIKE_WINDOW_DAYS, F5_SRC_MIN

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)


def unit(i, source="amazon", days=0.0, label="positive", **kw):
    return OpinionUnit(
        text=f"review {i}", source=source, timestamp=BASE + timedelta(days=days),
        author_hash=f"{source}{i}".ljust(64, "0"), rating=4.0, product_id="T",
        sentiment_label=label, fabrication_prob=0.0, **kw,
    )


def spread(n, source="amazon", step=9.0, label="positive", start=0.0):
    return [unit(i, source, start + i * step, label) for i in range(n)]


class TestTimeline:
    def test_too_few_stamped_units_is_unavailable(self):
        out = _timeline([unit(0)], F)
        assert out["available"] is False
        assert out["buckets"] == []

    def test_sources_stay_separate_and_are_never_pooled(self):
        """
        The load-bearing guarantee. f5 is per-source because pooling was
        measured to manufacture burstiness (0.581 pooled vs 0.319 Amazon
        alone); a timeline that summed sources into one series would hand a
        reader that same artefact visually.
        """
        units = spread(6, "amazon", step=30) + spread(6, "youtube", step=30)
        out = _timeline(units, F)
        assert out["available"] is True
        every = {s for b in out["buckets"] for s in b["per_source"]}
        assert every == {"amazon", "youtube"}
        # Each bucket keeps its own per-source counts rather than a total only.
        assert all(isinstance(b["per_source"], dict) for b in out["buckets"])

    def test_a_buckets_total_matches_its_own_sources(self):
        units = spread(6, "amazon", step=30) + spread(6, "youtube", step=30)
        for b in _timeline(units, F)["buckets"]:
            assert b["total"] == sum(b["per_source"].values())

    def test_a_short_span_buckets_by_week(self):
        assert _timeline(spread(8, step=4), F)["bucket"] == "week"

    def test_a_long_span_buckets_by_quarter(self):
        assert _timeline(spread(40, step=40), F)["bucket"] == "quarter"

    def test_sentiment_is_counted_per_bucket(self):
        units = spread(4, step=1, label="negative")
        counted = sum(b["sentiment"].get("negative", 0)
                      for b in _timeline(units, F)["buckets"])
        assert counted == 4

    def test_only_credible_units_are_plotted(self):
        """The timeline must describe the same evidence base the score was
        built on, or a reader counting bars lands on a different number."""
        keep = spread(6, step=5)
        dropped = [unit(99, days=7, irrelevance_prob=1.0)]
        out = _timeline(keep + dropped, F)
        assert out["n_units"] == len(keep)


class TestBurst:
    def test_a_source_below_the_factors_gate_is_not_measured(self):
        out = _burst_breakdown(spread(F5_SRC_MIN - 1), F)
        row = out["per_source"][0]
        assert row["measured"] is False
        assert row["burstiness"] is None and row["penalty"] is None

    def test_a_source_at_the_gate_is_measured(self):
        row = _burst_breakdown(spread(F5_SRC_MIN), F)["per_source"][0]
        assert row["measured"] is True
        assert row["burstiness"] is not None

    def test_every_number_comes_from_factors_not_from_arithmetic_here(self):
        """
        f5_penalty's docstring records what a second copy of this formula
        cost last time: two callers silently measuring a formula that no
        longer existed. The panel is a third caller, so it must agree with
        factors.py exactly, not approximately.
        """
        units = spread(F5_SRC_MIN + 4)
        stamps = [u.timestamp for u in units]
        row = _burst_breakdown(units, F)["per_source"][0]
        assert row["burstiness"] == F.burstiness(stamps)
        assert row["spike_excess"] == F.spike_excess(stamps)
        assert row["penalty"] == F.f5_penalty(stamps)

    def test_each_source_is_measured_on_its_own_stream(self):
        units = spread(F5_SRC_MIN, "amazon") + spread(F5_SRC_MIN, "youtube")
        out = _burst_breakdown(units, F)
        assert {r["source"] for r in out["per_source"]} == {"amazon", "youtube"}
        assert all(r["n"] == F5_SRC_MIN for r in out["per_source"])

    def test_a_span_shorter_than_the_window_has_no_spike_figure(self):
        """One window cannot be busier than itself -- spike_excess says so by
        returning None, and the panel passes that through rather than
        substituting a 1.0."""
        tight = spread(F5_SRC_MIN, step=0.01)
        row = _burst_breakdown(tight, F)["per_source"][0]
        assert row["spike_excess"] is None

    def test_the_window_is_the_factors_own(self):
        assert _burst_breakdown(spread(3), F)["window_days"] == F5_SPIKE_WINDOW_DAYS


class TestFreshness:
    def test_an_unreachable_status_table_reports_unavailable_not_a_guess(self):
        """A dashboard that printed 'collected just now' because it could not
        reach the table would be inventing the one fact this panel exists to
        report."""
        with patch("src.db.collection_cache.init_db", side_effect=RuntimeError("no db")):
            out = _collection_freshness("T")
        assert out["available"] is False
        assert out["sources"] == []

    def test_no_rows_is_also_unavailable(self):
        with patch("src.db.collection_cache.SessionLocal") as sl, \
             patch("src.db.collection_cache.init_db"):
            sl.return_value.query.return_value.filter.return_value.all.return_value = []
            out = _collection_freshness("T")
        assert out["available"] is False

    def test_real_rows_report_an_age(self):
        class Row:
            source = "amazon_in"
            collected_at = datetime.now(timezone.utc) - timedelta(hours=2)

        with patch("src.db.collection_cache.SessionLocal") as sl, \
             patch("src.db.collection_cache.init_db"):
            sl.return_value.query.return_value.filter.return_value.all.return_value = [Row()]
            out = _collection_freshness("T")
        assert out["available"] is True
        assert out["sources"][0]["source"] == "amazon_in"
        assert 7000 < out["sources"][0]["age_s"] < 7400
