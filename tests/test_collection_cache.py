"""
Tests for the 24h persistent live-collection cache (src/db/collection_cache.py).

Everything here that would otherwise touch Postgres mocks
SessionLocal/init_db directly (same MagicMock-session style
tests/test_llm_summary.py::TestGetOrGenerateSummary already uses for the
one other DB-backed cache-check-then-generate function in this codebase) --
this file adds the one thing that pattern didn't yet need: a real,
executable check that a DB error degrades to "stale," never raises past
this module's boundary, per get_or_refresh's own fail-soft contract.
"""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.db import collection_cache as C
from src.db.load import text_hash, unit_to_row
from src.preprocess.schema import OpinionUnit

# Captured at IMPORT time, before tests/conftest.py's session-scoped
# `_no_live_collection_cache_in_tests` autouse fixture ever runs (fixtures
# are instantiated when a test needs them, which is after collection/import
# of every test module) -- so this is guaranteed to be the real
# get_or_refresh, not that fixture's always-miss replacement. TestGetOrRefresh
# below calls THIS, not C.get_or_refresh, specifically so this file can
# exercise the real staleness-check/collect/merge logic the rest of the
# suite deliberately bypasses.
_REAL_GET_OR_REFRESH = C.get_or_refresh

BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _unit(**overrides):
    fields = dict(
        text="the battery lasted about eight hours of continuous playback",
        source="youtube_transcript",
        timestamp=BASE,
        author_hash="creator-1",
        rating=None,
        product_id="IN-X",
    )
    fields.update(overrides)
    return OpinionUnit(**fields)


def _row_from_unit(unit: OpinionUnit):
    """A SimpleNamespace exposing exactly the attributes a real
    OpinionUnitRecord row would -- built FROM unit_to_row's own output so
    this test exercises the real column mapping both ways, not a
    hand-duplicated one that could silently drift from unit_to_row."""
    row = unit_to_row(unit, text_hash(unit))
    return SimpleNamespace(**row)


class TestOpinionUnitFromDbRow:
    def test_round_trips_every_persisted_field(self):
        disclosure = {"kind": "gifted", "quote": "this was sent to me",
                      "start": 42.5, "phrase": "sent to me"}
        passages = [{"start": 18.2, "text": "the battery lasted about eight hours"}]
        dropped = [{"start": 0.5, "text": "welcome back", "reason": "channel_plug"}]
        original = _unit(
            source_url="https://example.test/v1", verified_purchase=True,
            helpful_vote=3, like_count=7, timestamp_inherited=True,
            video_sponsored=True, transcript_passages=passages,
            transcript_dropped=dropped, sponsorship_disclosure=disclosure,
        )

        rebuilt = C.opinion_unit_from_db_row(_row_from_unit(original))

        assert rebuilt.text == original.text
        assert rebuilt.source == original.source
        assert rebuilt.timestamp == original.timestamp
        assert rebuilt.author_hash == original.author_hash
        assert rebuilt.rating == original.rating
        assert rebuilt.product_id == original.product_id
        assert rebuilt.source_url == original.source_url
        assert rebuilt.verified_purchase is True
        assert rebuilt.helpful_vote == 3
        assert rebuilt.like_count == 7
        assert rebuilt.timestamp_inherited is True
        assert rebuilt.video_sponsored is True
        assert rebuilt.transcript_passages == passages
        assert rebuilt.transcript_dropped == dropped
        assert rebuilt.sponsorship_disclosure == disclosure

    def test_null_timestamp_does_not_raise(self):
        """Flipkart-style timestamp-less units are legal (schema.py's own
        rule); OpinionUnit.__post_init__ only rejects a NAIVE (non-UTC)
        timestamp, never a missing one."""
        original = _unit(timestamp=None, source="flipkart")
        rebuilt = C.opinion_unit_from_db_row(_row_from_unit(original))
        assert rebuilt.timestamp is None

    def test_never_sets_any_analysis_field(self):
        """Analysis (sentiment_label, fabrication_prob, ...) lives in
        UnitAnalysisRecord, a separate table this module never reads --
        see this module's own docstring on why analysis is re-run, not
        cached. A DB-reconstructed unit must look exactly like a
        freshly-collected, not-yet-analysed one to the rest of the
        pipeline."""
        rebuilt = C.opinion_unit_from_db_row(_row_from_unit(_unit()))
        assert rebuilt.sentiment_label is None
        assert rebuilt.fabrication_prob is None
        assert rebuilt.promo_prob is None
        assert rebuilt.author_credibility is None


class TestGetOrRefresh:
    def test_cache_hit_with_units_never_calls_collect_fn(self):
        cached = [_unit()]
        with patch.object(C, "_try_serve_from_cache", return_value=cached), \
             patch.object(C, "_mark_collected_fail_soft") as mock_mark, \
             patch.object(C, "_merge_and_reload") as mock_merge:
            collect_fn = MagicMock()
            result = _REAL_GET_OR_REFRESH("P1", "reddit", collect_fn)
        collect_fn.assert_not_called()
        mock_mark.assert_not_called()
        mock_merge.assert_not_called()
        assert result == cached

    def test_cache_hit_confirmed_empty_never_calls_collect_fn(self):
        """A prior check that found nothing for this source is still a real
        hit -- see CollectionStatusRecord's own docstring on why an empty
        result must not be treated as 'never checked'."""
        with patch.object(C, "_try_serve_from_cache", return_value=[]):
            collect_fn = MagicMock()
            result = _REAL_GET_OR_REFRESH("P1", "reddit", collect_fn)
        collect_fn.assert_not_called()
        assert result == []

    def test_cache_miss_calls_collect_fn_and_marks_collected(self):
        fresh = [_unit()]
        with patch.object(C, "_try_serve_from_cache", return_value=None), \
             patch.object(C, "_mark_collected_fail_soft") as mock_mark, \
             patch.object(C, "_merge_and_reload", return_value=fresh) as mock_merge:
            collect_fn = MagicMock(return_value=fresh)
            result = _REAL_GET_OR_REFRESH("P1", "reddit", collect_fn)
        collect_fn.assert_called_once()
        mock_mark.assert_called_once_with("P1", "reddit")
        mock_merge.assert_called_once_with("P1", "reddit", fresh)
        assert result == fresh

    def test_cache_miss_with_empty_result_still_marks_collected(self):
        """REGRESSION target: a product with one genuinely quiet source must
        not re-attempt that source's full live search on every single view
        forever -- marking collected has to happen even when collect_fn()
        finds nothing."""
        with patch.object(C, "_try_serve_from_cache", return_value=None), \
             patch.object(C, "_mark_collected_fail_soft") as mock_mark, \
             patch.object(C, "_merge_and_reload") as mock_merge:
            collect_fn = MagicMock(return_value=[])
            result = _REAL_GET_OR_REFRESH("P1", "reddit", collect_fn)
        mock_mark.assert_called_once_with("P1", "reddit")
        mock_merge.assert_not_called()  # nothing to persist
        assert result == []


class TestFailSoft:
    """The one contract that matters most: a broken Postgres must cost
    avoidable latency (a cache miss), never a broken assessment."""

    def test_staleness_check_db_error_degrades_to_a_miss(self):
        with patch("src.db.collection_cache.init_db", side_effect=RuntimeError("db down")):
            result = C._try_serve_from_cache("P1", "reddit")
        assert result is None

    def test_mark_collected_db_error_is_swallowed(self):
        """Must not raise -- get_or_refresh calls this after collect_fn has
        already succeeded, and a failure here must not cost those units."""
        with patch("src.db.collection_cache.init_db", side_effect=RuntimeError("db down")):
            C._mark_collected_fail_soft("P1", "reddit")  # must not raise

    def test_merge_and_reload_db_error_returns_fresh_units_unchanged(self):
        fresh = [_unit()]
        with patch("src.db.collection_cache.init_db", side_effect=RuntimeError("db down")):
            result = C._merge_and_reload("P1", "reddit", fresh)
        assert result == fresh

    def test_get_or_refresh_end_to_end_degrades_to_live_collection(self):
        """With every internal DB call broken, get_or_refresh must behave
        exactly like collection did before this cache existed: always call
        collect_fn, return its result directly."""
        fresh = [_unit()]
        collect_fn = MagicMock(return_value=fresh)
        with patch("src.db.collection_cache.init_db", side_effect=RuntimeError("db down")):
            result = _REAL_GET_OR_REFRESH("P1", "reddit", collect_fn)
        collect_fn.assert_called_once()
        assert result == fresh
