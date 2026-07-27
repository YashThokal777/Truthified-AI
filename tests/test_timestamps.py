"""
Timestamp normalisation tests.

Three sources, three formats:
    Amazon  -> Unix MILLISECONDS
    Reddit  -> Unix SECONDS
    YouTube -> ISO 8601 strings

A milliseconds/seconds mix-up produces the year 1970 or the year 55000 and would
corrupt f5 (Temporal Consistency) invisibly -- f5 is the factor least likely to
be manually sanity-checked, which is exactly why it needs a test.

The plausible-year assertion catches the mistake immediately.
"""

from datetime import datetime, timezone

import pytest

from src.collect.amazon_loader import _to_opinion_unit, opinion_unit_from_cache_dict

MIN_YEAR = 1996  # Amazon Reviews 2023 starts May 1996
MAX_YEAR = 2030


def assert_plausible(dt: datetime, label: str = ""):
    assert dt.tzinfo is not None, f"{label}: timestamp must be timezone-aware"
    assert MIN_YEAR <= dt.year <= MAX_YEAR, (
        f"{label}: year {dt.year} is implausible -- almost certainly a "
        f"seconds/milliseconds mix-up"
    )


class TestAmazonTimestamps:
    def test_milliseconds_parsed_correctly(self):
        # 1588687728923 ms = 2020-05-05, from the official dataset card example
        unit = _to_opinion_unit({
            "rating": 5.0, "title": "t", "text": "b", "parent_asin": "B00YQ6X8EO",
            "user_id": "AGKHLEW2SOWHNMFQIJGBECAF7INQ", "timestamp": 1588687728923,
            "verified_purchase": True, "helpful_vote": 0,
        })
        assert_plausible(unit.timestamp, "amazon ms")
        assert unit.timestamp.year == 2020

    def test_treating_ms_as_seconds_would_be_caught(self):
        """
        Proof the guard actually fires. Dividing by 1e6 instead of 1e3 lands in
        1970; treating seconds as if they were already correct but far future
        lands past MAX_YEAR. Both must trip the assertion.
        """
        too_early = datetime.fromtimestamp(1588687728923 / 1_000_000, tz=timezone.utc)
        assert too_early.year == 1970
        with pytest.raises(AssertionError, match="implausible"):
            assert_plausible(too_early, "divided by 1e6")

        too_late = datetime(9999, 1, 1, tzinfo=timezone.utc)
        with pytest.raises(AssertionError, match="implausible"):
            assert_plausible(too_late, "far future")

    def test_earliest_dataset_timestamp(self):
        unit = _to_opinion_unit({
            "rating": 4.0, "title": "t", "text": "b", "parent_asin": "P",
            "user_id": "u", "timestamp": 831168000000,  # 1996-05-04
        })
        assert_plausible(unit.timestamp, "amazon earliest")
        assert unit.timestamp.year == 1996

    def test_missing_timestamp_falls_back_to_now(self):
        unit = _to_opinion_unit({
            "rating": 4.0, "title": "t", "text": "b", "parent_asin": "P", "user_id": "u",
        })
        assert_plausible(unit.timestamp, "amazon missing")

    def test_metadata_fields_captured(self):
        """verified_purchase and helpful_vote are f2 and detector features."""
        unit = _to_opinion_unit({
            "rating": 5.0, "title": "t", "text": "b", "parent_asin": "P", "user_id": "u",
            "timestamp": 1588687728923, "verified_purchase": True, "helpful_vote": 7,
        })
        assert unit.verified_purchase is True
        assert unit.helpful_vote == 7

    def test_author_id_is_hashed(self):
        raw = "AGKHLEW2SOWHNMFQIJGBECAF7INQ"
        unit = _to_opinion_unit({
            "rating": 5.0, "title": "t", "text": "b", "parent_asin": "P",
            "user_id": raw, "timestamp": 1588687728923,
        })
        assert raw not in unit.author_hash
        assert len(unit.author_hash) == 64  # sha256 hex


class TestRedditTimestamps:
    def test_seconds_parsed_correctly(self):
        created_utc = 1700000000.0  # 2023-11-14
        dt = datetime.fromtimestamp(created_utc, tz=timezone.utc)
        assert_plausible(dt, "reddit seconds")
        assert dt.year == 2023

    def test_dividing_reddit_by_1000_would_be_caught(self):
        """The copy-paste error from the Amazon collector, caught."""
        wrong = datetime.fromtimestamp(1700000000.0 / 1000, tz=timezone.utc)
        with pytest.raises(AssertionError, match="implausible"):
            assert_plausible(wrong, "reddit wrongly divided")


class TestYouTubeTimestamps:
    def test_iso8601_with_z_parsed_correctly(self):
        dt = datetime.fromisoformat("2024-03-15T10:23:45Z".replace("Z", "+00:00"))
        assert_plausible(dt, "youtube iso")
        assert (dt.year, dt.month, dt.day) == (2024, 3, 15)

    def test_naive_iso_string_is_rejected_by_the_schema(self):
        from src.preprocess.schema import OpinionUnit
        naive = datetime.fromisoformat("2024-03-15T10:23:45")
        with pytest.raises(ValueError, match="timezone-aware"):
            OpinionUnit(text="t", source="youtube", timestamp=naive,
                        author_hash="a", rating=None, product_id="p")


class TestCacheRoundTrip:
    def test_round_trip_preserves_timestamp_and_metadata(self):
        original = _to_opinion_unit({
            "rating": 5.0, "title": "t", "text": "b", "parent_asin": "P", "user_id": "u",
            "timestamp": 1588687728923, "verified_purchase": True, "helpful_vote": 3,
        })
        from src.collect.amazon_loader import _opinion_unit_to_cache_dict
        restored = opinion_unit_from_cache_dict(_opinion_unit_to_cache_dict(original))
        assert restored.timestamp == original.timestamp
        assert restored.verified_purchase is True
        assert restored.helpful_vote == 3
        assert_plausible(restored.timestamp, "round trip")

    def test_old_cache_without_new_fields_still_loads(self):
        """Backwards compatibility with the milestone cache file."""
        restored = opinion_unit_from_cache_dict({
            "text": "old cache entry", "source": "amazon",
            "timestamp": "2020-05-05T14:08:48.923000+00:00",
            "author_hash": "abc", "rating": 4.0, "product_id": "P",
        })
        assert restored.verified_purchase is None
        assert_plausible(restored.timestamp, "legacy cache")


class TestCorpusSizing:
    def test_caps_allow_scorable_products(self):
        """
        Regression guard: the milestone config (50 x 20) put every product at or
        below N_MIN, so every one would have been refused.
        """
        from src.collect.amazon_loader import MAX_REVIEWS_PER_PRODUCT, MIN_REVIEWS_PER_PRODUCT
        from src.trust.constants import N_MIN
        assert MAX_REVIEWS_PER_PRODUCT > N_MIN
        assert MIN_REVIEWS_PER_PRODUCT >= N_MIN
