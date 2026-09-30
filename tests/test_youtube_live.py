"""
Tests for live, in-memory YouTube collection (src/collect/youtube_live.py).

Everything runs offline: collect_for_product, get_youtube_client and
fetch_video_meta are all monkeypatched, so this never touches the YouTube
API -- same discipline tests/test_reddit_live.py already applies.
"""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from src.collect.youtube_live import ensure_youtube_collected
from src.preprocess.schema import OpinionUnit


def _unit(text="some comment", author_hash="a" * 64, ts=None, product_id="P1",
          source_url="https://www.youtube.com/watch?v=abc123&lc=xyz"):
    return OpinionUnit(
        text=text, source="youtube",
        timestamp=ts or datetime(2026, 1, 1, tzinfo=timezone.utc),
        author_hash=author_hash, rating=None, product_id=product_id,
        source_url=source_url, like_count=3,
    )


class TestEnsureYoutubeCollected:
    def test_no_title_returns_empty_without_calling_collect(self):
        with patch("src.collect.youtube_live.collect_for_product") as mock_collect:
            units, video_meta = ensure_youtube_collected("P1", "", "brand")
        assert units == []
        assert video_meta == {}
        mock_collect.assert_not_called()

    def test_collection_exception_degrades_to_empty(self):
        """A live assessment must not 500 because YouTube collection broke."""
        with patch("src.collect.youtube_live.get_youtube_client", return_value=MagicMock()), \
             patch("src.collect.youtube_live.collect_for_product",
                   side_effect=RuntimeError("boom")):
            units, video_meta = ensure_youtube_collected("P1", "some title", None)
        assert units == []
        assert video_meta == {}

    def test_success_with_no_units_returns_empty(self):
        with patch("src.collect.youtube_live.get_youtube_client", return_value=MagicMock()), \
             patch("src.collect.youtube_live.collect_for_product", return_value=[]):
            units, video_meta = ensure_youtube_collected("P1", "some title", None)
        assert units == []
        assert video_meta == {}

    def test_success_returns_the_collected_units_and_video_meta(self):
        collected = [_unit(text="a")]
        with patch("src.collect.youtube_live.get_youtube_client", return_value=MagicMock()), \
             patch("src.collect.youtube_live.collect_for_product", return_value=collected), \
             patch("src.collect.youtube_live.fetch_video_meta",
                   return_value={"abc123": {"is_sponsored": False}}):
            units, video_meta = ensure_youtube_collected("P1", "some title", None)
        assert units == collected
        assert video_meta == {"abc123": {"is_sponsored": False}}

    def test_video_meta_fetch_failure_does_not_lose_the_units(self):
        """Sponsorship meta is best-effort: a failure fetching it must not
        cost the comments already collected."""
        collected = [_unit(text="a")]
        with patch("src.collect.youtube_live.get_youtube_client", return_value=MagicMock()), \
             patch("src.collect.youtube_live.collect_for_product", return_value=collected), \
             patch("src.collect.youtube_live.fetch_video_meta",
                   side_effect=RuntimeError("quota exceeded")):
            units, video_meta = ensure_youtube_collected("P1", "some title", None)
        assert units == collected
        assert video_meta == {}

    def test_author_signals_are_attached_to_matching_units(self):
        """author_channel_ids -- {author_hash: channel_id}, filled in by
        collect_for_product -- drives a batched profile lookup, attached
        directly onto the units that author wrote."""
        author_hash = "b" * 64
        channel_id = "UCxxxxxxxxxxxxxxxxxxxxxx"
        collected = [_unit(text="a", author_hash=author_hash)]

        def fake_collect(client, product_id, title, product_title=None,
                         brand=None, author_channel_ids=None, about=None):
            if author_channel_ids is not None:
                author_channel_ids[author_hash] = channel_id
            return collected

        with patch("src.collect.youtube_live.get_youtube_client", return_value=MagicMock()), \
             patch("src.collect.youtube_live.collect_for_product", side_effect=fake_collect), \
             patch("src.collect.youtube_live.fetch_video_meta", return_value={}), \
             patch("src.collect.author_profiles.get_youtube_profiles",
                   return_value={channel_id: {"account_age_days": 900}}):
            units, _ = ensure_youtube_collected("P1", "some title", None)

        assert units[0].account_age_days == 900

    def test_author_lookup_failure_does_not_lose_the_units(self):
        """Author profiling is best-effort -- one failure must not cost the
        comments already collected."""
        author_hash = "c" * 64
        collected = [_unit(text="a", author_hash=author_hash)]

        def fake_collect(client, product_id, title, product_title=None,
                         brand=None, author_channel_ids=None, about=None):
            if author_channel_ids is not None:
                author_channel_ids[author_hash] = "UCsomechannel"
            return collected

        with patch("src.collect.youtube_live.get_youtube_client", return_value=MagicMock()), \
             patch("src.collect.youtube_live.collect_for_product", side_effect=fake_collect), \
             patch("src.collect.youtube_live.fetch_video_meta", return_value={}), \
             patch("src.collect.author_profiles.get_youtube_profiles",
                   side_effect=RuntimeError("api dead")):
            units, _ = ensure_youtube_collected("P1", "some title", None)

        assert units == collected
