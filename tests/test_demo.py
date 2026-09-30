"""
Tests for demo.py::collect_live_units -- the CLI's live-collection entry
point, and (since 2026-09-05) one of the two callers of
src.db.collection_cache.get_or_refresh (the other is src/api/main.py's
_assess_events).

get_or_refresh itself is mocked here, not exercised for real -- that is
tests/test_collection_cache.py's job. This file pins the WIRING: that
collect_live_units asks for the right source name per collector, and that
each thunk it hands get_or_refresh actually calls the right
ensure_*_collected function with (product_id, title, brand) when invoked.
tests/conftest.py's autouse fixtures are irrelevant here since every
collector AND get_or_refresh are patched directly per test.
"""

from unittest.mock import patch

import demo as D


class TestCollectLiveUnits:
    def test_calls_get_or_refresh_once_per_source_with_this_products_id(self):
        calls = []

        def fake_get_or_refresh(product_id, source, collect_fn):
            calls.append((product_id, source))
            return []

        with patch("src.db.collection_cache.get_or_refresh", side_effect=fake_get_or_refresh), \
             patch("src.collect.reddit_live.ensure_reddit_collected", return_value=[]), \
             patch("src.collect.amazon_in_live.ensure_amazon_in_collected", return_value=[]), \
             patch("src.collect.youtube_live.ensure_youtube_collected", return_value=([], {})):
            D.collect_live_units("P1", "some title", "brand")

        sources = {source for _, source in calls}
        assert {"reddit", "amazon", "youtube"} <= sources
        assert all(pid == "P1" for pid, _ in calls)

    def test_reddit_thunk_calls_ensure_reddit_collected_with_title_and_brand(self):
        thunks = {}

        def fake_get_or_refresh(product_id, source, collect_fn):
            thunks[source] = collect_fn
            return []

        with patch("src.db.collection_cache.get_or_refresh", side_effect=fake_get_or_refresh), \
             patch("src.collect.reddit_live.ensure_reddit_collected", return_value=[]) as mock_reddit, \
             patch("src.collect.amazon_in_live.ensure_amazon_in_collected", return_value=[]), \
             patch("src.collect.youtube_live.ensure_youtube_collected", return_value=([], {})):
            D.collect_live_units("P1", "some title", "guessedbrand")
            thunks["reddit"]()

        mock_reddit.assert_called_once_with("P1", "some title", "guessedbrand")

    def test_amazon_thunk_calls_ensure_amazon_in_collected_with_title_and_brand(self):
        thunks = {}

        def fake_get_or_refresh(product_id, source, collect_fn):
            thunks[source] = collect_fn
            return []

        with patch("src.db.collection_cache.get_or_refresh", side_effect=fake_get_or_refresh), \
             patch("src.collect.reddit_live.ensure_reddit_collected", return_value=[]), \
             patch("src.collect.amazon_in_live.ensure_amazon_in_collected", return_value=[]) as mock_amazon, \
             patch("src.collect.youtube_live.ensure_youtube_collected", return_value=([], {})):
            D.collect_live_units("P1", "some title", "guessedbrand")
            thunks["amazon"]()

        mock_amazon.assert_called_once_with("P1", "some title", "guessedbrand", asin=None)

    def test_youtube_thunk_calls_ensure_youtube_collected_and_captures_video_meta(self):
        """The YouTube thunk is special: it must both return units to
        get_or_refresh AND stash video_meta out-of-band for the caller to
        read after youtube_future.result() -- see collect_live_units' own
        docstring on why that ordering needs no separate lock."""
        def fake_get_or_refresh(product_id, source, collect_fn):
            return collect_fn() if source == "youtube" else []

        meta = {"vid1": {"is_sponsored": False}}
        with patch("src.db.collection_cache.get_or_refresh", side_effect=fake_get_or_refresh), \
             patch("src.collect.reddit_live.ensure_reddit_collected", return_value=[]), \
             patch("src.collect.amazon_in_live.ensure_amazon_in_collected", return_value=[]), \
             patch("src.collect.youtube_live.ensure_youtube_collected",
                   return_value=([], meta)) as mock_youtube:
            units, video_meta = D.collect_live_units("P1", "some title", "guessedbrand")

        mock_youtube.assert_called_once_with("P1", "some title", "guessedbrand")
        assert video_meta == meta

    def test_youtube_cache_hit_gives_empty_video_meta_not_a_crash(self):
        """On a YouTube cache hit, get_or_refresh never invokes the thunk, so
        _youtube_video_meta is never populated -- video_meta must default to
        {} rather than raise a KeyError, and sponsorship scoring already
        treats {} as harmless (see collect_live_units' own docstring)."""
        def fake_get_or_refresh(product_id, source, collect_fn):
            return []  # every source is a "hit" that resolves to no units

        with patch("src.db.collection_cache.get_or_refresh", side_effect=fake_get_or_refresh), \
             patch("src.collect.reddit_live.ensure_reddit_collected") as mock_reddit, \
             patch("src.collect.amazon_in_live.ensure_amazon_in_collected") as mock_amazon, \
             patch("src.collect.youtube_live.ensure_youtube_collected") as mock_youtube:
            units, video_meta = D.collect_live_units("P1", "some title", "guessedbrand")

        mock_reddit.assert_not_called()
        mock_amazon.assert_not_called()
        mock_youtube.assert_not_called()
        assert video_meta == {}
        assert units == []
