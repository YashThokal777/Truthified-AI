"""
Tests for live, in-memory Reddit collection (src/collect/reddit_live.py).

Everything runs offline: collect_for_product is monkeypatched, so this never
touches OpenCLI or a real browser session.
"""

from datetime import datetime, timezone
from unittest.mock import patch

from src.collect.reddit_live import ensure_reddit_collected
from src.preprocess.schema import OpinionUnit


def _unit(text="some comment", author_hash="a" * 64, ts=None, product_id="P1"):
    return OpinionUnit(
        text=text, source="reddit",
        timestamp=ts or datetime(2026, 1, 1, tzinfo=timezone.utc),
        author_hash=author_hash, rating=None, product_id=product_id,
        source_url="https://reddit.com/r/x/y",
    )


class TestEnsureRedditCollected:
    def test_no_title_returns_empty_without_calling_collect(self):
        """A product with no title to search on must not crash the query --
        it just gets no live Reddit for this one call."""
        with patch("src.collect.reddit_live.collect_for_product") as mock_collect:
            units = ensure_reddit_collected("P1", "", "brand")
        assert units == []
        mock_collect.assert_not_called()

    def test_search_failure_returns_empty(self):
        """The SEARCH failed, not 'found nothing' -- still an empty list,
        since there is no 'attempted' state left to protect from a retry."""
        with patch("src.collect.reddit_live.collect_for_product",
                   return_value=([], "dead session")):
            units = ensure_reddit_collected("P1", "some title", None)
        assert units == []

    def test_collection_exception_degrades_to_empty(self):
        """A live assessment must not 500 because Reddit collection broke."""
        with patch("src.collect.reddit_live.collect_for_product",
                   side_effect=RuntimeError("boom")):
            units = ensure_reddit_collected("P1", "some title", None)
        assert units == []

    def test_success_with_no_units_returns_empty(self):
        with patch("src.collect.reddit_live.collect_for_product", return_value=([], None)):
            units = ensure_reddit_collected("P1", "some title", None)
        assert units == []

    def test_success_returns_the_collected_units(self):
        collected = [_unit(text="a"), _unit(text="b")]
        with patch("src.collect.reddit_live.collect_for_product",
                   return_value=(collected, None)):
            units = ensure_reddit_collected("P1", "some title", None)
        assert units == collected

    def test_author_signals_are_attached_to_matching_units(self):
        """author_names -- {author_hash: username}, filled in by
        collect_for_product -- drives a profile lookup per author, attached
        directly onto the units that author wrote."""
        author_hash = "b" * 64
        collected = [_unit(text="a", author_hash=author_hash)]

        def fake_collect(product_id, query, author_names=None, about=None):
            if author_names is not None:
                author_names[author_hash] = "some_username"
            return collected, None

        with patch("src.collect.reddit_live.collect_for_product", side_effect=fake_collect), \
             patch("src.collect.author_profiles.get_reddit_profile",
                   return_value={"account_age_days": 400, "author_karma": 1200}):
            units = ensure_reddit_collected("P1", "some title", None)

        assert units[0].account_age_days == 400
        assert units[0].author_karma == 1200

    def test_author_lookup_failure_does_not_lose_the_units(self):
        """Author profiling is best-effort -- one lookup failing must not
        cost the units already collected."""
        author_hash = "c" * 64
        collected = [_unit(text="a", author_hash=author_hash)]

        def fake_collect(product_id, query, author_names=None, about=None):
            if author_names is not None:
                author_names[author_hash] = "some_username"
            return collected, None

        with patch("src.collect.reddit_live.collect_for_product", side_effect=fake_collect), \
             patch("src.collect.author_profiles.get_reddit_profile",
                   side_effect=RuntimeError("opencli dead")):
            units = ensure_reddit_collected("P1", "some title", None)

        assert units == collected
