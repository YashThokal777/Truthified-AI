"""
Tests for live, in-memory amazon.in collection (src/collect/amazon_in_live.py).

Everything runs offline: collect_for_query is monkeypatched, so this never
touches OpenCLI or a real browser session -- same discipline
tests/test_reddit_live.py already applies to its own module.
"""

from datetime import datetime, timezone
from unittest.mock import patch

from src.collect.amazon_in_live import ensure_amazon_in_collected
from src.preprocess.schema import OpinionUnit


def _unit(text="some review", author_hash="a" * 64, ts=None, product_id="P1"):
    return OpinionUnit(
        text=text, source="amazon",
        timestamp=ts or datetime(2026, 1, 1, tzinfo=timezone.utc),
        author_hash=author_hash, rating=5.0, product_id=product_id,
        source_url="https://www.amazon.in/product-reviews/B000000000",
        verified_purchase=True,
    )


class TestEnsureAmazonInCollected:
    def test_no_title_returns_empty_without_calling_collect(self):
        """A product with no title to search on must not crash the query --
        it just gets no live amazon.in for this one call."""
        with patch("src.collect.amazon_in_live.collect_for_query") as mock_collect:
            units = ensure_amazon_in_collected("P1", "", "brand")
        assert units == []
        mock_collect.assert_not_called()

    def test_search_failure_returns_empty(self):
        with patch("src.collect.amazon_in_live.collect_for_query",
                   return_value=([], "dead session")):
            units = ensure_amazon_in_collected("P1", "some title", None)
        assert units == []

    def test_collection_exception_degrades_to_empty(self):
        """A live assessment must not 500 because amazon.in collection broke."""
        with patch("src.collect.amazon_in_live.collect_for_query",
                   side_effect=RuntimeError("boom")):
            units = ensure_amazon_in_collected("P1", "some title", None)
        assert units == []

    def test_success_with_no_units_returns_empty(self):
        with patch("src.collect.amazon_in_live.collect_for_query", return_value=([], None)):
            units = ensure_amazon_in_collected("P1", "some title", None)
        assert units == []

    def test_success_returns_the_collected_units(self):
        collected = [_unit(text="a"), _unit(text="b")]
        with patch("src.collect.amazon_in_live.collect_for_query",
                   return_value=(collected, None)):
            units = ensure_amazon_in_collected("P1", "some title", None)
        assert units == collected

    def test_asin_is_forwarded_to_collect_for_query(self):
        """A /api/resolve candidate's exact ASIN must reach collect_for_query
        so collection cannot re-search and converge on a different listing
        than the one the user picked -- see collect_for_query's own
        docstring."""
        with patch("src.collect.amazon_in_live.collect_for_query",
                   return_value=([], None)) as mock_collect:
            ensure_amazon_in_collected("P1", "Raspberry Pi 5 4GB", None,
                                        asin="B0ASIN0002")
        mock_collect.assert_called_once_with("P1", "Raspberry Pi 5 4GB",
                                              asin="B0ASIN0002")

    def test_no_asin_still_defaults_to_none(self):
        """The common case (a raw typed query, no resolved listing) is
        unchanged -- collect_for_query still falls back to its own search."""
        with patch("src.collect.amazon_in_live.collect_for_query",
                   return_value=([], None)) as mock_collect:
            ensure_amazon_in_collected("P1", "some title", None)
        mock_collect.assert_called_once_with("P1", "some title", asin=None)
