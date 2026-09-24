"""
collect_for_query's asin fast path (src/collect/amazon_in_opencli.py) --
see its own docstring for why skipping find_listing's re-search matters
once /api/resolve can show more than one real variant of a product.

Everything runs offline: find_listing and _fetch_reviews_page are
monkeypatched, same discipline tests/test_amazon_in_live.py already
applies one layer up.
"""

from unittest.mock import patch

from src.collect.amazon_in_opencli import _reviews_url, collect_for_query


class TestCollectForQueryAsin:
    def test_asin_given_skips_find_listing_entirely(self):
        """The whole point: an already-known-correct ASIN must not go
        through ANOTHER relevance-scored search that could rank a
        different, merely-similar listing above it."""
        with patch("src.collect.amazon_in_opencli.find_listing") as mock_find, \
             patch("src.collect.amazon_in_opencli._fetch_reviews_page",
                   return_value="") as mock_fetch:
            units, error = collect_for_query("P1", "Raspberry Pi 5 4GB",
                                              asin="B0ASIN0002")

        mock_find.assert_not_called()
        mock_fetch.assert_called_once_with(_reviews_url("B0ASIN0002"))
        assert units == []
        assert error is None

    def test_no_asin_still_uses_find_listing(self):
        """Every other caller (a raw typed query with no resolved listing
        yet) is unaffected -- same search-and-score path as before."""
        with patch("src.collect.amazon_in_opencli.find_listing",
                   return_value=("Some Title", "B0FOUND123",
                                 _reviews_url("B0FOUND123"))) as mock_find, \
             patch("src.collect.amazon_in_opencli._fetch_reviews_page",
                   return_value="") as mock_fetch:
            units, error = collect_for_query("P1", "raspberry pi")

        mock_find.assert_called_once_with("raspberry pi")
        mock_fetch.assert_called_once_with(_reviews_url("B0FOUND123"))
        assert units == []
        assert error is None
