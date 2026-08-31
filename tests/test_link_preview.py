"""
src.resolve.link_preview.fetch_preview -- the one behaviour worth pinning
directly rather than only through the API layer: a page with no product
image is NOT "available", even if it has a real <title>. See the module's
own docstring for the real incident this guards against (a pasted
search/category link's page title, "Amazon.in : wireless headphones", was
used as a product name and ran a doomed assessment).

_browser_cmd is monkeypatched -- no real opencli subprocess in tests, same
contract as tests/test_api.py's TestResolve.
"""

import pytest

from src.resolve import link_preview


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(link_preview.time, "sleep", lambda *_: None)


def _fake_browser_cmd(eval_result):
    def _cmd(*args):
        if args[0] == "eval":
            return eval_result
        return {}
    return _cmd


class TestFetchPreview:
    def test_a_page_with_no_image_is_not_available(self, monkeypatch):
        """A search/category page has a real page title but no ONE
        product's image -- that absence is the signal, not the title."""
        monkeypatch.setattr(
            link_preview, "_browser_cmd",
            _fake_browser_cmd({"title": "Amazon.in : wireless headphones", "image": None}))

        result = link_preview.fetch_preview("https://www.amazon.in/s?k=wireless+headphones")
        assert result["available"] is False
        assert result["image_url"] is None

    def test_a_real_product_page_is_available(self, monkeypatch):
        monkeypatch.setattr(
            link_preview, "_browser_cmd",
            _fake_browser_cmd({
                "title": "boAt Rockerz 255 Pro+ (Navy Blue)",
                "image": "https://m.media-amazon.com/images/I/61HZLDc2ykL._SX679_.jpg",
            }))

        result = link_preview.fetch_preview("https://www.amazon.in/dp/B08TTXNZ4Y")
        assert result["available"] is True
        assert result["title"] == "boAt Rockerz 255 Pro+ (Navy Blue)"
        assert result["image_url"] == "https://m.media-amazon.com/images/I/61HZLDc2ykL._SX679_.jpg"

    def test_a_junk_image_is_treated_as_no_image(self, monkeypatch):
        """A nav-sprite/icon slipping through eval's own fallback chain
        must still be rejected, same as the Markdown-era bug this replaced."""
        monkeypatch.setattr(
            link_preview, "_browser_cmd",
            _fake_browser_cmd({
                "title": "Some Page",
                "image": "https://m.media-amazon.com/images/G/31/gno/sprites/nav-sprite.png",
            }))

        result = link_preview.fetch_preview("https://www.amazon.in/dp/B0XXXXXXXX")
        assert result["available"] is False
        assert result["image_url"] is None

    def test_unsafe_url_characters_are_refused_without_touching_opencli(self, monkeypatch):
        def must_not_be_called(*args):
            raise AssertionError("must not call opencli for an unsafe url")
        monkeypatch.setattr(link_preview, "_browser_cmd", must_not_be_called)

        result = link_preview.fetch_preview("https://example.com/a&b")
        assert result["available"] is False
