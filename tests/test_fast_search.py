"""src/resolve/fast_search.py: SearXNG parsing, fallback, and caches."""

from unittest.mock import MagicMock

import pytest
import requests

from src.resolve import fast_search as FS


def _searxng_response(results):
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"results": results}
    return resp


@pytest.fixture
def searxng_on(monkeypatch):
    monkeypatch.setattr(FS, "_searxng_url", lambda: "http://searx.test")


def test_clean_title_strips_amazon_boilerplate():
    assert FS._clean_title(
        "Amazon.in: Buy boAt Rockerz 450 Headphones Online at Low Prices in India | boAt Reviews"
    ) == "boAt Rockerz 450 Headphones"
    assert FS._clean_title(
        "JBL Go 3 Portable Speaker : Amazon.in: Electronics"
    ) == "JBL Go 3 Portable Speaker"
    assert FS._clean_title("Sony WH-CH520 Wireless ...") == "Sony WH-CH520 Wireless"
    # Real SearXNG titles, 2026-09-26
    assert FS._clean_title(
        "JBL Go 3 Wireless Portable Bluetooth Mini Speaker, Small ... - Amazon"
    ) == "JBL Go 3 Wireless Portable Bluetooth Mini Speaker, Small"
    assert FS._clean_title(
        "iPhone 16 5G Mobile Phone with Camera Control - Amazon.in"
    ) == "iPhone 16 5G Mobile Phone with Camera Control"
    assert FS._clean_title(
        "boAt Rockerz 450/450R, 15 HRS Battery, 40mm Drivers, Padded Ear,"
    ) == "boAt Rockerz 450/450R, 15 HRS Battery, 40mm Drivers, Padded Ear"
    assert FS._clean_title("Sony WH-CH520 Headphones") == "Sony WH-CH520 Headphones"


def test_searxng_keeps_only_amazon_in_product_links(searxng_on, monkeypatch):
    results = [
        {"url": "https://www.amazon.in/boAt-Rockerz-450/dp/B07PR1CL3S/ref=x",
         "title": "boAt Rockerz 450 : Amazon.in: Electronics"},
        {"url": "https://www.amazon.in/dp/B07PR1CL3S", "title": "dup"},           # same ASIN
        {"url": "https://www.amazon.in/product-reviews/B0XXXXXXXX", "title": "reviews"},
        {"url": "https://www.amazon.com/dp/B0AAAAAAAA", "title": "US store"},
        {"url": "https://www.flipkart.com/x/p/itm123", "title": "flipkart"},
        {"url": "https://amazon.in/gp/product/B0BBBBBBBB", "title": "Noise Buds VS104"},
    ]
    monkeypatch.setattr(FS.requests, "get", lambda *a, **k: _searxng_response(results))
    assert FS.search_searxng("boat rockerz") == [
        ("boAt Rockerz 450", "B07PR1CL3S"),
        ("Noise Buds VS104", "B0BBBBBBBB"),
    ]


def test_searxng_error_returns_empty(searxng_on, monkeypatch):
    def boom(*a, **k):
        raise requests.ConnectionError("down")
    monkeypatch.setattr(FS.requests, "get", boom)
    assert FS.search_searxng("anything") == []


def test_falls_back_to_browser_search_when_searxng_finds_nothing(searxng_on, monkeypatch):
    monkeypatch.setattr(FS.requests, "get", lambda *a, **k: _searxng_response([]))
    monkeypatch.setattr("src.collect.amazon_in_opencli.search_amazon_in",
                        lambda q: [("JBL Go 3", "B08XYZ1234")])
    assert FS.search_candidates("jbl go 3") == [("JBL Go 3", "B08XYZ1234")]


def test_search_is_cached_and_empty_is_not(monkeypatch):
    calls = []

    def fake_search(q):
        calls.append(q)
        return [] if q == "nothing" else [("JBL Go 3", "B08XYZ1234")]

    monkeypatch.setattr("src.collect.amazon_in_opencli.search_amazon_in", fake_search)
    FS.search_candidates("JBL  Go 3")
    assert FS.search_candidates("jbl go 3") == [("JBL Go 3", "B08XYZ1234")]
    FS.search_candidates("nothing")
    FS.search_candidates("nothing")
    assert calls == ["JBL  Go 3", "nothing", "nothing"]


def test_only_available_previews_are_cached(monkeypatch):
    calls = []

    def fake_preview(url, title_fallback=None):
        calls.append(url)
        return {"available": url.endswith("ok"), "title": "t", "image_url": "i",
                "price": None, "source_url": url}

    monkeypatch.setattr("src.resolve.link_preview.fetch_preview", fake_preview)
    for _ in range(2):
        FS.cached_preview("https://www.amazon.in/dp/ok")
        FS.cached_preview("https://www.amazon.in/dp/busy")
    assert calls == ["https://www.amazon.in/dp/ok",
                     "https://www.amazon.in/dp/busy", "https://www.amazon.in/dp/busy"]


# --- candidate images and prices -------------------------------------------

_PAGE = """
<img id="landingImage" data-old-hires="https://m.media-amazon.com/images/I/61dqzNpSZXL._SL1200_.jpg">
<div id="corePriceDisplay_desktop_feature_div">
  <span class="a-offscreen"> </span><span class="a-price-whole">2,714<span class="a-price-decimal">.</span></span>
  <span class="a-offscreen">₹3,999</span>
</div>
"""


def test_parse_listing_takes_deal_price_not_mrp():
    assert FS.parse_listing_html(_PAGE) == {
        "image_url": "https://m.media-amazon.com/images/I/61dqzNpSZXL._SL1200_.jpg",
        "price": "₹2,714",
        "in_stock": True,
        "title": None,
    }


def test_parse_listing_without_price_or_image():
    assert FS.parse_listing_html("<html>nothing</html>") == {
        "image_url": None, "price": None, "in_stock": True, "title": None}


def test_parse_listing_reads_full_title():
    page = '<span id="productTitle" class="a-size-large">  Noise Buds VS104 (Jet Black) &amp; ENC  </span>'
    assert FS.parse_listing_html(page)["title"] == "Noise Buds VS104 (Jet Black) & ENC"


def test_out_of_stock_listing_has_no_price():
    page = _PAGE + '<div id="outOfStock">Currently unavailable.</div>'
    d = FS.parse_listing_html(page)
    assert d["price"] is None and d["in_stock"] is False and d["image_url"]


def test_listing_details_http_first_browser_only_for_failures(monkeypatch):
    http_calls, browser_calls = [], []

    def fake_http(asin):
        http_calls.append(asin)
        return {"image_url": "img-" + asin, "price": "₹1"} if asin != "B0FAILFAIL" else None

    def fake_preview(url, title_fallback=None):
        browser_calls.append(url)
        return {"available": True, "title": "t", "image_url": "browser-img",
                "price": "₹2", "source_url": url}

    monkeypatch.setattr(FS, "_fetch_listing_http", fake_http)
    monkeypatch.setattr("src.resolve.link_preview.fetch_preview", fake_preview)

    out = FS.listing_details(["B0OKOKOKOK", "B0FAILFAIL", "not-an-asin", "B0OKOKOKOK"])
    assert set(out) == {"B0OKOKOKOK", "B0FAILFAIL"}
    assert out["B0OKOKOKOK"] == {"image_url": "img-B0OKOKOKOK", "price": "₹1", "available": True}
    assert out["B0FAILFAIL"]["image_url"] == "browser-img"
    assert browser_calls == ["https://www.amazon.in/dp/B0FAILFAIL"]

    # Second call: HTTP result is cached, so nothing is fetched again.
    http_calls.clear()
    FS.listing_details(["B0OKOKOKOK"])
    assert http_calls == []
    assert FS.cached_listing("B0OKOKOKOK")["price"] == "₹1"


def test_details_endpoint(monkeypatch):
    from fastapi.testclient import TestClient
    from src.api.main import app

    monkeypatch.setattr(FS, "_fetch_listing_http",
                        lambda asin: {"image_url": "i", "price": "₹9"})
    body = TestClient(app).get("/api/resolve/details",
                               params={"asins": "b0okokokok, B0SECOND00"}).json()
    assert body["details"]["B0OKOKOKOK"]["price"] == "₹9"
    assert set(body["details"]) == {"B0OKOKOKOK", "B0SECOND00"}


def test_ab_test_image_path_is_recognised():
    page = ('<img data-old-hires="https://m.media-amazon.com/images/W/BW_MEDIAX_AVIF_1-T4/'
            'images/I/61zWFqX+krL._SX679_.jpg">')
    assert FS.parse_listing_html(page)["image_url"].endswith("61zWFqX+krL._SX679_.jpg")


def test_no_browser_fallback_returns_unavailable_immediately(monkeypatch):
    monkeypatch.setattr(FS, "_fetch_listing_http", lambda asin: None)

    def must_not_run(*a, **k):
        raise AssertionError("browser must not run without browser_fallback")
    monkeypatch.setattr("src.resolve.link_preview.fetch_preview", must_not_run)
    out = FS.listing_details(["B0FAILFAIL"], browser_fallback=False)
    assert out == {"B0FAILFAIL": {"image_url": None, "price": None, "in_stock": None,
                                  "available": False}}


# --- Amazon.in search page ---------------------------------------------------

_SEARCH_PAGE = """
<div data-asin="B09Y5MK1KB" data-index="1" data-component-type="s-search-result" class="s-result-item">
  <img class="s-image" src="https://m.media-amazon.com/images/I/51+e7yrgPpL._AC_UY218_.jpg">
  <h2 aria-label="Noise Buds VS104 (Snow White) &amp; Quad Mic" class="a-size-medium"><span>Noise Buds</span></h2>
  <span class="a-price-whole">899<span class="a-price-decimal">.</span></span>
</div>
<div data-asin="B0ADAD0000" data-index="2" data-component-type="s-search-result" class="AdHolder s-result-item">
  <img class="s-image" src="https://m.media-amazon.com/images/I/ad.jpg"><h2 aria-label="Sponsored thing"></h2>
</div>
<div data-asin="B0NOPRICE0" data-index="3" data-component-type="s-search-result" class="s-result-item">
  <img class="s-image" src="https://m.media-amazon.com/images/I/np.jpg">
  <h2><span>Out of stock earbuds</span></h2>
</div>
"""


def test_parse_search_page_reads_cards_and_skips_ads():
    cards = FS.parse_search_page(_SEARCH_PAGE)
    assert [c["asin"] for c in cards] == ["B09Y5MK1KB", "B0NOPRICE0"]
    assert cards[0] == {"asin": "B09Y5MK1KB", "title": "Noise Buds VS104 (Snow White) & Quad Mic",
                        "image_url": "https://m.media-amazon.com/images/I/51+e7yrgPpL._AC_UY218_.jpg",
                        "price": "₹899"}
    assert cards[1]["title"] == "Out of stock earbuds" and cards[1]["price"] is None


def test_search_page_is_tried_first_and_primes_the_listing_cache(monkeypatch):
    monkeypatch.setattr(FS, "AMAZON_HTTP_SEARCH", True)
    resp = MagicMock(status_code=200, text=_SEARCH_PAGE)
    monkeypatch.setattr(FS.requests, "get", lambda *a, **k: resp)
    monkeypatch.setattr("src.collect.amazon_in_opencli.search_amazon_in",
                        lambda q: (_ for _ in ()).throw(AssertionError("browser search ran")))
    hits = FS.search_candidates("noise buds vs104")
    assert hits[0] == ("Noise Buds VS104 (Snow White) & Quad Mic", "B09Y5MK1KB")
    assert FS.cached_listing("B09Y5MK1KB")["price"] == "₹899"
    assert FS.cached_listing("B0NOPRICE0") is None  # no price on the card: left for the details round


def test_irrelevant_searxng_hits_fall_through_to_the_browser_search(monkeypatch, tmp_path):
    """Live 2026-10-12: "oneplus 13s 5g" got one unrelated SearXNG hit in 2.8s
    and the browser search never ran."""
    from src.collect import amazon_in_opencli

    monkeypatch.setattr(FS, "SEARCH_CACHE_PATH", tmp_path / "s.jsonl")
    monkeypatch.setattr(FS, "AMAZON_HTTP_SEARCH", False)
    monkeypatch.setattr(FS, "search_searxng", lambda q: [("Totally Unrelated Kettle 1.5L", "B000000001")])
    browser = [("OnePlus 13s Snapdragon 8 Elite Smartphone", "B000000002")]
    monkeypatch.setattr(amazon_in_opencli, "search_amazon_in", lambda q: browser)
    assert FS.search_candidates("oneplus 13s") == browser

    # ...and when the browser finds nothing either, the web hits still answer.
    monkeypatch.setattr(FS, "SEARCH_CACHE_PATH", tmp_path / "s2.jsonl")
    monkeypatch.setattr(amazon_in_opencli, "search_amazon_in", lambda q: [])
    assert FS.search_candidates("oneplus 13s") == [("Totally Unrelated Kettle 1.5L", "B000000001")]
