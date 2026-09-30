"""
src/collect/wiki_facts.py against a fake Wikipedia/Wikidata API, shaped
like the real responses recorded on 2026-09-24 (iPhone 17 = Q136193312:
released 2025-09-19, follows iPhone 16, followed by iPhone 18).
"""


import pytest

from src.collect import wiki_facts as W


def _page(title, qid, index):
    return {"title": title, "index": index, "pageprops": {"wikibase_item": qid},
            "fullurl": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"}


def _time(t, precision=11):
    return {"time": t, "precision": precision}


def _claim(value, rank="normal"):
    return {"rank": rank, "mainsnak": {"datavalue": {"value": value}}}


SEARCH = {
    "iPhone 17": [_page("IPhone 17", "Q1", 1), _page("IPhone 17 Pro", "Q2", 2), _page("IPhone Air", "Q3", 3)],
    "Samsung Galaxy S25 Ultra": [_page("Samsung Galaxy S25", "Q10", 1), _page("Galaxy AI", "Q11", 2)],
    "boAt Airdopes 141": [_page("BoAt Lifestyle", "Q20", 1)],
}
ENTITIES = {
    "Q1": {"labels": {"en": {"value": "iPhone 17"}}, "descriptions": {"en": {"value": "19th generation of the iPhone"}},
           "claims": {"P577": [_claim(_time("+2025-09-19T00:00:00Z"))],
                      "P178": [_claim({"id": "Q312"})], "P176": [_claim({"id": "Q999"})],
                      "P155": [_claim({"id": "Q16"})], "P156": [_claim({"id": "Q18"})]}},
    "Q10": {"labels": {"en": {"value": "Samsung Galaxy S25 series"}}, "descriptions": {},
            "claims": {"P571": [_claim(_time("+2025-01-00T00:00:00Z", precision=10))]}},
    "Q312": {"labels": {"en": {"value": "Apple Inc."}}, "claims": {}},
    "Q16": {"labels": {"en": {"value": "iPhone 16"}}, "claims": {"P577": [_claim(_time("+2024-09-20T00:00:00Z"))]}},
    "Q18": {"labels": {"en": {"value": "iPhone 18"}}, "claims": {}},
}


def fake_api(url, params):
    if url == W.WIKI_API:
        hits = next((v for k, v in SEARCH.items() if k.lower() in params["gsrsearch"].lower()), [])
        return {"query": {"pages": {str(i): p for i, p in enumerate(hits)}}} if hits else {"batchcomplete": ""}
    ids = params["ids"].split("|")
    return {"entities": {i: ENTITIES.get(i, {"missing": ""}) for i in ids}}


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(W, "CACHE_PATH", tmp_path / "wiki.jsonl")


@pytest.fixture
def api(monkeypatch):
    calls = []
    monkeypatch.setattr(W, "http_json", lambda url, params: calls.append(url) or fake_api(url, params))
    return calls


class TestLookup:
    def test_exact_page_and_its_facts(self, api):
        d = W.product_facts("Apple iPhone 17 (256 GB) - Black")
        assert d["available"] and not d["series_page"]
        assert (d["name"], d["released"], d["released_precision"], d["maker"]) == (
            "iPhone 17", "2025-09-19", 11, "Apple Inc.")  # developer (P178) over manufacturer (P176)
        assert d["predecessor"] == {"name": "iPhone 16", "qid": "Q16", "released": "2024-09-20"}
        assert d["successor"] == {"name": "iPhone 18", "qid": "Q18", "released": None, "is_out": False}
        assert d["wikipedia_url"].endswith("/IPhone_17")
        assert len(api) == 3  # search+page props, entity, related labels

    def test_series_page_for_a_tier_and_inception_fallback(self, api):
        d = W.product_facts("Samsung Galaxy S25 Ultra 5G (12GB, 256GB)")
        assert d["available"] and d["series_page"] is True
        assert d["released"] == "2025-01" and d["released_precision"] == 10

    def test_another_product_s_page_is_never_used(self, api):
        d = W.product_facts("boAt Airdopes 141 TWS Earbuds")
        assert d == {"available": False, "reason": "No Wikipedia page for this product."}

    def test_cached(self, api):
        W.product_facts("Apple iPhone 17 (256 GB) - Black")
        n = len(api)
        W.product_facts("Apple iPhone 17 (256 GB) - Black")
        assert len(api) == n

    def test_never_raises(self, monkeypatch):
        def boom(*a, **k):
            raise ValueError("bad json")
        monkeypatch.setattr(W, "http_json", boom)
        d = W.product_facts("Some Phone 12 Explodes")
        assert d["available"] is False and "ValueError" in d["reason"]

    def test_network_off_in_tests(self):
        assert W.http_json(W.WIKI_API, {}) is None  # conftest


@pytest.mark.parametrize("when,expected", [("2020", True), ("2020-05", True), ("2020-05-01", True),
                                           ("2999", False), (None, False), ("", False)])
def test_released_by(when, expected):
    assert W._released_by(when) is expected


def test_date_precision():
    assert W._date(_time("+2025-09-19T00:00:00Z", 11)) == ("2025-09-19", 11)
    assert W._date(_time("+2025-09-00T00:00:00Z", 10)) == ("2025-09", 10)
    assert W._date(_time("+2025-00-00T00:00:00Z", 9)) == ("2025", 9)
    assert W._date(_time("+2000-00-00T00:00:00Z", 7)) is None  # a century is no release date


def test_endpoint(monkeypatch):
    from fastapi.testclient import TestClient

    from src.api.main import build_app

    monkeypatch.setattr(W, "http_json", fake_api)
    body = TestClient(build_app()).get("/api/product/LIVE-facts/facts",
                                       params={"title": "Apple iPhone 17 (128 GB)"}).json()
    assert body["available"] and body["released"] == "2025-09-19"
