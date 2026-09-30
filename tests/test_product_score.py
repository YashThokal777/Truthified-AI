"""
src/intelligence/product_score.py -- the EXPERIMENTAL "how good is it"
score beside the Trust Score -- and where it surfaces in the API.
"""

from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from src.intelligence import product_score as PS
from src.preprocess.schema import OpinionUnit

STRONG = {"trust_score": 80.0, "band": "Strong", "refused": False, "display_number": True}


def _u(source, label, rating=None, **kw):
    return OpinionUnit(text=f"{source} {label} {id(kw)}", source=source,
                       timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc), author_hash="a" * 64,
                       rating=rating, product_id="P", source_url="https://example.test/x",
                       sentiment_label=label, **kw)


def _mix(source, pos, neg, rating_pos=None, rating_neg=None):
    return ([_u(source, "positive", rating_pos) for _ in range(pos)]
            + [_u(source, "negative", rating_neg) for _ in range(neg)])


def _experts(*scores):
    items = [{"outlet": f"Outlet {i}", "value": s / 10, "best": 10.0, "score": s} for i, s in enumerate(scores)]
    return {"ratings": {"n": len(items), "mean": None, "items": items}}


class TestParts:
    def test_sentiment_weights_platforms_equally_and_ignores_neutral(self):
        units = _mix("amazon", 90, 10) + _mix("reddit", 5, 5) + [_u("reddit", "neutral") for _ in range(50)]
        part = PS.sentiment_part(units)
        amazon = 100 * (90 + 5) / (100 + 10)  # shrunk toward 50 with 10 pseudo-reviews
        reddit = 100 * (5 + 5) / (10 + 10)
        assert part["value"] == pytest.approx((amazon + reddit) / 2)
        assert part["n"] == 110

    def test_youtube_comments_and_transcripts_are_one_platform(self):
        part = PS.sentiment_part(_mix("youtube", 3, 0) + _mix("youtube_transcript", 3, 0))
        assert set(part["detail"]) == {"youtube"}

    def test_small_samples_are_pulled_to_the_middle(self):
        assert PS.sentiment_part(_mix("amazon", 3, 0))["value"] == pytest.approx(100 * 8 / 13)  # not 100

    def test_aspects_weighted_by_mentions(self):
        part = PS.aspects_part([{"score": 90, "n_units": 40}, {"score": 30, "n_units": 10},
                                {"score": None, "n_units": 5}])
        a = 100 * (0.9 * 40 + 5) / 50
        b = 100 * (0.3 * 10 + 5) / 20
        assert part["value"] == pytest.approx((a * 40 + b * 10) / 50)
        assert PS.aspects_part([]) is None

    def test_stars_trusted_amazon_only_and_need_five(self):
        assert PS.stars_part(_mix("amazon", 4, 0, rating_pos=5.0)) is None
        part = PS.stars_part(_mix("amazon", 10, 0, rating_pos=5.0) + _mix("reddit", 5, 0))
        assert part["n"] == 10
        assert part["value"] == pytest.approx(100 * ((5 * 10 + 3 * 10) / 20 - 1) / 4)

    def test_one_expert_rating_carries_a_third_of_the_weight(self):
        assert PS.experts_part(_experts(90))["weight_factor"] == pytest.approx(1 / 3)
        assert PS.experts_part(_experts(90, 80, 70, 60))["weight_factor"] == 1
        assert PS.experts_part(None) is None


class TestScore:
    def test_renormalises_over_what_is_available(self):
        units = _mix("amazon", 40, 10)
        only_sentiment = PS.compute_product_score(units, STRONG, [], None)
        assert only_sentiment["available"]
        assert only_sentiment["score"] == round(PS.sentiment_part(units)["value"])
        assert [c["key"] for c in only_sentiment["components"]] == ["sentiment"]
        assert only_sentiment["components"][0]["weight"] == 1.0
        assert set(only_sentiment["missing"]) == {"Expert ratings", "Feature scores", "Trusted star rating"}

    def test_all_parts(self):
        units = _mix("amazon", 40, 10, rating_pos=5.0, rating_neg=2.0) + _mix("reddit", 20, 20)
        ps = PS.compute_product_score(units, STRONG, [{"score": 70, "n_units": 30}], _experts(80, 90, 85))
        assert [c["key"] for c in ps["components"]] == ["experts", "sentiment", "aspects", "stars"]
        assert sum(c["weight"] for c in ps["components"]) == pytest.approx(1.0, abs=0.002)
        assert ps["n_expert_ratings"] == 3 and 0 <= ps["score"] <= 100
        assert ps["band"] == PS.band_for(ps["score"]) and ps["experimental"] is True

    def test_only_the_trusted_subset_counts(self):
        fakes = [_u("amazon", "positive", 5.0, fabrication_prob=0.99) for _ in range(200)]
        honest = _mix("amazon", 5, 15)
        with_fakes = PS.compute_product_score(honest + fakes, STRONG, [], None)
        assert with_fakes["score"] == PS.compute_product_score(honest, STRONG, [], None)["score"]

    def test_no_trust_score_means_no_product_score(self):
        refused = {"trust_score": None, "refused": True}
        assert PS.compute_product_score(_mix("amazon", 30, 0), refused, [], None)["available"] is False

    def test_no_directional_opinion_means_no_score(self):
        neutral = [_u("amazon", "neutral") for _ in range(30)]
        ps = PS.compute_product_score(neutral, STRONG, [{"score": 90, "n_units": 30}], _experts(90))
        assert ps["available"] is False and "clear positive or negative" in ps["reason"]

    @pytest.mark.parametrize("band,display,reliable", [
        ("Strong", True, True), ("Mixed", True, True),
        ("Low - treat with caution", True, False), ("Strong", False, False)])
    def test_reliability_follows_the_trust_score(self, band, display, reliable):
        result = {**STRONG, "band": band, "display_number": display}
        ps = PS.compute_product_score(_mix("amazon", 30, 5), result, [], None)
        assert ps["reliable"] is reliable
        assert (ps["reliability_note"] is None) is reliable

    def test_experts_and_buyers_disagreeing_is_flagged(self):
        units = _mix("amazon", 10, 40)  # buyers ~ unhappy
        ps = PS.compute_product_score(units, STRONG, [], _experts(90, 90, 90))
        assert ps["disagreement"]["text"].startswith("Experts rate it well above")
        agree = PS.compute_product_score(_mix("amazon", 45, 5), STRONG, [], _experts(85, 85, 85))
        assert agree["disagreement"] is None

    @pytest.mark.parametrize("score,band", [(80, "Excellent"), (79, "Good"), (65, "Good"), (64, "Average"),
                                            (50, "Average"), (49, "Below average"), (35, "Below average"),
                                            (34, "Poor"), (0, "Poor")])
    def test_bands(self, score, band):
        assert PS.band_for(score) == band


class TestApi:
    @pytest.fixture(scope="class")
    def client(self):
        from fastapi.testclient import TestClient

        from src.api.main import build_app
        return TestClient(build_app())

    def test_in_the_product_payload_and_session_list(self, client):
        r = client.get("/api/product/LIVE-ps-payload/assess-stream", params={"title": "Payload Test Earbuds"})
        assert r.status_code == 200
        recent = client.get("/api/session/recent").json()["products"]
        item = next(p for p in recent if p["product_id"] == "LIVE-ps-payload")
        assert set(item["product_score"]) == {"score", "band", "reliable", "method"}

    def test_endpoint_reports_expert_status(self, client):
        cached = {"available": True, "ratings": _experts(88)["ratings"], "articles": []}
        with patch("src.collect.expert_reviews.cached_expert_reviews", return_value=cached):
            body = client.get("/api/product/LIVE-ps-ep/product-score",
                              params={"title": "Endpoint Test Earbuds"}).json()
        assert body["available"] and body["expert_status"] == "ready"
        assert body["n_expert_ratings"] == 1
        body = client.get("/api/product/LIVE-ps-ep/product-score", params={"title": "Endpoint Test Earbuds"}).json()
        assert body["expert_status"] == "not_started"  # prefetch is off in tests


class TestPrefetch:
    def test_runs_once_and_research_reuses_it(self, monkeypatch):
        import threading

        from src.api import research

        calls, gate = [], threading.Event()

        def slow_lookup(title):
            calls.append(title)
            gate.wait(2)
            return {"available": True, "articles": [], "ratings": {"n": 0, "mean": None, "items": []}}

        monkeypatch.setattr(research, "PREFETCH_ENABLED", True)
        monkeypatch.setattr("src.collect.expert_reviews.collect_expert_reviews", slow_lookup)
        monkeypatch.setattr("src.collect.expert_reviews.cached_expert_reviews", lambda t: None)
        first = research.prefetch_experts("Prefetch Test Phone 7")
        second = research.prefetch_experts("Prefetch Test Phone 7")
        assert first is second and research.expert_status("Prefetch Test Phone 7") == "pending"
        gate.set()
        assert research.experts_for("Prefetch Test Phone 7")["available"] is True
        assert calls == ["Prefetch Test Phone 7"]

    def test_off_switch(self):
        from src.api import research

        assert research.PREFETCH_ENABLED is False
        assert research.prefetch_experts("Anything 1") is None
