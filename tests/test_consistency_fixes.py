"""
Regression tests for the 2026-09-27 consistency pass: places where two
parts of the system had drifted apart (the streaming vs. plain assessment
paths, the Product Score's rubric vs. its band labels, the LLM fallback
chain vs. the features gating on Gemini's key alone, and a process-wide
cache presented as "your session").
"""

import time
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.api import services
from src.api.main import build_app
from tests.conftest import fake_units


def _client():
    return TestClient(build_app(frontend_dist=None))


class TestStreamCollectsTranscripts:
    def test_stream_runs_the_same_transcript_step_as_the_plain_path(self):
        import demo as D

        creator = fake_units("youtube_transcript", 3, product_id="LIVE-tx")
        with patch.object(D, "collect_transcript_units", return_value=creator) as tx:
            body = _client().get("/api/product/LIVE-tx/assess-stream",
                                 params={"title": "Transcript Test Earbuds"}).text
        tx.assert_called_once()
        assert '"stage": "transcripts"' in body
        units, _ = services._cache_get("LIVE-tx", "Transcript Test Earbuds")
        assert sum(u.source == "youtube_transcript" for u in units) == 3


class TestSessionScoping:
    def test_one_browser_never_sees_another_browsers_products(self):
        a, b = _client(), _client()
        a.get("/api/product/LIVE-sess-a", params={"title": "Session A Earbuds"})
        ids_a = [p["product_id"] for p in a.get("/api/session/recent").json()["products"]]
        ids_b = [p["product_id"] for p in b.get("/api/session/recent").json()["products"]]
        assert "LIVE-sess-a" in ids_a
        assert "LIVE-sess-a" not in ids_b

    def test_recent_carries_the_picked_asin(self):
        c = _client()
        c.get("/api/product/LIVE-sess-asin",
              params={"title": "Asin Test Earbuds", "asin": "B0TESTASIN"})
        item = next(p for p in c.get("/api/session/recent").json()["products"]
                    if p["product_id"] == "LIVE-sess-asin")
        assert item["asin"] == "B0TESTASIN"


class TestPickedAsinSurvivesRecollection:
    def test_assess_reuses_the_asin_the_stream_was_given(self):
        seen = {}

        def amazon(product_id, title, brand, asin=None):
            seen["asin"] = asin
            return fake_units("amazon")

        services._PICKED_ASIN[("LIVE-asin-re", "Asin Recollect Earbuds")] = "B0PICKED01"
        with patch("src.collect.amazon_in_live.ensure_amazon_in_collected", amazon):
            services._assess("LIVE-asin-re", "Asin Recollect Earbuds")
        assert seen["asin"] == "B0PICKED01"


class TestLlmGate:
    def test_a_groq_only_setup_still_gets_an_ai_summary(self):
        from src.intelligence import gemini, llm_summary

        def gemini_down(s, u):
            raise RuntimeError("GEMINI_API_KEY is not configured.")

        def groq(s, u):
            return {"summary": "ok", "pros": [], "cons": []}

        with patch.object(gemini, "_groq_api_key", lambda: "groq-key"), \
             patch.object(gemini, "_PROVIDERS", (("Gemini", gemini_down), ("Groq", groq))):
            out = llm_summary.generate_summary("Strong", "b", {}, [], ["q"])
        assert out["available"] is True
        assert out["model"] == gemini.GROQ_MODEL

    def test_no_key_at_all_is_reported_once_as_unavailable(self):
        c = _client()
        c.get("/api/product/LIVE-nokey", params={"title": "No Key Earbuds"})
        with patch("src.api.research.expert_status", return_value="ready"):
            body = c.get("/api/product/LIVE-nokey/product-score",
                         params={"title": "No Key Earbuds"}).json()
        assert body["verdict_status"] == "unavailable"


class TestProductScoreBands:
    def test_verdict_band_follows_the_rubric_it_was_scored_against(self):
        from src.intelligence import verdict as V

        assert V.band_for(62) == "Good"  # rubric: 60-74 good
        assert V.band_for(50) == "Mediocre"
        assert V.band_for(44) == "Poor"
        assert V.LEVELS == {"good": 60, "weak": 45}

    def test_formula_keeps_its_locked_bands_and_says_so(self):
        from src.intelligence import product_score as P

        assert P.band_for(62) == "Average"
        assert P.LEVELS == {"good": 65, "weak": 50}


class TestSessionRankSameMethodOnly:
    def test_a_formula_score_is_never_ranked_against_verdicts(self):
        from src.api import product_profile as PP

        now = time.monotonic()
        for pid, title in [("P1", "Apple iPhone 17"), ("P2", "Samsung Galaxy S25 5G")]:
            services._ASSESS_CACHE[(pid, title)] = (now, fake_units("reddit", 20, product_id=pid),
                                                    {"trust_score": 70.0, "band": "Strong",
                                                     "refused": False, "display_number": True})

        def fake_score(units, result, aspects, title):
            if title == "Apple iPhone 17":
                return {"available": True, "reliable": True, "score": 70, "method": "verdict"}
            return {"available": True, "reliable": True, "score": 90, "method": "formula"}

        with patch("src.api.services._product_score", fake_score):
            assert PP.session_rank("P1", "Apple iPhone 17") is None


class TestAspectCaveatFollowsTheModelThatRan:
    def test_baseline_fallback_shows_the_baseline_figures(self):
        from src.intelligence import absa

        with patch.dict(absa._ACTIVE, {"model": "baseline"}):
            assert "0.784" in services._aspect_caveat()
        with patch.dict(absa._ACTIVE, {"model": "deberta"}):
            assert "0.818" in services._aspect_caveat()


class TestValidationEndpoint:
    def test_standalone_methodology_page_gets_the_same_validation(self):
        assert _client().get("/api/validation").json() == services.VALIDATION
