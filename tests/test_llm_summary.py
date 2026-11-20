"""
Tests for the AI review summary cache (src/intelligence/llm_summary.py).

Everything runs offline: src.intelligence.llm_summary.{api_key,generate_json}
(re-exported from src/intelligence/gemini.py) are always mocked, so this
never makes a real API call regardless of whether a real GEMINI_API_KEY
happens to be set in the environment running the suite.
"""

from unittest.mock import MagicMock, patch

import pytest

from src.intelligence import llm_summary as S


class TestNoApiKey:
    def test_missing_key_degrades_without_calling_gemini(self):
        with patch("src.intelligence.llm_summary.any_api_key", return_value=None), \
             patch("src.intelligence.llm_summary.generate_json") as mock_gen:
            result = S.generate_summary("Mixed", "real concerns", {}, [], [])
        mock_gen.assert_not_called()
        assert result == {
            "available": False,
            "reason": "No AI provider key is configured (GEMINI_API_KEY, GROQ_API_KEY, ANTHROPIC_API_KEY or OPENAI_API_KEY).",
            "summary": None, "pros": [], "cons": [], "model": None,
        }


class TestGenerateSummary:
    def test_well_formed_response_parses_into_the_expected_shape(self):
        payload = {"summary": "Reviewers mostly liked the sound.",
                   "pros": ["Sound quality", "Battery life"],
                   "cons": ["Connectivity drops"]}
        with patch("src.intelligence.llm_summary.any_api_key", return_value="fake-key"), \
             patch("src.intelligence.llm_summary.generate_json", return_value=payload):
            result = S.generate_summary("Mixed", "real concerns", {"positive": 0.6}, [], [])
        assert result["available"] is True
        assert result["reason"] is None
        assert result["summary"] == "Reviewers mostly liked the sound."
        assert result["pros"] == ["Sound quality", "Battery life"]
        assert result["cons"] == ["Connectivity drops"]
        assert result["model"] == S.MODEL_NAME

    def test_model_or_network_failure_degrades_gracefully(self):
        """The one contract that matters most: a broken model call must cost
        one missing card, never a 500 on the whole dashboard."""
        with patch("src.intelligence.llm_summary.any_api_key", return_value="fake-key"), \
             patch("src.intelligence.llm_summary.generate_json",
                   side_effect=RuntimeError("connection reset")):
            result = S.generate_summary("Mixed", "real concerns", {}, [], [])
        assert result["available"] is False
        assert "RuntimeError" in result["reason"]
        assert result["summary"] is None

    def test_malformed_json_from_the_model_degrades_gracefully(self):
        with patch("src.intelligence.llm_summary.any_api_key", return_value="fake-key"), \
             patch("src.intelligence.llm_summary.generate_json",
                   side_effect=ValueError("Expecting value: line 1 column 1")):
            result = S.generate_summary("Mixed", "real concerns", {}, [], [])
        assert result["available"] is False
        assert result["summary"] is None


class TestPoolCrossPlatform:
    def test_averages_distributions_across_sources(self):
        aspect = {"distributions": {
            "amazon": {"positive": 0.8, "neutral": 0.1, "negative": 0.1},
            "youtube": {"positive": 0.4, "neutral": 0.3, "negative": 0.3},
        }}
        pooled = S._pool_cross_platform(aspect)
        assert pooled == pytest.approx({"positive": 0.6, "neutral": 0.2, "negative": 0.2})

    def test_no_distributions_returns_none(self):
        assert S._pool_cross_platform({}) is None


class TestGetOrGenerateSummary:
    def test_cache_hit_never_calls_generate_summary(self):
        cached = MagicMock()
        cached.n_credible_at_generation = 42
        cached.summary = "cached summary"
        cached.pros = ["a"]
        cached.cons = ["b"]
        cached.model = S.MODEL_NAME
        cached.generated_at = None
        session = MagicMock()
        session.get.return_value = cached

        with patch.object(S, "generate_summary") as mock_gen:
            result = S.get_or_generate_summary(
                session, "P1", 42, "Mixed", "real concerns", {}, [], [])

        mock_gen.assert_not_called()
        assert result["cached"] is True
        assert result["summary"] == "cached summary"
        assert result["pros"] == ["a"]

    def test_stale_cache_regenerates_and_upserts(self):
        """n_credible changed since the cached row was generated -- the
        evidence base moved, so the cache must not be trusted as-is."""
        cached = MagicMock()
        cached.n_credible_at_generation = 10  # stale: caller now has 42
        session = MagicMock()
        session.get.return_value = cached

        fresh = {"available": True, "reason": None, "summary": "new summary",
                  "pros": [], "cons": [], "model": S.MODEL_NAME}
        with patch.object(S, "generate_summary", return_value=fresh) as mock_gen, \
             patch.object(S, "_upsert") as mock_upsert:
            result = S.get_or_generate_summary(
                session, "P1", 42, "Mixed", "real concerns", {}, [], [])

        mock_gen.assert_called_once()
        mock_upsert.assert_called_once_with(session, "P1", fresh, 42)
        assert result["cached"] is False
        assert result["summary"] == "new summary"

    def test_no_cache_row_at_all_regenerates(self):
        session = MagicMock()
        session.get.return_value = None
        fresh = {"available": True, "reason": None, "summary": "first summary",
                  "pros": [], "cons": [], "model": S.MODEL_NAME}
        with patch.object(S, "generate_summary", return_value=fresh), \
             patch.object(S, "_upsert") as mock_upsert:
            result = S.get_or_generate_summary(
                session, "P1", 5, "Mixed", "real concerns", {}, [], [])
        mock_upsert.assert_called_once()
        assert result["summary"] == "first summary"

    def test_failed_generation_is_not_upserted(self):
        """Nothing worth caching came back -- don't write a permanent 'no
        summary' row that would then look identical to a real cache hit."""
        session = MagicMock()
        session.get.return_value = None
        failed = {"available": False, "reason": "boom",
                  "summary": None, "pros": [], "cons": [], "model": None}
        with patch.object(S, "generate_summary", return_value=failed), \
             patch.object(S, "_upsert") as mock_upsert:
            result = S.get_or_generate_summary(
                session, "P1", 5, "Mixed", "real concerns", {}, [], [])
        mock_upsert.assert_not_called()
        assert result["available"] is False
