"""
Tests for the labeled AI-generated spec/compatibility fallback
(src/intelligence/product_specs.py).

Everything runs offline: src.intelligence.product_specs.{api_key,
generate_json} (re-exported from src/intelligence/gemini.py) are always
mocked, so this never makes a real API call regardless of whether a real
GEMINI_API_KEY happens to be set in the environment running the suite --
same discipline tests/test_llm_summary.py already applies to the other
Gemini-backed feature.
"""

from unittest.mock import patch

from src.intelligence import product_specs as S


class TestNoApiKey:
    def test_missing_key_degrades_without_calling_gemini(self):
        with patch("src.intelligence.product_specs.any_api_key", return_value=None), \
             patch("src.intelligence.product_specs.generate_json") as mock_gen:
            result = S.generate_spec_answer("Logitech G502 Hero", "Logitech",
                                            "is this compatible with a MacBook?")
        mock_gen.assert_not_called()
        assert result == {"available": False,
                          "reason": "No AI provider key is configured (GEMINI_API_KEY, GROQ_API_KEY, ANTHROPIC_API_KEY or OPENAI_API_KEY).",
                          "answer": None, "confidence": None, "model": None}


class TestGenerateSpecAnswer:
    def test_well_formed_response_parses_into_the_expected_shape(self):
        payload = {"answer": "It uses a USB-A receiver and Bluetooth, both "
                             "supported by macOS -- confirm the exact "
                             "connection your Mac model has before buying.",
                   "confidence": "medium"}
        with patch("src.intelligence.product_specs.any_api_key", return_value="fake-key"), \
             patch("src.intelligence.product_specs.generate_json", return_value=payload):
            result = S.generate_spec_answer("Logitech G502 Hero", "Logitech",
                                            "is this compatible with a MacBook?")
        assert result["available"] is True
        assert result["reason"] is None
        assert result["answer"] == payload["answer"]
        assert result["confidence"] == "medium"
        assert result["model"] == S.MODEL_NAME

    def test_missing_confidence_defaults_to_low_not_high(self):
        """Absence of a signal is never read as the favourable case -- the
        same rule this project applies to fabrication_prob/irrelevance_prob
        being None rather than assumed clean."""
        payload = {"answer": "Some hedged answer."}
        with patch("src.intelligence.product_specs.any_api_key", return_value="fake-key"), \
             patch("src.intelligence.product_specs.generate_json", return_value=payload):
            result = S.generate_spec_answer("Some Product", None, "some question")
        assert result["confidence"] == "low"

    def test_garbage_confidence_value_defaults_to_low(self):
        payload = {"answer": "Some hedged answer.", "confidence": "very sure!!"}
        with patch("src.intelligence.product_specs.any_api_key", return_value="fake-key"), \
             patch("src.intelligence.product_specs.generate_json", return_value=payload):
            result = S.generate_spec_answer("Some Product", None, "some question")
        assert result["confidence"] == "low"

    def test_empty_answer_is_unavailable_not_a_blank_success(self):
        payload = {"answer": "", "confidence": "high"}
        with patch("src.intelligence.product_specs.any_api_key", return_value="fake-key"), \
             patch("src.intelligence.product_specs.generate_json", return_value=payload):
            result = S.generate_spec_answer("Some Product", None, "some question")
        assert result["available"] is False
        assert result["answer"] in (None, "")

    def test_model_or_network_failure_degrades_gracefully(self):
        """The one contract that matters most: a broken model call must cost
        one missing fallback, never break the /ask endpoint."""
        with patch("src.intelligence.product_specs.any_api_key", return_value="fake-key"), \
             patch("src.intelligence.product_specs.generate_json",
                   side_effect=RuntimeError("connection reset")):
            result = S.generate_spec_answer("Some Product", None, "some question")
        assert result["available"] is False
        assert "RuntimeError" in result["reason"]
        assert result["answer"] is None

    def test_malformed_json_from_the_model_degrades_gracefully(self):
        with patch("src.intelligence.product_specs.any_api_key", return_value="fake-key"), \
             patch("src.intelligence.product_specs.generate_json",
                   side_effect=ValueError("Expecting value: line 1 column 1")):
            result = S.generate_spec_answer("Some Product", None, "some question")
        assert result["available"] is False
        assert result["answer"] is None


class TestBuildPrompt:
    def test_includes_brand_when_given(self):
        prompt = S._build_prompt("Logitech G502 Hero", "Logitech", "question here")
        assert "Logitech" in prompt
        assert "question here" in prompt

    def test_omits_brand_line_when_none(self):
        prompt = S._build_prompt("Some Product", None, "question here")
        assert "Brand:" not in prompt
