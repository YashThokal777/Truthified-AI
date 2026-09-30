"""src/intelligence/good_for.py: every line must cite real evidence."""

from src.intelligence import good_for as G
from tests.conftest import fake_units

SCORED = {"trust_score": 70.0, "band": "Strong", "refused": False}


def _units():
    units = fake_units("amazon", 12)
    units[0].text = "Took it to a party on the terrace and it was loud enough for everyone"
    units[1].text = "Perfect size for my hostel room, fits on the study table"
    units[2].text = "Bass is weak, not for people who love heavy bass tracks"
    units[3].text = "Wanted more bass, it sounds thin at high volume"
    return units


def test_lines_without_enough_real_citations_are_dropped():
    raw = {"good_for": [
               {"use": "Parties", "why": "Loud on a terrace.", "cites": ["Q1", "S1"]},
               {"use": "Gym", "why": "Invented.", "cites": ["Q99", "S1"]},        # Q99 doesn't exist
               {"use": "Pool side", "why": "Spec only.", "cites": ["S1", "S2"]}],  # no review
           "not_ideal_for": [
               {"use": "Bass lovers", "why": "Thin bass.", "cites": ["Q3", "Q4"]},
               {"use": "Audiophiles", "why": "One review.", "cites": ["Q3", "S1"]}]}
    quotes = [{"id": f"Q{i}", "text": f"q{i}", "source": "amazon", "sentiment": None, "url": None} for i in range(1, 5)]
    specs = [{"id": "S1", "text": "Output: 10W"}, {"id": "S2", "text": "IPX5"}]
    out = G.validate(raw, quotes, specs)
    assert [x["use"] for x in out["good_for"]] == ["Parties"]
    assert [x["use"] for x in out["not_ideal_for"]] == ["Bass lovers"]
    assert out["good_for"][0]["evidence"][1]["kind"] == "spec"


def test_use_case_reviews_are_offered_first():
    quotes = G.select_quotes(_units())
    assert quotes[0]["text"].startswith("Took it to a party")


def test_model_output_is_validated_end_to_end():
    def fake_llm(system, prompt):
        assert "[Q1]" in prompt
        return {"good_for": [{"use": "Small rooms", "why": "Fits a hostel desk.", "cites": ["Q1", "Q2"]}],
                "not_ideal_for": [{"use": "Bass lovers", "why": "Thin bass.", "cites": ["Q3", "Q4"]}]}

    out = G.good_for("P-gf", "boAt Stone 350", _units(), SCORED, [], generate=fake_llm)
    assert out["available"] and out["method"] == "ai"
    assert out["good_for"][0]["use"] == "Small rooms"


def test_falls_back_to_rules_without_a_model(monkeypatch):
    monkeypatch.setattr("src.intelligence.gemini.any_api_key", lambda: None)
    aspects = [{"aspect": "bass", "label": "Bass", "score": 30, "n_units": 8}]
    out = G.good_for("P-gf2", "boAt Stone 350", _units(), SCORED, aspects)
    assert out["method"] == "rules"
    assert out["not_ideal_for"][0]["use"] == "If bass matters most"


def test_refused_product_says_nothing():
    out = G.good_for("P-gf3", "x", _units(), {"refused": True, "trust_score": None}, [])
    assert out["available"] is False
