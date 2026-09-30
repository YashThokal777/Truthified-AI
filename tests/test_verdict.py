"""src/intelligence/verdict.py: claims, fact-check, validated scoring, average."""

from datetime import datetime, timezone

import pytest

from src.intelligence import verdict as V
from src.preprocess.schema import OpinionUnit

LAPTOP = "Galaxy Book4 (Gray, 16GB RAM, 512GB SSD) 15.6 inch Laptop"
RESULT = {"trust_score": 70, "band": "Reasonably trustworthy", "display_number": True}


def _unit(text, label, source="amazon", i=0, aspects=None):
    u = OpinionUnit(text=text, source=source, timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
                    author_hash=f"a{i}", rating=4.0, product_id="P", sentiment_label=label,
                    source_url=f"https://example.com/{i}")
    u.aspect_polarities = aspects
    return u


def _neutral_sentiment(texts):
    return [{"label": "neutral"} for _ in texts]


@pytest.fixture(autouse=True)
def _everything_credible(monkeypatch):
    from src.trust import factors as F
    monkeypatch.setattr(F, "credible_subset", lambda units: list(units))
    V._MEM.clear()


EXPERTS = {"articles": [
    {"outlet": "TechA", "url": "https://a.example/review",
     "pros": ["The display is bright and sharp for the price."],
     "cons": ["Battery life falls short of a full workday."], "quotes": []},
    {"outlet": "TechB", "url": "https://b.example/review",
     "pros": ["A vivid screen with good colour."],
     "cons": ["The battery drains quickly under load."], "quotes": []},
    {"outlet": "TechC", "url": "https://c.example/review",
     "pros": ["Performance is snappy for office work and browsing."], "cons": [], "quotes": []},
]}


def test_fact_check_keeps_only_claims_two_sources_agree_on():
    claims = V.collect_claims(LAPTOP, [], EXPERTS, None, sentiment=_neutral_sentiment)
    kept, stats = V.fact_check(claims)
    texts = {c["text"] for c in kept}
    # display pos: TechA + TechB -> kept; battery neg: TechA + TechB -> kept
    assert "The display is bright and sharp for the price." in texts
    assert "The battery drains quickly under load." in texts
    # performance pos: only TechC -> killed
    assert not any("snappy" in t for t in texts)
    assert stats["tested"] == 5 and stats["killed"] == 1 and stats["kept"] == 4


def test_buyer_pool_is_one_source_and_needs_enough_mentions():
    units = [_unit("The display is gorgeous and bright, love the screen here.", "positive", i=i,
                   aspects={"display": "positive"}) for i in range(6)]
    claims = V.collect_claims(LAPTOP, units, None, None, sentiment=_neutral_sentiment)
    buyers = [c for c in claims if c["kind"] == "buyers"]
    assert buyers[0]["text"].startswith("100% of 6 trusted buyer reviews that mention display")
    kept, _ = V.fact_check(claims)
    assert kept == []  # the buyer pool alone is one source, never enough


def _fake_llm(system, prompt):
    import json
    cats = json.loads(prompt)["categories"]
    return {
        "categories": [{"name": c["name"], "score": 80 if c["name"] == "Display" else 50,
                        "reason": "Reviewers agree — it is bright.", "claim_ids": [c["claims"][0]["id"]]}
                       for c in cats] + [{"name": "Invented", "score": 99, "reason": "x", "claim_ids": ["e1"]}],
        "verdict": "Bright screen, weak battery.",
        "found": [{"text": "Bright display.", "claim_ids": [cats[0]["claims"][0]["id"]]},
                  {"text": "Made up.", "claim_ids": ["zz9"]}],
        "watch_out": [{"text": "Battery is short.", "claim_ids": [cats[1]["claims"][0]["id"]]}],
    }


def test_build_verdict_averages_validated_sub_scores():
    v = V.build_verdict(LAPTOP, [], RESULT, EXPERTS, None, generate=_fake_llm, sentiment=_neutral_sentiment)
    assert v["available"] and v["method"] == "verdict"
    assert [c["name"] for c in v["categories"]] == ["Display", "Battery Life"]  # fixed order, invented dropped
    assert v["score"] == 65  # (80 + 50) / 2
    assert v["band"] == "Good"
    assert "—" not in v["categories"][0]["reason"]
    assert [f["text"] for f in v["found"]] == ["Bright display."]  # unknown id dropped
    assert v["watch_out"][0]["text"] == "Battery is short."
    assert v["pipeline"]["killed"] == 1


def test_too_little_evidence_gives_no_verdict_and_no_llm_call():
    def must_not_call(*a):
        raise AssertionError("LLM called with too little evidence")
    v = V.build_verdict(LAPTOP, [], RESULT, None, None, generate=must_not_call, sentiment=_neutral_sentiment)
    assert v["available"] is False


def test_refused_trust_means_no_verdict():
    v = V.build_verdict(LAPTOP, [], {"refused": True}, EXPERTS, None, generate=_fake_llm)
    assert v["available"] is False


def test_llm_failure_is_reported_not_raised():
    def boom(*a):
        raise RuntimeError("Every AI provider failed")
    v = V.build_verdict(LAPTOP, [], RESULT, EXPERTS, None, generate=boom, sentiment=_neutral_sentiment)
    assert v["available"] is False and "Every AI provider failed" in v["reason"]


def test_spec_rows_are_kept_as_facts():
    specs = {"available": True, "source": "amazon_live",
             "groups": [{"items": [{"label": "Screen Resolution", "value": "1920 x 1080"},
                                   {"label": "Colour", "value": "Gray"}]}]}
    claims = V.collect_claims(LAPTOP, [], None, specs, sentiment=_neutral_sentiment)
    kept, stats = V.fact_check(claims)
    assert [c["text"] for c in kept] == ["Screen Resolution: 1920 x 1080"]
    assert stats["spec_rows"] == 1 and stats["tested"] == 0


def test_ai_generated_spec_sheet_is_ignored():
    specs = {"available": True, "source": "ai_generated_unverified",
             "groups": [{"items": [{"label": "Screen Resolution", "value": "1920 x 1080"}]}]}
    assert V.collect_claims(LAPTOP, [], None, specs, sentiment=_neutral_sentiment) == []


def test_buyer_stance_is_aspect_level_not_review_mood():
    """Regression, live 2026-09-26: happy reviews that complain about the
    battery must count AGAINST battery, not for it."""
    units = [_unit("Love these overall, sound is great, but the battery dies in two hours.", "positive",
                   i=i, aspects={"battery": "negative", "sound": "positive"}) for i in range(6)]
    claims = V.collect_claims("Noise Buds VS104 Truly Wireless Earbuds", units, None, None,
                              sentiment=_neutral_sentiment)
    agg = {c["category"]: c for c in claims if c["kind"] == "buyers" and "%" in c["text"]}
    assert agg["Battery Life"]["stance"] == "neg" and agg["Battery Life"]["text"].startswith("0% of 6")
    assert agg["Sound Quality"]["stance"] == "pos"


def test_unpunctuated_transcript_is_windowed():
    text = " ".join(["the battery easily lasts two full days of use"] * 12)  # no full stops
    parts = V._sentences(text)
    assert len(parts) >= 3 and all(25 <= len(p) <= 260 for p in parts)


def test_claim_ids_echoed_into_prose_are_removed():
    assert V._clean_text("Experts praise the battery. (e1, e2, e11)", 200) == "Experts praise the battery."
    assert V._clean_text("Great mic [b19] setup", 200) == "Great mic setup"
    assert V._clean_text("Runs (for 10 hours) fine", 200) == "Runs (for 10 hours) fine"
