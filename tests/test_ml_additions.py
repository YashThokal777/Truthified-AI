"""
The 2026-09-26 ML additions, with small fake models so nothing heavy loads:
semantic retrieval, topic discovery, language routing, Isolation Forest
anomalies, sarcasm flags, similar products, the local summary fallback, the
insights endpoint and E25's lock and fold pairing.
"""

import math
import zlib
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from src.preprocess.schema import OpinionUnit

# ---------------------------------------------------------------- fakes
CONCEPTS = {
    "battery": ("battery", "backup", "charge", "charging", "dies", "drain", "hours"),
    "sound": ("sound", "bass", "audio", "music", "treble"),
    "anc": ("anc", "noise", "cancelling", "cancellation", "outside", "blocks"),
    "fit": ("fit", "ears", "falls", "comfortable", "wear"),
    # topic-discovery tests (kitchen appliance, chatter, product name)
    "fries": ("fries", "crisp", "golden", "soggy"),
    "clean": ("basket", "clean"),
    "controls": ("touch", "controls", "digital"),
    "cooking": ("cooking", "results"),
    "chatter": ("thanks", "review", "sir"),
    "name": ("philips", "fryer", "na231"),
}


def fake_embed(texts, role="passage"):
    """Concept-count vectors: texts about the same concept are identical in
    direction, different concepts are orthogonal. A tiny per-text jitter
    keeps HDBSCAN from seeing exact duplicates."""
    out = []
    keys = list(CONCEPTS)
    for t in texts:
        words = t.lower().split()
        v = [float(sum(any(w.startswith(k) for k in CONCEPTS[c]) for w in words)) for c in keys]
        v.append(0.01 * (zlib.crc32(t.encode()) % 7) / 7)
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        out.append([x / n for x in v])
    return out


def unit(text, source="amazon", i=0, **kw):
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    kw.setdefault("rating", 4.0)
    return OpinionUnit(text=text, source=source, timestamp=kw.pop("ts", base + timedelta(days=i)),
                       author_hash=f"a{i:05d}".ljust(64, "0"), product_id="P",
                       source_url=f"https://example.test/{source}/{i}", **kw)


# ---------------------------------------------------- semantic retrieval
class TestSemanticRetrieval:
    def test_paraphrase_found_when_no_word_overlaps(self):
        from src.rag.retrieve import retrieve

        units = [unit("dies by evening, needs a charge twice a day", i=0),
                 unit("bass is punchy and the treble is clear", i=1)]
        got = retrieve(units, "how long does the backup last", embed=fake_embed)
        assert not got["abstained"]
        assert got["passages"][0]["text"].startswith("dies by evening")
        assert got["passages"][0]["match"] == "semantic"
        assert all("bass" not in p["text"] for p in got["passages"])

    def test_excluded_unit_is_never_a_semantic_match(self):
        from src.rag.retrieve import retrieve

        fake = unit("the battery drains in two hours", i=0, fabrication_prob=0.9)
        got = retrieve([fake, unit("sound is fine", i=1)], "how is the backup", embed=fake_embed)
        assert all("drains" not in p["text"] for p in got["passages"])

    def test_keyword_matches_come_first(self):
        from src.rag.retrieve import retrieve

        units = [unit("battery lasts two days", i=0), unit("needs a charge every night", i=1)]
        got = retrieve(units, "battery", embed=fake_embed)
        assert [p["match"] for p in got["passages"]] == ["keyword", "semantic"]

    def test_no_embedder_is_the_old_behaviour(self):
        from src.rag.retrieve import retrieve

        units = [unit("dies by evening, needs a charge twice a day", i=0)]
        got = retrieve(units, "how long does the backup last", embed=lambda t, r: None)
        assert got["abstained"]

    def test_semantic_only_answer_is_never_called_strong(self):
        from src.rag.retrieve import _confidence

        found = {"abstained": False, "n_searched": 9, "passages": [
            {"similarity": 0.95, "match": "semantic"} for _ in range(4)]}
        assert _confidence(found)["level"] == "moderate"


# ------------------------------------------------------- topic discovery
def _all_positive(texts):
    return [{"label": "positive"} for _ in texts]


def _by_word(texts):
    return [{"label": "negative" if ("soggy" in t or "hard to clean" in t) else "positive"} for t in texts]


class TestTopicDiscovery:
    def _units(self):
        texts = (["the anc blocks outside noise really well"] * 8
                 + ["noise cancelling is strong on the bus"] * 7
                 + ["bass heavy sound, music is fun"] * 9
                 + ["falls out of my ears when running"] * 8)
        return [unit(f"{t} {i}", i=i, sentiment_label="positive") for i, t in enumerate(texts)]

    def test_paraphrases_share_one_topic_and_map_to_the_known_aspect(self):
        from src.intelligence.aspect_discovery import discover_topics
        from src.intelligence.aspect_taxonomy import taxonomy_for

        out = discover_topics(self._units(), taxonomy_for("audio"), embed=fake_embed, sentiment=_all_positive)
        assert out["available"]
        anc = [t for t in out["topics"] if t["known_aspect"] and t["known_aspect"]["aspect"] == "anc"]
        assert len(anc) == 1 and anc[0]["n_reviews"] == 15

    def test_a_named_topic_the_taxonomy_lacks_is_shown_and_raw_pairs_are_not(self):
        from src.intelligence.aspect_discovery import discover_topics

        texts = (["the basket coating is hard to clean"] * 12       # -> "Cleaning"
                 + ["falls out of my ears when running"] * 12)      # no readable name
        units = [unit(f"{t} {i}", i=i) for i, t in enumerate(texts)]
        out = discover_topics(units, {}, embed=fake_embed, sentiment=_all_positive)
        labels = [t["label"] for t in out["topics"]]
        assert "Cleaning" in labels
        assert not any("falls" in l for l in labels)

    def test_chatter_and_the_products_own_name_are_not_topics(self):
        # (also: "Thanks for the review, just ordered one" is chatter, not a topic)
        from src.intelligence.aspect_discovery import discover_topics

        texts = (["thanks for the review sir"] * 10 + ["Philips air fryer NA231"] * 10
                 + ["fries come out crisp with very little oil"] * 14
                 + ["basket is hard to clean after frying"] * 12)
        units = [unit(f"{t} {i}", i=i) for i, t in enumerate(texts)]
        out = discover_topics(units, {}, embed=fake_embed, title="Philips Air Fryer NA231/00",
                              sentiment=_by_word)
        terms = {w for t in out["topics"] for w in t["terms"]}
        assert not terms & {"thanks", "review", "philips", "fryer", "air", "na231"}
        assert {"fries", "basket"} & terms

    def test_topics_carry_clause_sentiment_and_a_quote_per_side(self):
        from src.intelligence.aspect_discovery import discover_topics

        texts = (["fries turn out crisp and golden every time"] * 12
                 + ["the basket coating is hard to clean"] * 12)
        # Every REVIEW is positive overall; the clause-level label still
        # catches the cleaning complaint.
        units = [unit(f"{t} {i}", i=i, sentiment_label="positive") for i, t in enumerate(texts)]
        out = discover_topics(units, {}, embed=fake_embed, sentiment=_by_word)
        by_label = {t["label"]: t for t in out["topics"]}
        assert by_label["Cooking results"]["sentiment"]["verdict"] == "mostly_positive"
        assert "crisp" in by_label["Cooking results"]["quote_positive"]
        clean = by_label["Cleaning"]
        assert clean["sentiment"]["verdict"] == "mostly_negative"
        assert "hard to clean" in clean["quote_negative"]
        # every review in it is positive overall -- whole-review mood would have said "liked"
        assert clean["review_sentiment"]["positive"] > 0 and clean["review_sentiment"]["negative"] == 0

    def test_touch_controls_are_not_the_display(self):
        from src.intelligence.aspect_discovery import discover_topics
        from src.intelligence.aspect_taxonomy import taxonomy_for

        texts = ["digital touch controls are simple to use"] * 12 + ["cooking results are consistent"] * 10
        units = [unit(f"{t} {i}", i=i) for i, t in enumerate(texts)]
        out = discover_topics(units, taxonomy_for("universal"), embed=fake_embed, sentiment=_all_positive)
        touch = [t for t in out["topics"] if "touch" in t["terms"] or "controls" in t["terms"]]
        assert touch and touch[0]["known_aspect"] is None

    def test_markdown_is_stripped_from_quotes(self):
        from src.intelligence.aspect_discovery import _clean

        assert _clean("* Digital touch controls") == "Digital touch controls"
        assert _clean("# Philips HD9252/90 vs NA231/00") == "Philips HD9252/90 vs NA231/00"
        assert _clean("[see here](https://x.io) **great** capacity") == "see here great capacity"

    def test_too_little_text_says_so(self):
        from src.intelligence.aspect_discovery import discover_topics

        out = discover_topics([unit("great sound quality overall", i=1)], {}, embed=fake_embed)
        assert not out["available"] and "at least" in out["reason"]


# ------------------------------------------------------ language routing
class TestLanguage:
    @pytest.mark.parametrize("text,lang", [
        ("आवाज़ बहुत अच्छी है और बैटरी भी ठीक है", "hi"),
        ("sound bahut accha hai lekin battery kharab hai", "hinglish"),
        ("The battery lasts two full days and the sound is clear", "en"),
        ("nice", "unknown"),
    ])
    def test_detect(self, text, lang):
        from src.preprocess.langid import detect_language

        assert detect_language(text) == lang

    def test_english_words_alone_never_make_hinglish(self):
        from src.preprocess.langid import detect_language

        assert detect_language("give it to me so the main thing is the price") != "hinglish"

    def test_routing_sends_only_non_english_to_xlmr(self, monkeypatch):
        from src.intelligence import sentiment

        seen = {}
        monkeypatch.setattr(sentiment, "analyze_sentiment_batch",
                            lambda t, b=32: seen.setdefault("en", t) and [{"label": "neutral", "scores": {}}] * len(t))
        monkeypatch.setattr(sentiment, "analyze_sentiment_multilingual",
                            lambda t, b=32: seen.setdefault("xx", t) and [{"label": "negative", "scores": {}}] * len(t))
        out = sentiment.analyze_sentiment_routed(
            ["The battery lasts two full days", "battery bahut kharab hai yaar"])
        assert seen["en"] == ["The battery lasts two full days"]
        assert seen["xx"] == ["battery bahut kharab hai yaar"]
        assert out[1]["label"] == "negative" and out[1]["language"] == "hinglish"

    def test_routing_is_off_by_default(self):
        from src.intelligence import sentiment

        assert sentiment.MULTILINGUAL_SENTIMENT is False


# ---------------------------------------------------------- anomalies
class TestIsolationForest:
    def test_burst_of_short_extreme_unverified_reviews_is_flagged(self):
        from src.intelligence.review_anomaly import score_anomalies

        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        normal = [unit(f"decent earbuds, the sound is balanced and the case is sturdy enough {i}",
                       i=i, rating=3.0 + (i % 3), verified_purchase=True,
                       ts=base + timedelta(days=5 * i)) for i in range(40)]
        burst = [unit(f"BEST!!! {i}", i=100 + i, rating=5.0, verified_purchase=False,
                      ts=base + timedelta(days=90, hours=i)) for i in range(6)]
        out = score_anomalies(normal + burst)
        assert out["available"]
        flagged = {f["text"] for f in out["flagged"]}
        assert sum(1 for u in burst if u.text in flagged) >= 4
        assert out["flagged"][0]["why"]

    def _mixed_product(self, extra):
        """A realistic mix: Amazon 5-star/4-star reviews plus Reddit posts."""
        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        amazon = [unit(f"good phone, battery lasts the day and the camera is decent number {i}", i=i,
                       rating=5.0 if i % 3 else 4.0, verified_purchase=True,
                       sentiment_scores={"positive": 0.8, "neutral": 0.15, "negative": 0.05},
                       ts=base + timedelta(days=4 * i)) for i in range(30)]
        reddit = [unit(f"had it for a month, screen is nice but it heats while gaming post {i}", "reddit",
                       i=200 + i, rating=None, account_age_days=900,
                       ts=base + timedelta(days=5 * i)) for i in range(25)]
        return amazon + reddit + extra

    def test_plain_five_star_reviews_are_not_flagged(self):
        """Regression, live 2026-09-26: "Good one Good purchase according to
        price" (5 stars) was shown as unusual for its rating alone."""
        from src.intelligence.review_anomaly import score_anomalies

        out = score_anomalies(self._mixed_product([]))
        assert out["available"]
        assert out["flagged"] == []

    def test_gibberish_and_contradicting_stars_are_flagged_with_reasons(self):
        from src.intelligence.review_anomaly import score_anomalies

        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        odd = [unit("lihvffrth xkcdqwrt Good", i=500, rating=5.0,
                    sentiment_scores={"positive": 0.5, "neutral": 0.4, "negative": 0.1},
                    ts=base + timedelta(days=61)),
               unit("stopped working after a week, total waste of money", i=501, rating=5.0,
                    sentiment_scores={"positive": 0.02, "neutral": 0.08, "negative": 0.9},
                    ts=base + timedelta(days=63))]
        out = score_anomalies(self._mixed_product(odd))
        why = {f["text"]: f["why"] for f in out["flagged"]}
        assert "contains words that are not words" in why.get("lihvffrth xkcdqwrt Good", [])
        assert "5-star rating but the text reads negative" in why.get(
            "stopped working after a week, total waste of money", [])

    def test_one_exclamation_mark_is_not_many(self):
        from src.intelligence.review_anomaly import _why

        assert _why({"exclaim": 0.0}, unit("great device!")) == []      # fewer than 3 marks
        assert _why({"exclaim": 0.07}, unit("one !!! in a long review")) == []  # per word
        assert _why({"exclaim": 4.0}, unit("great!!!!")) == ["many exclamation marks"]

    def test_too_few_reviews(self):
        from src.intelligence.review_anomaly import score_anomalies

        out = score_anomalies([unit("ok product", i=i) for i in range(5)])
        assert not out["available"]


# ------------------------------------------------------------- sarcasm
class TestSarcasm:
    def _clf(self, p):
        return lambda texts, batch_size=32: [[{"label": "irony", "score": p},
                                               {"label": "non_irony", "score": 1 - p}] for _ in texts]

    def test_needs_irony_positive_label_and_an_unhappy_signal(self):
        from src.intelligence.sarcasm import flag_sarcasm

        units = [unit("great, died in 2 days", i=0, rating=1.0, sentiment_label="positive"),
                 unit("best purchase ever!!", i=1, rating=5.0, sentiment_label="positive"),
                 unit("wow, stopped working", i=2, rating=None, sentiment_label="negative")]
        out = flag_sarcasm(units, clf=self._clf(0.9))
        assert [f["text"] for f in out["flagged"]] == ["great, died in 2 days"]
        assert out["n_checked"] == 1  # "best purchase ever" has no unhappy signal

    def test_low_irony_is_not_flagged(self):
        from src.intelligence.sarcasm import flag_sarcasm

        # No early failure and one praise word, so the rule route stays quiet too.
        out = flag_sarcasm([unit("great, it died", rating=1.0, sentiment_label="positive")],
                           clf=self._clf(0.3))
        assert out["flagged"] == []

    def test_missing_model_falls_back_to_rules(self, monkeypatch):
        from src.intelligence import local_models
        from src.intelligence.sarcasm import flag_sarcasm

        monkeypatch.setattr(local_models, "get", lambda *a, **k: None)
        out = flag_sarcasm([unit("great", sentiment_label="positive"),
                            unit("Superb... lasted exactly 2 days", i=1,
                                 sentiment_label="positive")])
        assert out["available"] and "not installed" in out["reason"]
        assert [f["route"] for f in out["flagged"]] == ["rule"]

    def test_rule_catches_deadpan_sarcasm_the_model_misses(self):
        from src.intelligence.sarcasm import flag_sarcasm

        out = flag_sarcasm([unit("Great sound, just perfect, returned it after it died on day three",
                                 rating=1.0, sentiment_label="positive")], clf=self._clf(0.09))
        assert out["flagged"][0]["route"] == "rule"
        assert out["flagged"][0]["irony"] == 0.09

    def test_rule_leaves_mixed_and_negated_reviews_alone(self):
        from types import SimpleNamespace as N

        from src.intelligence.sarcasm import rule_signal

        for text, rating in [("Great sound but battery died after a month", None),
                             ("Excellent battery, lasts 2 days on one charge", 5.0),
                             ("not worth the money, refund please", 1.0),
                             ("old one was perfect, this one is useless", 1.0)]:
            assert rule_signal(N(text=text, rating=rating)) is None, text
        assert rule_signal(N(text="Oh great, broke in a week. Thanks boAt.", rating=None))


# ---------------------------------------------------- similar products
class TestSimilarProducts:
    def _p(self, pid, cat, **scores):
        return {"product_id": pid, "title": pid, "category": cat, "aspects": scores,
                "band": "High", "updated": 0}

    def test_nearest_is_the_one_described_alike(self, tmp_path):
        from src.intelligence.similar_products import similar_products, record

        store = tmp_path / "p.jsonl"
        record(self._p("B", "audio", sound=80, battery=40, anc=70, fit=60), store)
        record(self._p("C", "audio", sound=20, battery=90, anc=10, fit=30), store)
        record(self._p("D", "phone", sound=80, battery=40, anc=70, fit=60), store)
        out = similar_products(self._p("A", "audio", sound=82, battery=38, anc=72), store)
        assert [i["product_id"] for i in out["items"]] == ["B", "C"]
        assert out["items"][0]["similarity"] > out["items"][1]["similarity"]

    def test_needs_three_shared_aspects(self, tmp_path):
        from src.intelligence.similar_products import similar_products, record

        store = tmp_path / "p.jsonl"
        record(self._p("B", "audio", sound=80, battery=40, comfort=50), store)
        out = similar_products(self._p("A", "audio", sound=80, anc=40, fit=50), store)
        assert not out["available"]

    def test_profile_needs_three_scored_aspects(self):
        from src.intelligence.similar_products import profile_from

        assert profile_from("A", "t", "audio", [{"aspect": "sound", "score": 80}], None) is None


# ------------------------------------------------------- local summary
class TestLocalSummary:
    QUOTES = ["the battery lasts two full days on one charge",
              "bass is heavy and the mic is weak on calls"]
    ASPECTS = [{"label": "Battery", "score": 88, "n_units": 20},
               {"label": "Call Quality", "score": 25, "n_units": 8},
               {"label": "Fit", "score": 90, "n_units": 2}]

    def test_unsupported_sentence_is_dropped_and_sources_attached(self):
        from src.intelligence.local_summary import generate_local_summary

        model = lambda prompt: ("Reviewers say the battery lasts two full days. "
                                "The waterproofing survived a swim.")
        out = generate_local_summary(self.ASPECTS, self.QUOTES, model=model)
        assert out["available"]
        assert "battery lasts two full days" in out["summary"]
        assert "waterproofing" not in out["summary"]
        assert out["summary_sources"][0]["sources"] == [self.QUOTES[0]]

    def test_every_claim_in_a_joined_sentence_must_be_supported(self):
        from src.intelligence.local_summary import ground

        clauses = ["great sound quality", "battery lasts a full day"]
        ok = ground(["Great sound quality and the battery lasts a full day."], clauses)
        assert ok and ok[0]["sources"] == clauses
        assert ground(["Great sound quality and it is waterproof."], clauses) == []

    def test_pros_and_cons_come_from_the_aspect_numbers(self):
        from src.intelligence.local_summary import pros_cons

        pros, cons = pros_cons(self.ASPECTS)
        assert pros == ["Battery: 88% of 20 mentions positive"]
        assert cons == ["Call Quality: only 25% of 8 mentions positive"]

    def test_llm_summary_keeps_its_old_reason_when_local_model_absent(self, monkeypatch):
        from src.intelligence import llm_summary

        monkeypatch.setattr(llm_summary, "any_api_key", lambda: None)
        out = llm_summary.generate_summary("High", "b", {}, self.ASPECTS, self.QUOTES)
        assert out["available"] is False and out["reason"] == "No AI provider key is configured (GEMINI_API_KEY, GROQ_API_KEY, ANTHROPIC_API_KEY or OPENAI_API_KEY)."

    def test_llm_summary_uses_local_fallback_without_a_key(self, monkeypatch):
        from src.intelligence import llm_summary, local_summary

        monkeypatch.setattr(llm_summary, "any_api_key", lambda: None)
        monkeypatch.setattr(local_summary.local_models, "get",
                            lambda name, loader: (lambda p: "The battery lasts two full days."))
        out = llm_summary.generate_summary("High", "b", {}, self.ASPECTS, self.QUOTES)
        assert out["available"] and out["model"] == "google/flan-t5-base (local)"


# ------------------------------------------------------------ endpoint
class TestInsightsEndpoint:
    def test_every_section_degrades_without_models(self):
        pytest.importorskip("fastapi")
        from fastapi.testclient import TestClient

        from src.api.main import build_app

        body = TestClient(build_app()).get("/api/product/LIVE-ins/insights",
                                           params={"title": "Insights Test Earbuds"}).json()
        for section in ("languages", "topics", "anomalies", "sarcasm", "similar"):
            assert "available" in body[section], section
        assert body["topics"]["available"] is False
        assert set(body["models"]) >= {"embedder", "xlmr_sentiment", "irony", "summarizer"}


# ----------------------------------------------------------------- E25
class TestE25:
    def test_prereg_matches_its_lock(self):
        from src.intelligence import fake_detect_deberta as E25

        assert E25.prereg_hash() == E25.PREREG_SHA256

    def test_edited_prereg_refuses_to_run(self, tmp_path, monkeypatch):
        from src.intelligence import fake_detect_deberta as E25

        edited = tmp_path / "prereg.md"
        edited.write_text(E25.PREREG.read_text(encoding="utf-8") + "\nedit\n", encoding="utf-8")
        monkeypatch.setattr(E25, "PREREG", edited)
        assert E25.main(["--verify-lock"]) == 2

    def test_folds_are_identical_to_the_xgboost_baseline(self, monkeypatch):
        from src.intelligence import fake_detect as FD
        from src.intelligence import fake_detect_deberta as E25

        groups = np.array([f"fold{i % 5 + 1}" for i in range(100)])
        corpus = FD.Corpus(np.array([f"t{i}" for i in range(100)]),
                           np.array([i % 2 for i in range(100)]), groups, "ott")
        seen = []

        class Dummy:
            def phi(self, texts):
                return np.zeros(len(texts))

        def fake_train_on(c, train, calib, **kw):
            seen.append((train.tolist(), calib.tolist()))
            return Dummy()

        monkeypatch.setattr(FD, "load_ott", lambda: corpus)
        monkeypatch.setattr(FD, "train_on", fake_train_on)
        FD.cross_validate_ott()
        ours = [(tr.tolist(), ca.tolist()) for _, tr, ca, _ in E25.ott_folds(groups)]
        assert ours == seen


def test_common_topics_get_readable_names():
    from src.intelligence.aspect_discovery import _topic_name

    assert _topic_name(["india", "officially", "sale", "bought"]) == "Buying & delivery"
    assert _topic_name(["confidence", "service", "warranty"]) == "Service & warranty"
    assert _topic_name(["falls", "running"]) == "falls & running"  # no common topic: plain terms


def test_model_codes_and_ownership_time_are_not_content():
    from src.intelligence.aspect_discovery import _content_tokens

    assert _content_tokens("I've had the A35 for two years now, camera beats my S23") == ["camera", "beats"]
    assert _content_tokens("I plan on getting this phone soon") == []


def test_cut_off_clause_is_not_a_quote():
    from src.intelligence.aspect_discovery import _good_quote

    assert not _good_quote("Good side about A55 is")
    assert _good_quote("the speakers are loud and clear even outdoors")


def test_gibberish_is_caught_even_when_a_site_has_too_few_reviews_for_a_forest():
    """Live 2026-09-26: 10 Amazon.in reviews (too few for their own forest)
    held "lihvffrth Good"; strong rules must still check them."""
    from src.intelligence.review_anomaly import score_anomalies

    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    reddit = [unit(f"had it for a month, screen is nice but it heats while gaming post {i}", "reddit",
                   i=i, rating=None, ts=base + timedelta(days=3 * i)) for i in range(30)]
    amazon = [unit("lihvffrth Good", i=100, rating=5.0)] + [
        unit(f"good phone overall, battery is fine {i}", i=101 + i, rating=5.0) for i in range(8)]
    out = score_anomalies(reddit + amazon)
    assert out["available"]
    assert [f["text"] for f in out["flagged"]] == ["lihvffrth Good"]
    assert out["flagged"][0]["why"] == ["contains words that are not words"]
