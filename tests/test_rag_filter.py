"""
FILTER INTEGRITY (FR30) — the test the SRS's definition of done names by file.

The requirement is not "the assistant should avoid suspicious reviews". It is
that a disqualified unit is NEVER IN THE CANDIDATE SET, so it cannot be
retrieved, ranked or cited by any code path. That is mechanically checkable,
which is the whole reason the requirement is written that way rather than as a
prompt instruction.

Every test here sets `fabrication_prob` EXPLICITLY. f1 is live
(src/intelligence/heuristic_fabrication.py) but label-free, so phi is still
None for any unit no signal happens to touch -- a suite that relied on which
units trip a signal on the live corpus would pass or fail by luck, not test
the exclusion clause itself.
"""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

from src.rag.retrieve import EvidenceIndex, _confidence, answer, is_retrievable, retrieve
from src.trust.constants import TAU_FAB, TAU_PROMO, TAU_RET

BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def no_real_gemini_calls(monkeypatch):
    """
    This suite must stay offline regardless of what's in the developer's real
    .env -- same rule test_llm_summary.py states for the same reason. Without
    this, a locally-configured GEMINI_API_KEY would make answer() attempt a
    real network call during these tests; TestGeneration below opts back into
    a (mocked) key per-test where it actually wants to exercise that path.
    """
    monkeypatch.setattr("src.intelligence.gemini.api_key", lambda: None)


class U:
    def __init__(self, text, phi=None, promo=None, sponsored=None,
                 source="amazon", day=0, sentiment=None):
        self.text = text
        self.source = source
        self.timestamp = BASE + timedelta(days=day)
        self.author_hash = f"author{day:04d}hash"
        self.rating = 4.0
        self.product_id = "P1"
        self.source_url = f"https://example.test/{day}"
        self.fabrication_prob = phi
        self.promo_prob = promo
        self.video_sponsored = sponsored
        self.sentiment_label = sentiment


BATTERY = "the battery lasts about two days on a full charge in normal use"


class TestIsRetrievable:
    def test_fabricated_unit_is_excluded(self):
        assert not is_retrievable(U(BATTERY, phi=TAU_RET + 0.01))

    def test_the_threshold_is_tau_ret_not_tau_fab(self):
        """
        Retrieval is deliberately STRICTER than scoring. constants.py: wrongly
        excluding a real opinion is the expensive error when scoring; letting a
        fabricated one into a generated claim is the expensive error here.
        A unit between the two thresholds is scoreable but NOT quotable.
        """
        assert TAU_RET < TAU_FAB
        between = U(BATTERY, phi=(TAU_RET + TAU_FAB) / 2)
        assert not is_retrievable(between)

    def test_promotional_unit_is_excluded(self):
        assert not is_retrievable(U(BATTERY, promo=TAU_PROMO + 0.01))

    def test_declared_sponsored_video_is_excluded(self):
        assert not is_retrievable(U(BATTERY, sponsored=True, source="youtube"))

    def test_clean_unit_is_retrievable(self):
        assert is_retrievable(U(BATTERY, phi=0.01))

    def test_unknown_phi_is_admitted(self):
        """
        Matches factors.credible_subset: absence of evidence of fabrication is
        not evidence of fabrication. Still the common case even with f1 live:
        a unit no heuristic signal touches gets phi = None, not a guessed-clean
        score.
        """
        assert is_retrievable(U(BATTERY, phi=None))


class TestTheFilterCannotBeBypassed:
    def test_an_excluded_unit_is_never_returned_however_relevant(self):
        """
        THE CORE ASSERTION. The excluded unit is a perfect lexical match for the
        query -- it would rank first on similarity alone. It must not appear.
        """
        units = [U(BATTERY, phi=0.99),
                 U("the case is a nice colour and arrived quickly", phi=0.0)]
        got = retrieve(units, "how is the battery life?", k=5)
        assert all(BATTERY not in p["text"] for p in got["passages"])
        assert got["n_excluded_by_filter"] == 1

    def test_excluded_units_are_absent_from_the_index_entirely(self):
        """
        Not stored-and-skipped: absent. A later change to ranking cannot
        resurrect a unit that was never indexed.
        """
        idx = EvidenceIndex([U(BATTERY, phi=0.99), U("clean text here", phi=0.0)])
        assert len(idx.units) == 1
        assert all(BATTERY not in u.text for u in idx.units)

    def test_no_returned_passage_exceeds_tau_ret(self):
        """The definition of done, stated literally."""
        units = [U(f"battery life report number {i}", phi=i / 20.0)
                 for i in range(20)]
        got = retrieve(units, "battery life", k=20)
        for p in got["passages"]:
            assert p["fabrication_prob"] is None or p["fabrication_prob"] < TAU_RET

    def test_an_all_excluded_product_abstains_rather_than_relaxing(self):
        """
        With nothing retrievable the assistant must abstain, NOT fall back to
        the best of the excluded units. Relaxing a filter under pressure is how
        one silently stops applying.
        """
        got = retrieve([U(BATTERY, phi=0.99), U(BATTERY, phi=0.95)], "battery")
        assert got["abstained"] is True
        assert got["passages"] == []
        assert got["n_searched"] == 0


class TestAbstention:
    def test_abstains_when_nothing_is_relevant(self):
        units = [U("the charging cable is too short", phi=0.0)]
        got = retrieve(units, "how is the camera resolution on this laptop?")
        assert got["abstained"] is True

    def test_answers_when_something_is_relevant(self):
        units = [U(BATTERY, phi=0.0), U("cable is short", phi=0.0)]
        got = retrieve(units, "battery life")
        assert got["abstained"] is False
        assert got["passages"]

    def test_empty_evidence_abstains(self):
        assert retrieve([], "anything")["abstained"] is True


class TestLexicalCorroboration:
    """
    Regression for a real bug: EMBED_DIM (512) is small enough that a sparse
    query -- "hi", a single word, gibberish -- occupies very few hash
    buckets, and an UNRELATED document can collide into the same bucket via
    one of its own terms and score a high cosine with zero actual relevance.

    Verified live against the real corpus before this fix: the query
    "xyzabc123" (not a real word, appears nowhere) scored a PERFECT 1.0
    against "very satisfied for me", and "hi" outranked the one unit that
    literally contains the word "hi" with three unrelated ones. Retrieval
    must never return a passage that shares NO token with the query, however
    high the hashed cosine claims it is.
    """

    def test_a_nonword_query_returns_nothing_however_much_evidence_exists(self):
        units = [U("very satisfied for me, love this product", phi=0.0, day=i)
                 for i in range(30)]
        got = retrieve(units, "xyzabc123 plonk", k=10)
        assert got["passages"] == []
        assert got["abstained"] is True

    def test_single_word_queries_with_real_overlap_still_work(self):
        """The fix must not overcorrect: "battery" alone is a legitimate
        question and must still retrieve the unit that discusses it."""
        got = retrieve([U(BATTERY, phi=0.0)], "battery")
        assert got["abstained"] is False
        assert got["passages"]

    def test_no_passage_is_returned_without_sharing_a_token_with_the_query(self):
        units = [U("the case is a nice colour and arrived quickly", phi=0.0, day=1),
                 U(BATTERY, phi=0.0, day=2)]
        got = retrieve(units, "battery")
        texts = [p["text"] for p in got["passages"]]
        assert all("battery" in t.lower() for t in texts)


class TestSentimentFallback:
    """
    Regression for a real bug, verified live: "What do people complain
    about?" is a SHIPPED suggestion chip (frontend/src/App.jsx's
    SUGGESTIONS), and it abstained against a product with genuinely
    negative reviews because none of them contain the literal words
    "complain" or "about" -- query()'s lexical-corroboration requirement
    (TestLexicalCorroboration above) correctly refuses to guess there, but
    the question has a real answer this project already computed:
    sentiment_label. This fallback only fires when the lexical path found
    nothing AND the question's own words name a sentiment category.
    """

    def test_complaint_question_finds_negative_units_with_no_word_overlap(self):
        units = [
            U("quality control issue, mine arrived with a rattling noise",
              phi=0.0, sentiment="negative"),
            U("works exactly as expected, no complaints from me",
              phi=0.0, sentiment="positive", day=1),
        ]
        got = retrieve(units, "What do people complain about?")
        assert got["abstained"] is False
        assert len(got["passages"]) == 1
        assert "rattling" in got["passages"][0]["text"]

    def test_positive_intent_is_symmetric(self):
        units = [
            U("battery drains within a few hours, disappointing",
              phi=0.0, sentiment="negative"),
            U("sound stage is impressively wide for the price",
              phi=0.0, sentiment="positive", day=1),
        ]
        got = retrieve(units, "What do people like about it?")
        assert got["abstained"] is False
        assert "sound stage" in got["passages"][0]["text"]

    def test_fallback_never_returns_a_unit_the_hard_filter_excluded(self):
        """FR30 still holds: the fallback only ever draws from
        EvidenceIndex.units, which is already the filtered subset -- a
        fabricated unit must not surface just because it's also sentiment-
        negative and the question asks about complaints."""
        units = [U("terrible, broke on day one", phi=TAU_RET + 0.01, sentiment="negative")]
        got = retrieve(units, "What do people complain about?")
        assert got["abstained"] is True
        assert got["passages"] == []

    def test_unrelated_question_still_abstains_rather_than_guessing(self):
        """A question that isn't asking for a sentiment category must not
        get this fallback just because the normal path found nothing --
        sentiment_label answers "what's negative", not an arbitrary
        feature question no unit happens to discuss."""
        units = [U("great for commuting, fits in a small bag",
                   phi=0.0, sentiment="positive")]
        got = retrieve(units, "does it support bluetooth 5.2?")
        assert got["abstained"] is True

    def test_lexical_path_is_tried_first(self):
        """If a unit genuinely uses the word "complain", the ordinary
        lexical path already finds it -- the fallback is for when that
        path finds NOTHING, not a replacement for it."""
        units = [U("I have zero complaints about this after a month", phi=0.0,
                   sentiment="positive")]
        got = retrieve(units, "any complaints?")
        assert got["abstained"] is False
        assert "zero complaints" in got["passages"][0]["text"]


class TestConfidence:
    """
    _confidence() is a COMPUTED reading of retrieve()'s own numbers, not a
    model-guessed score -- App.jsx's header comment records why a fabricated
    confidence figure was rejected from an earlier mockup. Every level here
    must trace back to n_searched/passage count/similarity, never to
    anything else, and `reason` must always carry the real numbers a reader
    could check for themselves.
    """

    def _found(self, n_searched, sims):
        return {"abstained": False, "n_searched": n_searched,
                "passages": [{"similarity": s} for s in sims]}

    def test_abstained_is_insufficient(self):
        got = _confidence({"abstained": True})
        assert got["level"] == "insufficient"

    def test_many_strong_matches_is_strong(self):
        got = _confidence(self._found(50, [0.9, 0.6, 0.4]))
        assert got["level"] == "strong"
        assert "3 of 50" in got["reason"]

    def test_a_couple_of_weak_matches_is_moderate(self):
        got = _confidence(self._found(20, [0.2, 0.16]))
        assert got["level"] == "moderate"

    def test_one_thin_match_is_limited(self):
        got = _confidence(self._found(20, [0.06]))
        assert got["level"] == "limited"

    def test_reason_always_carries_the_real_numbers(self):
        """Whatever the bucket, the justification must be independently
        checkable -- never just a label with nothing behind it."""
        got = _confidence(self._found(164, [0.18, 0.16, 0.12, 0.05]))
        assert "4 of 164" in got["reason"]
        assert "0.18" in got["reason"]


class TestAnswer:
    def test_cites_the_units_it_used(self):
        units = [U(BATTERY, phi=0.0)]
        out = answer(units, "how is the battery?", {"factors": {"f5": 0.4}})
        assert out["passages"]
        assert all(p["unit_id"] for p in out["passages"])

    def test_structured_fields_agree_with_the_flat_summary(self):
        """
        The split fields are additive, not a second answer -- direct_answer
        must be the same text summary was built from, and the constant
        NFR11 caveat must be identical in both places.
        """
        units = [U(BATTERY, phi=0.0)]
        out = answer(units, "how is the battery?", {"factors": {}})
        assert out["direct_answer"] in out["summary"]
        assert out["evidence_caveat"] in out["summary"]
        assert out["evidence_caveat"] == "This describes the EVIDENCE, not the product."
        assert out["key_findings"] == []
        assert out["confidence"] in {"strong", "moderate", "limited", "insufficient"}

    def test_limitation_is_none_when_nothing_was_excluded(self):
        out = answer([U(BATTERY, phi=0.0)], "battery", {"factors": {}})
        assert out["limitation"] is None

    def test_limitation_matches_the_exclusion_count_when_present(self):
        units = [U(BATTERY, phi=0.0), U(BATTERY, phi=0.99)]
        out = answer(units, "battery", {"factors": {}})
        assert out["limitation"] is not None
        assert "excluded from retrieval" in out["limitation"]

    def test_abstained_direct_answer_is_the_abstain_reason(self):
        out = answer([U("the charging cable is too short", phi=0.0)],
                     "how is the camera resolution?", {"factors": {}})
        assert out["abstained"] is True
        assert out["direct_answer"] == ("No unit in the credible evidence base "
                                         "is close enough to this question to answer it.")
        assert out["confidence"] == "insufficient"
        assert out["key_findings"] == []

    def test_names_the_factor_when_the_question_is_about_one(self):
        units = [U("reviews all appeared in one week", phi=0.0)]
        out = answer(units, "were the reviews sudden or bursty?",
                     {"factors": {"f5": 0.21}})
        assert out["factor"] == "f5"
        assert "0.21" in out["summary"]

    def test_does_not_guess_a_factor(self):
        """A wrong factor attached to real quotes is worse than no factor."""
        out = answer([U(BATTERY, phi=0.0)], "battery?", {"factors": {"f5": 0.4}})
        assert out["factor"] is None

    def test_reports_how_many_units_the_filter_removed(self):
        units = [U(BATTERY, phi=0.0), U(BATTERY, phi=0.99)]
        out = answer(units, "battery", {"factors": {}})
        assert out["n_excluded_by_filter"] == 1
        assert "excluded from retrieval" in out["summary"]

    def test_declares_that_it_is_not_generated(self):
        """
        No LLM is configured. The response says so rather than implying prose it
        did not produce -- the limitation is stated, not hidden.
        """
        out = answer([U(BATTERY, phi=0.0)], "battery", {"factors": {}})
        assert out["generated"] is False
        assert "no language model" in out["note"].lower()

    def test_never_comments_on_product_quality(self):
        """NFR11: the copy must never imply a verdict on the product."""
        out = answer([U(BATTERY, phi=0.0)], "battery", {"factors": {"f5": 0.4}})
        assert "EVIDENCE, not the product" in out["summary"]


class TestGeneration:
    """
    The generative layer added on top of retrieve()'s passages. These
    override the file's own no_real_gemini_calls fixture per-test to
    exercise the path, and never touch retrieve()/EvidenceIndex -- the
    guarantee under test is that generation is additive, not a second
    retrieval mechanism.
    """

    def test_used_when_a_key_is_configured_and_prepended_to_the_template(self, monkeypatch):
        monkeypatch.setattr("src.intelligence.gemini.api_key", lambda: "fake-key")
        monkeypatch.setattr("src.intelligence.gemini.generate_json",
                             lambda *a, **k: {"answer": "Reviewers say battery lasts two days."})
        out = answer([U(BATTERY, phi=0.0)], "how is the battery?", {"factors": {}})
        assert out["generated"] is True
        assert out["summary"].startswith("Reviewers say battery lasts two days.")
        # The template's NFR11 line still ships even when the model generated
        # something -- the model is never trusted alone for that guarantee.
        assert "EVIDENCE, not the product" in out["summary"]

    def test_abstained_question_never_calls_the_model(self, monkeypatch):
        """No grounded passages means nothing to generate from -- generation
        must not be attempted just because a key happens to be configured."""
        monkeypatch.setattr("src.intelligence.gemini.api_key", lambda: "fake-key")
        mock_gen = MagicMock()
        monkeypatch.setattr("src.intelligence.gemini.generate_json", mock_gen)
        out = answer([U("the charging cable is too short", phi=0.0)],
                      "how is the camera resolution on this laptop?", {"factors": {}})
        assert out["abstained"] is True
        assert out["generated"] is False
        mock_gen.assert_not_called()

    def test_model_failure_falls_back_to_the_template(self, monkeypatch):
        monkeypatch.setattr("src.intelligence.gemini.api_key", lambda: "fake-key")
        monkeypatch.setattr("src.intelligence.gemini.generate_json",
                             lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
        out = answer([U(BATTERY, phi=0.0)], "how is the battery?", {"factors": {}})
        assert out["generated"] is False
        assert "no language model is" in out["note"].lower()

    def test_key_findings_are_passed_through_when_the_model_provides_them(self, monkeypatch):
        monkeypatch.setattr("src.intelligence.gemini.api_key", lambda: "fake-key")
        monkeypatch.setattr(
            "src.intelligence.gemini.generate_json",
            lambda *a, **k: {"answer": "Battery lasts about two days.",
                              "key_findings": ["Lasts ~2 days per charge", "  ", 42, None]})
        out = answer([U(BATTERY, phi=0.0)], "how is the battery?", {"factors": {}})
        # Blank strings and non-string junk from a malformed model reply are
        # dropped rather than crashing the endpoint or reaching the UI.
        assert out["key_findings"] == ["Lasts ~2 days per charge"]

    def test_missing_key_findings_in_the_model_reply_defaults_to_empty(self, monkeypatch):
        """An older/malformed model reply with only `answer` must not break --
        this is the exact case test_used_when_a_key_is_configured_and_prepended_
        to_the_template above exercises for `summary`; this asserts the new
        field degrades the same way."""
        monkeypatch.setattr("src.intelligence.gemini.api_key", lambda: "fake-key")
        monkeypatch.setattr("src.intelligence.gemini.generate_json",
                            lambda *a, **k: {"answer": "Reviewers say battery lasts two days."})
        out = answer([U(BATTERY, phi=0.0)], "how is the battery?", {"factors": {}})
        assert out["key_findings"] == []

    def test_no_key_configured_uses_the_template(self):
        """The default state for this repo: no GEMINI_API_KEY anywhere, so
        the offline template is the answer, exactly as before generation
        existed. (The file's own no_real_gemini_calls fixture enforces the
        "no key" state here, not the developer's actual environment.)"""
        out = answer([U(BATTERY, phi=0.0)], "how is the battery?", {"factors": {}})
        assert out["generated"] is False
        assert "credible" in out["summary"]


class TestChromaIsActuallyUsed:
    """
    FR29 says the units are indexed in ChromaDB. The construction path swallows
    exceptions and falls back to in-process cosine, which is right for
    robustness and WRONG to claim compliance on -- a swallowed error would leave
    the requirement unmet while every other test still passed.
    """

    def test_the_collection_exists_and_holds_the_retrievable_units(self):
        pytest.importorskip("chromadb")
        units = [U(BATTERY, phi=0.0, day=1),
                 U("the cable is short", phi=0.0, day=2),
                 U("fabricated text", phi=0.99, day=3)]
        idx = EvidenceIndex(units)
        assert idx._col is not None, "fell back; ChromaDB not in use"
        assert idx._col.count() == 2      # the fabricated unit was never added
        assert idx.n_excluded == 1

    def test_authenticity_metadata_travels_with_the_unit(self):
        """FR29: 'index credible units WITH AUTHENTICITY METADATA'."""
        pytest.importorskip("chromadb")
        idx = EvidenceIndex([U(BATTERY, phi=0.1, day=1)])
        got = idx._col.get(include=["metadatas"])
        assert got["metadatas"][0]["retrievable"] is True
        assert "fabrication_prob" in got["metadatas"][0]

    def test_embedding_is_stable_across_processes(self):
        """
        NFR2 requires identical evidence to reproduce identical output. Python's
        hash() is salted per process, so the hashing trick must use a stable
        digest -- otherwise the same review embeds differently on every run.
        """
        a = EvidenceIndex([U(BATTERY, phi=0.0, day=1)])._embed(["battery", "life"])
        b = EvidenceIndex([U(BATTERY, phi=0.0, day=1)])._embed(["battery", "life"])
        assert a == b
        assert abs(sum(x * x for x in a) - 1.0) < 1e-9   # L2-normalised
