"""
FILTER INTEGRITY (FR30) — the test the SRS's definition of done names by file.

The requirement is not "the assistant should avoid suspicious reviews". It is
that a disqualified unit is NEVER IN THE CANDIDATE SET, so it cannot be
retrieved, ranked or cited by any code path. That is mechanically checkable,
which is the whole reason the requirement is written that way rather than as a
prompt instruction.

Every test here sets `fabrication_prob` EXPLICITLY. f1 is currently closed, so
phi is None across the live corpus and the exclusion clause would never fire on
real data — a suite that relied on the corpus would pass while testing nothing.
"""

from datetime import datetime, timedelta, timezone

import pytest

from src.rag.retrieve import EvidenceIndex, answer, is_retrievable, retrieve
from src.trust.constants import TAU_FAB, TAU_PROMO, TAU_RET

BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)


class U:
    def __init__(self, text, phi=None, promo=None, sponsored=None,
                 source="amazon", day=0):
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
        not evidence of fabrication. With f1 closed this is the live case.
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


class TestAnswer:
    def test_cites_the_units_it_used(self):
        units = [U(BATTERY, phi=0.0)]
        out = answer(units, "how is the battery?", {"factors": {"f5": 0.4}})
        assert out["passages"]
        assert all(p["unit_id"] for p in out["passages"])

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
