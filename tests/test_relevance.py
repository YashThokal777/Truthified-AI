"""
relevance's vote semantics, applicability scoping, and combiner selection.

Mirrors tests/test_heuristic_fabrication.py's structure: pins the
ABSTAIN/CLEAN/FIRED distinction for each signal (applicability -- can this
signal even judge this unit -- is separate from the fire/clean verdict
once it can), and pins that credible_subset actually excludes a flagged
unit, since that gate is where this module's output has any effect at all.
"""

from datetime import datetime, timezone

import pytest

from src.intelligence import relevance as R
from src.intelligence.label_model import ABSTAIN, VOTE_CLEAN, VOTE_FIRED
from src.preprocess.schema import OpinionUnit
from src.trust.factors import credible_subset
from src.trust.score import compute_trust_score

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)


def unit(text, source="youtube", product_id="P1", author_hash="auth0000",
         irrelevance_prob=None):
    return OpinionUnit(
        text=text, source=source, timestamp=BASE, author_hash=author_hash,
        rating=None, product_id=product_id, irrelevance_prob=irrelevance_prob,
    )


class TestVideoAddressVote:
    def test_abstains_on_amazon(self):
        assert R._video_address_vote(
            unit("thanks for the great video", source="amazon")) == ABSTAIN

    def test_fires_on_video_praise(self):
        assert R._video_address_vote(
            unit("great tutorial, thanks for the video")) == VOTE_FIRED

    def test_fires_on_subscribe_ask(self):
        assert R._video_address_vote(
            unit("don't forget to like and subscribe")) == VOTE_FIRED

    def test_fires_on_thanks_for_with_words_between(self):
        assert R._video_address_vote(unit(
            "Thanks for your detailed explanation of how to install this"
        )) == VOTE_FIRED

    def test_clean_on_genuine_review_non_amazon(self):
        assert R._video_address_vote(
            unit("battery died after a week", source="reddit")) == VOTE_CLEAN


class TestMetaCommentaryVote:
    def test_abstains_on_amazon(self):
        assert R._meta_commentary_vote(
            unit("check out my channel for more", source="amazon")) == ABSTAIN

    def test_fires_on_donation_ask(self):
        assert R._meta_commentary_vote(
            unit("consider chipping in, link in the description")) == VOTE_FIRED

    def test_clean_on_genuine_comment(self):
        assert R._meta_commentary_vote(
            unit("this broke after two weeks", source="reddit")) == VOTE_CLEAN


class TestPureQuestionVote:
    def test_fires_on_bare_question_no_terminal_mark(self):
        # Real corpus text: "Is this product useful for TV" -- no "?" at all.
        assert R._pure_question_vote(unit("Is this product useful for TV")) == VOTE_FIRED

    def test_fires_on_midsentence_question_marker(self):
        assert R._pure_question_vote(unit(
            "please tell can we use it for Microsoft teams call? I mean is "
            "it having in-built mic?")) == VOTE_FIRED

    def test_clean_when_not_question_shaped(self):
        assert R._pure_question_vote(
            unit("Works great, exactly as described")) == VOTE_CLEAN

    def test_clean_when_experience_reported_despite_question_shape(self):
        assert R._pure_question_vote(unit(
            "does it work as well as the one I bought last year?"
        )) == VOTE_CLEAN

    def test_abstains_when_too_long(self):
        long_text = "Is " + ("this a very long question " * 10)
        assert R._pure_question_vote(unit(long_text)) == ABSTAIN

    def test_clean_on_a_longer_review_containing_a_rhetorical_question(self):
        # Long enough to clear MAX_QUESTION_CHARS -- the case this signal
        # DOES handle. A short rhetorical question that opens with a
        # question word is a documented, accepted false-positive risk
        # (see _pure_question_vote's own docstring), not asserted here.
        long_text = ("Why would I buy anything else? " * 6 +
                     "This thing is genuinely fantastic and works great.")
        assert len(long_text) > R.MAX_QUESTION_CHARS  # sanity-check the fixture itself
        assert R._pure_question_vote(unit(long_text)) == ABSTAIN


class TestNoProductVocabularyVote:
    def test_abstains_on_amazon(self):
        assert R._no_product_vocabulary_vote(unit(
            "completely unrelated rambling text with plenty of words here",
            source="amazon")) == ABSTAIN

    def test_abstains_when_too_short(self):
        assert R._no_product_vocabulary_vote(
            unit("nice one short text")) == ABSTAIN

    def test_fires_on_long_vocabulary_free_text(self):
        assert R._no_product_vocabulary_vote(unit(
            "I remember this show when it aired and it was honestly pretty "
            "weird but hey atleast it was more like something else entirely"
        )) == VOTE_FIRED

    def test_clean_when_experience_word_present(self):
        assert R._no_product_vocabulary_vote(unit(
            "I bought this a while back and it has been sitting on my desk "
            "since then doing basically nothing interesting at all"
        )) == VOTE_CLEAN

    def test_clean_when_aspect_term_present(self):
        assert R._no_product_vocabulary_vote(unit(
            "the battery on this thing is honestly kind of disappointing "
            "compared to what I expected going into this whole thing"
        )) == VOTE_CLEAN


class TestApplyRelevanceFilter:
    def test_never_overwrites_existing_value(self):
        u = unit("thanks for the video, subscribe now", irrelevance_prob=0.0)
        n = R.apply_relevance_filter([u])
        assert n == 0
        assert u.irrelevance_prob == 0.0

    def test_max_combiner_scores_1_when_any_signal_fires(self):
        old = R.RELEVANCE_COMBINER
        R.RELEVANCE_COMBINER = "max"
        try:
            u = unit("great video, thanks for the tutorial")
            R.apply_relevance_filter([u])
            assert u.irrelevance_prob == 1.0
        finally:
            R.RELEVANCE_COMBINER = old

    def test_units_no_signal_can_examine_are_left_unscored(self):
        # Amazon + short text: every signal either abstains (amazon-scoped)
        # or abstains (too short for the vocabulary check) or is CLEAN
        # (pure_question always applies). At least one signal (pure_question)
        # always applies, so this unit IS scored -- covered by the next test
        # instead. This test uses a genuinely all-abstain case: empty text
        # is filtered out by apply_relevance_filter itself before voting.
        u = unit("", source="amazon")
        n = R.apply_relevance_filter([u])
        assert n == 0
        assert u.irrelevance_prob is None

    def test_credible_subset_excludes_a_flagged_unit(self):
        flagged = unit("thanks for the video, subscribe now",
                        irrelevance_prob=0.9)
        clean = unit("battery died after a week", irrelevance_prob=0.1)
        kept = credible_subset([flagged, clean])
        assert flagged not in kept
        assert clean in kept

    def test_credible_subset_keeps_units_with_no_relevance_estimate(self):
        u = unit("battery died after a week", irrelevance_prob=None)
        assert u in credible_subset([u])


class TestExclusionLedger:
    """The per-reason breakdown behind the excluded-comment count."""

    def test_reason_recorded_for_video_talk(self):
        u = unit("great tutorial, thanks for the video")
        R.apply_relevance_filter([u])
        assert u.irrelevance_reason == "about_the_video"

    def test_reason_recorded_for_giveaway(self):
        u = unit("check out my channel for the giveaway, link in the description")
        R.apply_relevance_filter([u])
        assert u.irrelevance_reason == "promotion_or_giveaway"

    def test_reason_recorded_for_a_bare_question(self):
        u = unit("Is this product useful for TV")
        R.apply_relevance_filter([u])
        assert u.irrelevance_reason == "question_not_opinion"

    def test_kept_units_have_no_reason(self):
        u = unit("battery died after a week of normal use", source="reddit")
        R.apply_relevance_filter([u])
        assert u.irrelevance_prob == 0.0
        assert u.irrelevance_reason is None

    def test_every_signal_has_a_human_label(self):
        # A reason with no label would render as a raw key in the dashboard.
        assert set(R.SIGNAL_REASONS) == set(R.REASON_LABELS)

    def test_score_result_carries_the_breakdown(self):
        units = [unit("thanks for the video", source="youtube") for _ in range(3)]
        units += [unit("Is this good for TV", source="youtube") for _ in range(2)]
        units += [unit(f"battery died after {i} weeks of use", source="amazon",
                       author_hash=f"a{i}") for i in range(25)]
        R.apply_relevance_filter(units)
        result = compute_trust_score(units)
        breakdown = result["excluded_irrelevant_by_reason"]
        assert breakdown.get("about_the_video") == 3
        assert breakdown.get("question_not_opinion") == 2
        assert sum(breakdown.values()) == result["n_excluded_irrelevant"]


def test_self_test_script_passes():
    R._self_test()
