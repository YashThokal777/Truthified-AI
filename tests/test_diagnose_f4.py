"""
Pins the f4 noise diagnostic's classifier.

These heuristics decide how much of the observed cross-platform disagreement
gets attributed to artefact rather than to genuine disagreement, so they must
not drift silently. Every string below is taken from, or closely modelled on,
the actual collected YouTube corpus -- not invented to fit the rules.

They are deliberately crude. The tests assert they behave as documented, NOT
that they are accurate language identification; the module makes that
distinction itself and it is the reason the script reports an effect size
rather than shipping a filter.
"""

import pytest

from src.eval.diagnose_f4 import (
    classify,
    english_function_word_ratio,
    is_meta_comment,
    is_question_only,
    looks_english,
    mentions_product,
    product_terms,
    script_is_latin,
)

WYZE = {"canonical_title": "Wyze Cam Outdoor 1080p HD Wireless Camera", "brand": "Wyze"}


@pytest.fixture
def wyze_terms():
    return product_terms(WYZE)


class TestScriptDetection:
    def test_devanagari_is_not_latin(self):
        assert not script_is_latin("अच्छी जानकारी भाई मज़ा आ गया")

    def test_english_is_latin(self):
        assert script_is_latin("Finally a good review, straight to the point")

    def test_emoji_only_does_not_crash_or_misreport(self):
        """No letters at all -- must not divide by zero."""
        assert script_is_latin("🔥🔥🔥")

    def test_mixed_script_follows_the_majority(self):
        assert script_is_latin("nice camera भाई")


class TestEnglishHeuristic:
    def test_romanised_hinglish_is_not_english(self):
        """
        The failure mode that matters most: Latin script, so the script test
        passes, but the sentiment model cannot read it and returns a confident
        neutral that is indistinguishable from a real neutral opinion.
        """
        assert not looks_english(
            "Mujhe aapka koi bhi video dekhkar mujhe bahut jyada Khushi mehsoos hota hai")
        assert not looks_english("Ye android par bhi work karta hai ok")

    def test_ordinary_english_passes(self):
        assert looks_english(
            "I bought this in November and it eats batteries much faster than I expected")

    def test_short_text_is_not_judged(self):
        """
        Below the token floor the ratio is noise, so the answer must be 'do not
        know', not 'not English'. Guessing here would discard short genuine
        opinions like 'works great' wholesale.
        """
        assert english_function_word_ratio("works great") is None
        assert looks_english("works great")

    def test_ratio_is_a_fraction_of_tokens(self):
        assert english_function_word_ratio("the of and cat dog") == pytest.approx(3 / 5)


class TestMetaComments:
    @pytest.mark.parametrize("text", [
        "Finally a good review! Straight to the point and good tests! Thanks",
        "Bravo for not having an intro music number.",
        "Thanks for going through the camera",
        "great video bro",
        "Who's watching in 2024?",
    ])
    def test_comments_about_the_video_are_flagged(self, text):
        assert is_meta_comment(text)

    @pytest.mark.parametrize("text", [
        "Wyze creates great products, I use three of them",
        "the camera quality is good but the app is terrible",
        "first impressions after a week: solid",
    ])
    def test_comments_about_the_product_are_not_flagged(self, text):
        """
        The cost of a false positive here is discarding real opinion, which
        biases f4 in the opposite direction. 'great products' must not trip the
        'great video' pattern, and 'first impressions' must not trip 'first'.
        """
        assert not is_meta_comment(text)


class TestQuestions:
    def test_a_question_carries_no_sentiment(self):
        assert is_question_only("Does it work on say, a Roku tv?")

    def test_statement_followed_by_question_is_kept(self):
        """Mixed comments carry opinion in the statement half; do not discard them."""
        assert not is_question_only(
            "The battery life is disappointing. Does anyone else see this?")


class TestProductMention:
    def test_matches_on_brand_or_title_token(self, wyze_terms):
        assert mentions_product("the wyze app is slow", wyze_terms)
        assert mentions_product("outdoor mode drains it", wyze_terms)

    def test_unrelated_comment_does_not_match(self, wyze_terms):
        assert not mentions_product(
            "That is why cats can sense something wrong", wyze_terms)

    def test_model_numbers_are_kept_as_terms(self):
        terms = product_terms({"canonical_title": "Sony WH-1000XM5 Headphones",
                               "brand": "Sony"})
        assert any("1000xm5" in t for t in terms)

    def test_no_metadata_means_no_penalty(self):
        """
        Absence of metadata is not evidence the comment is off-topic. Defaulting
        the other way would silently mark every unit of a product we happen to
        lack a title for as noise.
        """
        assert mentions_product("anything at all", set())

    def test_generic_title_words_are_not_terms(self):
        terms = product_terms({"canonical_title": "Pack of 2 Black Compatible Cables",
                               "brand": ""})
        assert "pack" not in terms and "black" not in terms
        assert "cables" in terms


class TestClassifyOrdering:
    """
    A unit can satisfy several categories at once. Ordering is most-certain
    first so the reported percentages sum to 100 and each unit is counted once.
    """

    def test_categories_are_exhaustive(self, wyze_terms):
        for text in ["अच्छी जानकारी", "Ye bhai kaisa hai bata do yaar",
                     "great video", "does it work?", "random unrelated musing here",
                     "the wyze camera is excellent"]:
            assert classify(text, wyze_terms) in {
                "non_latin_script", "not_english", "about_the_video",
                "question_only", "no_product_mention", "usable"}

    def test_script_outranks_everything(self, wyze_terms):
        assert classify("अच्छी जानकारी भाई", wyze_terms) == "non_latin_script"

    def test_genuine_on_topic_opinion_survives(self, wyze_terms):
        assert classify(
            "Wyze creates great products and the camera is sharp at night",
            wyze_terms) == "usable"
