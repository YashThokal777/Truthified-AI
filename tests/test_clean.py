"""
Tests for input normalisation.

Two things need pinning here, and the second matters more than the first:

  1. Markup is removed.
  2. Emoji, casing and punctuation SURVIVE. The sentiment checkpoint is a
     Twitter model; emoji are among the most sentiment-bearing tokens it was
     trained on. A future "tidy-up" that strips them would silently destroy
     signal while looking like an improvement, so the tests below assert their
     survival explicitly.
"""

from src.preprocess.clean import (
    apply_model_convention,
    clean_for_sentiment,
    emoji_count,
    has_emoji,
    is_emoji_only,
    needs_cleaning,
    normalise_unicode,
    strip_html,
)


class TestStripHtml:
    def test_br_becomes_space_not_nothing(self):
        """
        The real corpus case: 26,676 `<br />` tags across 5,983 Amazon units.
        Deleting rather than spacing would weld sentences together.
        """
        out = strip_html("Good company.<br />Update- it died after 1.5 years.")
        assert "<br" not in out
        assert "company. Update-" in out

    def test_consecutive_tags_collapse_cleanly(self):
        assert "<br" not in strip_html("Pretty cool!!!<br /><br />Thanks Amazon.")

    def test_numeric_entities_decode(self):
        assert strip_html("the &#34;pro&#34; model") == 'the "pro" model'

    def test_named_entities_decode(self):
        assert strip_html("Tom &amp; Jerry &quot;set&quot;") == 'Tom & Jerry "set"'

    def test_bare_less_than_is_not_eaten(self):
        """
        A guard against the obvious regex. `<[^>]*>` would delete '< 10 amps and >'
        from this review; requiring a letter or slash after '<' keeps it.
        """
        out = strip_html("draws < 10 amps and > 5 volts")
        assert "10 amps" in out and "5 volts" in out

    def test_inline_tags_do_not_weld_words(self):
        assert "very good" in strip_html("very<b>good</b>")

    def test_decoded_entity_is_not_re_stripped(self):
        """
        '&lt;br&gt;' is text the reviewer typed, not markup. Decoding happens
        after tag removal precisely so it survives.
        """
        assert "<br>" in strip_html("type &lt;br&gt; to break a line")

    def test_empty_and_none_safe(self):
        assert strip_html("") == ""


class TestEmojiSurvive:
    """The decisions most at risk of being 'cleaned up' by a later change."""

    def test_emoji_survive_cleaning(self):
        text = "battery lasts all day 🔥🔥 love it 😍"
        out = clean_for_sentiment(text)
        assert "🔥" in out and "😍" in out

    def test_emoji_survive_alongside_html(self):
        out = clean_for_sentiment("great sound 👌<br />would buy again")
        assert "👌" in out
        assert "<br" not in out

    def test_casing_and_punctuation_survive(self):
        """Caps and '!!!' are sentiment signal to a Twitter model, not noise."""
        out = clean_for_sentiment("ABSOLUTELY TERRIBLE!!!")
        assert out == "ABSOLUTELY TERRIBLE!!!"

    def test_emoji_counted_not_removed(self):
        assert emoji_count("🔥 hot 🔥") == 2
        assert has_emoji("plain text") is False


class TestEmojiOnly:
    def test_pure_emoji_flagged(self):
        assert is_emoji_only("🔥🔥🔥") is True

    def test_emoji_with_real_words_not_flagged(self):
        assert is_emoji_only("love this thing 🔥") is False

    def test_empty_flagged(self):
        assert is_emoji_only("") is True

    def test_punctuation_only_flagged(self):
        assert is_emoji_only("!!! ???") is True


class TestNormaliseUnicode:
    def test_zero_width_removed(self):
        assert normalise_unicode("go​od") == "good"

    def test_bom_removed(self):
        assert normalise_unicode("﻿hello") == "hello"

    def test_fullwidth_folded(self):
        assert normalise_unicode("ｇｏｏｄ") == "good"

    def test_emoji_unchanged_by_nfkc(self):
        """NFKC has no compatibility decomposition for emoji -- pin it."""
        assert normalise_unicode("🔥") == "🔥"

    def test_newlines_survive(self):
        assert "\n" in normalise_unicode("line one\nline two")


class TestModelConvention:
    def test_url_becomes_http_token(self):
        assert apply_model_convention("see https://a.com/x now") == "see http now"

    def test_www_url_also_replaced(self):
        assert "http" in apply_model_convention("visit www.example.com today")

    def test_mention_becomes_user(self):
        assert apply_model_convention("thanks @SonySupport") == "thanks @user"

    def test_email_like_text_not_mangled(self):
        assert "@user" not in apply_model_convention("mail me at bob@example.com")


class TestPipeline:
    def test_realistic_amazon_unit(self):
        raw = "solid sound for the price<br />Update-  was 5 star until it died.  "
        out = clean_for_sentiment(raw)
        assert "<br" not in out
        assert "  " not in out, "whitespace should be collapsed"
        assert out.startswith("solid sound")
        assert out.endswith("died.")

    def test_realistic_youtube_unit(self):
        raw = "this thing SLAPS 🔥 check https://x.co/1 @creator"
        out = clean_for_sentiment(raw)
        assert "🔥" in out
        assert "http" in out and "x.co" not in out
        assert "@user" in out

    def test_idempotent(self):
        """Cleaning twice must equal cleaning once, or cache keys are unstable."""
        raw = "Good.<br />&#34;Great&#34; 🔥 https://a.com @bob"
        once = clean_for_sentiment(raw)
        assert clean_for_sentiment(once) == once

    def test_clean_text_is_unchanged(self):
        clean = "This is an ordinary review with no markup."
        assert clean_for_sentiment(clean) == clean
        assert needs_cleaning(clean) is False

    def test_needs_cleaning_detects_markup(self):
        assert needs_cleaning("has a <br /> tag") is True

    def test_empty_safe(self):
        assert clean_for_sentiment("") == ""
        assert needs_cleaning("") is False
