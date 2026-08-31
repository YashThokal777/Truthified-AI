"""
Transcript passage extraction, spoken-disclosure detection, and the weighting
and platform rules that transcripts introduce.

The disclosure tests carry the two REAL false positives this detector produced
on the live corpus before it was tightened ("cloud recording for free" -- a
product feature; "modem provided to me by Mediacom" -- the reviewer's own ISP
hardware). They are pinned here because the loose patterns that matched them
are the obvious thing to reach for again, and transcript_evidence.py's own
docstring explains why they were rejected.
"""

from datetime import datetime, timezone

import pytest

from src.intelligence import transcript_evidence as TE
from src.preprocess.schema import OpinionUnit
from src.trust.constants import LAMBDA, LAMBDA_TRANSCRIPT_DISCLOSED
from src.trust.factors import platform_of, source_weight
from src.trust.score import compute_trust_score

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)


def unit(source="youtube_transcript", disclosure=None, text="the battery lasted eight hours",
         author_hash="auth0000", product_id="P1"):
    return OpinionUnit(
        text=text, source=source, timestamp=BASE, author_hash=author_hash,
        rating=None, product_id=product_id, sponsorship_disclosure=disclosure,
    )


class TestSegmentsToPassages:
    def test_groups_fragments_to_target_width(self):
        segs = [{"start": float(i), "text": "word word word"} for i in range(10)]
        ps = TE.segments_to_passages(segs, target_words=6)
        assert len(ps) == 5
        assert all(p["text"] for p in ps)

    def test_first_fragment_start_is_kept(self):
        # The timestamp is what makes a citation deep-linkable; it must be the
        # START of the passage, not the last fragment folded into it.
        segs = [{"start": 12.5, "text": "a b c"}, {"start": 20.0, "text": "d e f"}]
        assert TE.segments_to_passages(segs, target_words=6)[0]["start"] == 12.5

    def test_trailing_remainder_is_not_dropped(self):
        segs = [{"start": 0.0, "text": "a b c d e f"}, {"start": 9.0, "text": "tail"}]
        ps = TE.segments_to_passages(segs, target_words=6)
        assert "tail" in ps[-1]["text"]

    def test_empty_fragments_ignored(self):
        segs = [{"start": 0.0, "text": "  "}, {"start": 1.0, "text": "real words here"}]
        ps = TE.segments_to_passages(segs, target_words=3)
        assert len(ps) == 1 and ps[0]["start"] == 1.0


class TestClassifyPassage:
    def test_channel_plug_dropped(self):
        assert TE.classify_passage("like and subscribe") == (False, "channel_plug")

    def test_plug_wins_over_product_mention(self):
        # "link in the description if you want this speaker" exists to sell,
        # not to assess -- counting it as product opinion is the original bug.
        keep, reason = TE.classify_passage(
            "link in the description if you want to grab this speaker")
        assert keep is False and reason == "channel_plug"

    def test_aspect_term_keeps_passage(self):
        assert TE.classify_passage("the battery drains fast")[0] is True

    def test_experience_language_keeps_passage(self):
        assert TE.classify_passage("I have been using this every day since")[0] is True

    def test_product_term_keeps_otherwise_bare_passage(self):
        assert TE.classify_passage("so the zebronics is what we have here",
                                   product_terms=["zebronics"])[0] is True

    def test_contentless_passage_dropped(self):
        assert TE.classify_passage("anyway lets move along now") == (
            False, "no_product_content")


class TestDisclosureDetection:
    def test_explicit_sponsorship_detected(self):
        d = TE.detect_disclosure([{"start": 3.0, "text": "this video is sponsored by acme"}])
        assert d and d["kind"] == "paid"

    def test_disclosure_carries_quote_and_timestamp(self):
        # A boolean cannot be checked by a reader; a quote plus a timestamp can.
        d = TE.detect_disclosure([{"start": 42.0, "text": "this video is sponsored by acme"}])
        assert d["start"] == 42.0 and "sponsored" in d["quote"]

    def test_negated_disclosure_is_not_a_disclosure(self):
        assert TE.detect_disclosure(
            [{"start": 1.0, "text": "I am in no way sponsored by logitech"}]) is None

    def test_product_feature_described_as_free_is_not_a_disclosure(self):
        # REAL false positive from the corpus, pinned.
        assert TE.detect_disclosure([{"start": 1.0, "text":
            "it offers 24 hour loop recording to the cloud for free"}]) is None

    def test_reviewers_own_isp_hardware_is_not_a_disclosure(self):
        # REAL false positive from the corpus, pinned.
        assert TE.detect_disclosure([{"start": 1.0, "text":
            "this is using my current modem provided to me by Mediacom"}]) is None

    def test_gifted_requires_review_framing(self):
        assert TE.detect_disclosure(
            [{"start": 1.0, "text": "acme sent me this to review"}])["kind"] == "gifted"

    def test_paid_outranks_weaker_kinds(self):
        d = TE.detect_disclosure([
            {"start": 1.0, "text": "affiliate link below"},
            {"start": 2.0, "text": "this video is sponsored by acme"},
        ])
        assert d["kind"] == "paid"


class TestAggregateSentiment:
    @staticmethod
    def _stub(texts):
        return [{"scores": {"negative": 0.9, "neutral": 0.05, "positive": 0.05}}
                if "bad" in t else
                {"scores": {"positive": 0.9, "neutral": 0.05, "negative": 0.05}}
                for t in texts]

    def test_length_weighted_not_passage_counted(self):
        long_bad = {"text": "bad " * 50, "start": 0.0}
        short_good = {"text": "good", "start": 1.0}
        label, _ = TE._aggregate_sentiment([long_bad, short_good], self._stub)
        assert label == "negative"

    def test_empty_returns_none(self):
        assert TE._aggregate_sentiment([], self._stub) == (None, None)


class TestTranscriptWeighting:
    def test_clean_transcript_outranks_amazon_and_comments(self):
        w = source_weight(unit())
        assert w == LAMBDA["youtube_transcript"]
        assert w > LAMBDA["amazon"] and w > LAMBDA["youtube"]

    def test_disclosed_transcript_is_discounted_not_dropped(self):
        w = source_weight(unit(disclosure={"kind": "paid", "quote": "x", "start": 1.0}))
        assert w == LAMBDA_TRANSCRIPT_DISCLOSED
        assert w < LAMBDA["youtube_transcript"]
        assert w > 0  # discounted, never zeroed

    def test_disclosure_field_does_not_affect_other_sources(self):
        assert source_weight(unit(source="amazon")) == LAMBDA["amazon"]


class TestPlatformIndependence:
    def test_transcript_folds_into_youtube(self):
        assert platform_of("youtube_transcript") == "youtube"

    def test_other_sources_unchanged(self):
        for s in ("amazon", "flipkart", "reddit", "youtube"):
            assert platform_of(s) == s

    def test_video_plus_its_own_comments_is_still_single_source(self):
        # The failure this rule exists to prevent: two `source` values, one
        # actual platform, reported to the reader as corroborated evidence.
        units = ([unit(source="youtube", author_hash=f"c{i}") for i in range(25)]
                 + [unit(source="youtube_transcript", author_hash="creator")])
        result = compute_trust_score(units)
        assert result["single_source"] is True

    def test_transcript_plus_amazon_is_genuinely_multi_source(self):
        units = ([unit(source="amazon", author_hash=f"a{i}") for i in range(25)]
                 + [unit(source="youtube_transcript", author_hash="creator")])
        result = compute_trust_score(units)
        assert result["single_source"] is False


def test_self_test_script_passes():
    TE._self_test()
