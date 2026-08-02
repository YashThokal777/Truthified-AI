"""
Tests for the video-level relevance diagnostic (E4b).

The claim this tool makes overturns a number the project has been planning
around -- "`no_product_mention` is 41% of the YouTube corpus, so wire up product
resolution" becomes "93% of that category is terse comments on the RIGHT video,
and the real contamination ceiling is ~2%". A claim that redirects days of work
has to have its arithmetic pinned, and two properties carry it:

  1. ONE comment naming the product vouches for the whole video. That is what
     separates a wrong video from a video whose audience is simply terse.
  2. A zero is corrected for video SIZE. Without it the tool flags mostly
     2-comment videos and calls small-sample noise contamination -- which is the
     same class of error as the per-comment measurement it is correcting.
"""

from src.eval.diagnose_video_relevance import (
    ALPHA,
    VideoVerdict,
    assess_videos,
    corpus_mention_rate,
    group_by_video,
    video_id,
)

TERMS = {"rockerz": {"rockerz", "boat", "450"}}


def _unit(pid: str, vid: str, text: str, source: str = "youtube") -> dict:
    return {"product_id": pid, "source": source, "text": text,
            "source_url": f"https://www.youtube.com/watch?v={vid}&lc=Ugx123"}


def _video(pid: str, vid: str, mentioning: int, terse: int) -> list[dict]:
    return ([_unit(pid, vid, "the rockerz sound great") for _ in range(mentioning)]
            + [_unit(pid, vid, "battery lasts two days") for _ in range(terse)])


class TestVideoId:
    def test_extracts_from_a_real_comment_url(self):
        assert video_id(
            "https://www.youtube.com/watch?v=Zs36PXiD1LY&lc=UgxedHzkLbYvOb") == "Zs36PXiD1LY"

    def test_missing_or_malformed_url_is_none(self):
        assert video_id(None) is None
        assert video_id("") is None
        assert video_id("https://example.com/no-video-here") is None


class TestGrouping:
    def test_groups_by_product_and_video(self):
        rows = _video("rockerz", "AAA", 1, 2) + _video("rockerz", "BBB", 1, 0)
        g = group_by_video(rows)
        assert set(g) == {("rockerz", "AAA"), ("rockerz", "BBB")}
        assert len(g[("rockerz", "AAA")]) == 3

    def test_ignores_other_sources(self):
        rows = [_unit("rockerz", "AAA", "great", source="amazon")]
        assert group_by_video(rows) == {}

    def test_the_same_video_under_two_products_stays_separate(self):
        """A roundup video legitimately serves several products, and each pair
        has to be judged on its own comments."""
        rows = _video("rockerz", "AAA", 1, 1) + _video("other", "AAA", 0, 4)
        assert set(group_by_video(rows)) == {("rockerz", "AAA"), ("other", "AAA")}


class TestVouching:
    def test_one_mention_vouches_for_the_whole_video(self):
        """THE central claim. Nine terse comments plus one that names the product
        is a video about that product, and the nine are usable opinions."""
        g = group_by_video(_video("rockerz", "AAA", 1, 9))
        v = assess_videos(g, TERMS)[0]
        assert v.vouched and not v.flagged
        assert v.n_units == 10 and v.n_mentioning == 1

    def test_no_mention_at_all_is_not_vouched(self):
        g = group_by_video(_video("rockerz", "AAA", 0, 10))
        assert not assess_videos(g, TERMS)[0].vouched

    def test_product_without_metadata_is_not_judged(self):
        """No terms to judge against is not evidence the video is wrong."""
        g = group_by_video(_video("unknown", "AAA", 0, 10))
        assert assess_videos(g, {}) == []


class TestSizeCorrection:
    def test_a_tiny_zero_mention_video_is_not_flagged(self):
        """REGRESSION. At p ~ 0.45 a 2-comment video shows zero mentions 31% of
        the time by chance. Flagging on the observed rate alone would call that
        contamination -- the same small-sample error the per-comment measurement
        makes, one level up."""
        g = group_by_video(_video("rockerz", "SMALL", 0, 2))
        v = assess_videos(g, TERMS, base_rate=0.445)[0]
        assert not v.vouched
        assert not v.flagged
        assert v.p_zero_by_chance > ALPHA

    def test_a_large_zero_mention_video_is_flagged(self):
        g = group_by_video(_video("rockerz", "BIG", 0, 40))
        v = assess_videos(g, TERMS, base_rate=0.445)[0]
        assert v.flagged and v.p_zero_by_chance < ALPHA

    def test_flagging_is_monotone_in_video_size(self):
        """More comments with still no mention can only strengthen the evidence."""
        prev = 1.0
        for n in (2, 5, 10, 40):
            g = group_by_video(_video("rockerz", f"V{n}", 0, n))
            p = assess_videos(g, TERMS, base_rate=0.445)[0].p_zero_by_chance
            assert p < prev
            prev = p


class TestBaseRate:
    def test_contaminated_videos_are_kept_in_the_estimate(self):
        """Deliberate conservatism: their comments never mention the product, so
        they drag p down, which raises P(0|n,p) and flags FEWER videos."""
        clean = group_by_video(_video("rockerz", "AAA", 5, 5))
        with_junk = group_by_video(_video("rockerz", "AAA", 5, 5)
                                   + _video("rockerz", "BBB", 0, 10))
        assert corpus_mention_rate(with_junk, TERMS) < corpus_mention_rate(clean, TERMS)

    def test_rate_is_zero_when_nothing_is_measurable(self):
        assert corpus_mention_rate({}, TERMS) == 0.0


class TestCrossCheck:
    def test_flags_the_same_products_other_vouched_video(self):
        """An independent confirmation: if another video for this product IS
        vouched, the product's vocabulary is demonstrably detectable in
        comments, so the zero is about this video and not about a generic title."""
        rows = _video("rockerz", "GOOD", 4, 4) + _video("rockerz", "BAD", 0, 40)
        verdicts = {v.video_id: v for v in
                    assess_videos(group_by_video(rows), TERMS, base_rate=0.445)}
        assert verdicts["BAD"].also_has_vouched_video
        assert not verdicts["GOOD"].also_has_vouched_video

    def test_a_lone_unvouched_video_has_no_cross_check(self):
        g = group_by_video(_video("rockerz", "BAD", 0, 40))
        assert not assess_videos(g, TERMS, base_rate=0.445)[0].also_has_vouched_video


class TestVerdictProperties:
    def test_mention_rate(self):
        v = VideoVerdict("p", "v", 10, 3, 0.5, False)
        assert v.mention_rate == 0.3

    def test_empty_video_does_not_divide_by_zero(self):
        assert VideoVerdict("p", "v", 0, 0, 1.0, False).mention_rate == 0.0

    def test_vouched_video_is_never_flagged(self):
        """Even one mention with an otherwise surprising zero-rate must not flag."""
        assert not VideoVerdict("p", "v", 40, 1, 0.0, False).flagged
