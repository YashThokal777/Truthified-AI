"""
Shared data contract for Truthified AI (TRF AI).

Every collector (Amazon, Reddit, YouTube) must normalize its raw source data into
an OpinionUnit before anything downstream touches it. No other module may invent
its own review representation.

TIMESTAMP RULE -- the single most likely silent bug in this pipeline:
    Amazon  gives Unix MILLISECONDS   -> datetime.fromtimestamp(ts/1000, tz=utc)
    Reddit  gives Unix SECONDS        -> datetime.fromtimestamp(ts, tz=utc)
    YouTube gives ISO 8601 strings    -> datetime.fromisoformat(ts.replace("Z","+00:00"))

Every collector returns a timezone-aware UTC datetime. Nothing downstream ever
sees a raw timestamp. A milliseconds/seconds mix-up produces the year 1970 or
55000 and would corrupt f5 (Temporal Consistency) invisibly, which is why
tests/test_timestamps.py asserts the parsed year is plausible.

A collector that CANNOT get a real per-unit timestamp has two honest options
and one dishonest one. It may leave `timestamp=None`, or it may borrow a
coarser one and set `timestamp_inherited=True` so f5 knows to leave it out.
What it must never do is invent a plausible-looking time -- `datetime.now()`
at collection time is the worst case, because 25 comments read in one pass
become 25 identical stamps, which is arithmetically indistinguishable from a
25-review campaign fired in one second. See `timestamp_inherited` below.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

# "flipkart" is a marketplace exactly like "amazon" and is kept distinct from it
# rather than folded in: the corpus is amazon.COM (US), so labelling Indian
# Flipkart reviews "amazon" would misreport both the platform and the market.
# Keeping it separate is also what lets f4 compare them -- a cross-platform
# divergence needs two platform labels.
# "youtube_transcript" is the CREATOR speaking in the video; "youtube" is the
# audience commenting underneath it. Separate values, not one source with a
# flag, because lambda_s (constants.LAMBDA), the per-source gates and every
# UI/DB breakdown already key on `source` -- and because the two carry very
# different evidential weight (see constants.LAMBDA's rubric table).
# NOTE for f4: they are NOT independent platforms. factors._platform_of folds
# the transcript back into "youtube" for cross-platform agreement, since a
# video and its own comment section are the same platform and the same
# self-selected audience.
VALID_SOURCES = ("amazon", "flipkart", "reddit", "youtube", "youtube_transcript")


@dataclass
class OpinionUnit:
    """The atomic element of the system."""

    text: str
    source: str  # one of VALID_SOURCES
    timestamp: datetime  # ALWAYS timezone-aware UTC
    author_hash: str  # SHA-256 of the original author id; never store the raw id
    rating: Optional[float]  # None for reddit and youtube -- nothing depends on it
    product_id: str

    # --- source metadata, used as credibility and detector features ----------
    source_url: Optional[str] = None  # evidence link for the dashboard
    verified_purchase: Optional[bool] = None  # amazon only
    helpful_vote: Optional[int] = None  # amazon only ("helpful_vote", singular)
    like_count: Optional[int] = None  # youtube only -- the c(u) signal for that
    # source. Kept separate from helpful_vote rather than reused: they saturate
    # at different scales (100 vs 50) and conflating them would silently apply
    # Amazon's calibration to YouTube.
    # Per-AUTHOR facts, not per-unit -- every unit from the same author on the
    # same view carries the same value, looked up once via
    # src/collect/author_profiles.py and cached in the author_profiles table.
    # credibility.py's _reddit_signals/_youtube_signals were built to read
    # these (see that module's own comments) long before anything populated
    # them -- formalised here to match every other optional field's style
    # rather than relying on getattr(unit, "...", None) against an
    # undeclared attribute.
    account_age_days: Optional[int] = None  # reddit + youtube
    author_karma: Optional[int] = None  # reddit only

    # True when `timestamp` was BORROWED from a coarser container rather than
    # observed on this unit -- currently only reddit_opencli.py, where `opencli
    # reddit read` returns no per-comment created_utc and every comment
    # therefore carries its parent post's time.
    #
    # f5 (Temporal Consistency) EXCLUDES these units, and that is the whole
    # reason the field exists. A thread contributes ONE arrival event, not 26;
    # feeding 26 identical stamps into burstiness() drives r = sd/mu up until
    # the penalty saturates, and f5 then reports a campaign that is an artefact
    # of how the source was read. Excluding them makes f5 return None for such
    # a source -- unavailable, which this project prefers to confidently wrong.
    #
    # Nothing else looks at this. The unit is still real evidence and still
    # counts for f2/f3/f4/f6 and for the refusal gate; only its POSITION IN
    # TIME is unknown. No unit in the batch corpus sets it, so every f5
    # calibration figure quoted in factors.py is unaffected.
    timestamp_inherited: bool = False

    # --- filled in by src/intelligence/ -------------------------------------
    sentiment_label: Optional[str] = None
    sentiment_scores: Optional[dict] = None  # {"positive": .., "neutral": .., "negative": ..}
    aspect_polarities: Optional[dict] = None  # {"battery life": "negative", ...}
    fabrication_prob: Optional[float] = None  # phi(u)  -- calibrated XGBoost
    promo_prob: Optional[float] = None  # P(promotional | text)
    # P(this text is NOT an opinion about using the product | text) -- e.g. a
    # YouTube comment thanking the CREATOR, a bare "does this work with X?"
    # question, or a comment about an unrelated topic entirely. See
    # src/intelligence/relevance.py. None = no signal could evaluate it, kept
    # rather than assumed relevant, same rule as fabrication_prob/promo_prob.
    irrelevance_prob: Optional[float] = None
    # WHICH signal fired, as a plain-language key (relevance.SIGNAL_REASONS).
    # Carried so the dashboard can say "12 about the video, 3 giveaway entries"
    # rather than an unauditable "17 excluded". None when nothing fired.
    irrelevance_reason: Optional[str] = None
    # How much this unit actually SAYS, independent of whether it's relevant
    # or genuine -- "excellent" and "the battery lasted about 8 hours" are
    # both real, both plausibly genuine, worth very different amounts as
    # evidence. One of "low"/"moderate"/"high" (informativeness.TIER_*);
    # informativeness_weight is the corresponding numeric weight, carried
    # alongside the label so a consumer never has to re-derive it from the
    # string. Feeds ONLY the ablation f6 variant (factors.
    # f6_evidence_sufficiency_weighted) -- the baseline f6 is deliberately
    # untouched by this field, see that function's own docstring for why.
    informativeness: Optional[str] = None
    informativeness_weight: Optional[float] = None
    is_disclosed: bool = False  # explicit sponsorship disclosure found
    # Video-level, YouTube only: did the CREATOR declare paid promotion? A
    # separate field from promo_prob on purpose -- that one is a claim about
    # this unit's TEXT, this one is a claim about the VIDEO it sits under, and
    # only promo_prob is wired to credible_subset. None = never established.
    video_sponsored: Optional[bool] = None
    author_credibility: Optional[float] = None  # c(u), after shrinkage
    # credibility.py v2 only: how much voting power c(u) gets in f2, in place
    # of shrinking c(u) itself. None under v1 -- f2 then pools exactly as before.
    author_credibility_confidence: Optional[float] = None
    shap_top: Optional[list] = None  # top-5 attributions for the phi judgement

    # --- source == "youtube_transcript" only ---------------------------------
    # The extraction trail, kept so a reader can audit which parts of a
    # ten-minute video became evidence and which did not. Without it a 964-word
    # transcript collapsing to one score is unauditable, which is the opposite
    # of what this project is for. Built by src/intelligence/transcript_evidence.py.
    transcript_passages: Optional[list] = None  # [{"start", "text"}] kept as evidence
    transcript_dropped: Optional[list] = None   # [{"start", "text", "reason"}]
    # The creator's OWN spoken disclosure: {"kind", "quote", "start", "phrase"}.
    # A quote and a timestamp rather than a boolean, so the claim is checkable
    # in one click against the video itself. Distinct from `video_sponsored`,
    # which is YouTube's creator-ticked flag -- see transcript_evidence.py on
    # why comparing the two is the point.
    sponsorship_disclosure: Optional[dict] = None

    def __post_init__(self):
        if self.source not in VALID_SOURCES:
            raise ValueError(f"source must be one of {VALID_SOURCES}, got {self.source!r}")
        if self.timestamp is not None and self.timestamp.tzinfo is None:
            raise ValueError(
                "timestamp must be timezone-aware UTC; "
                "normalise it in the collector, not downstream"
            )
