"""
Shared data contract for Truthified AI.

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
VALID_SOURCES = ("amazon", "flipkart", "reddit", "youtube")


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
    is_disclosed: bool = False  # explicit sponsorship disclosure found
    # Video-level, YouTube only: did the CREATOR declare paid promotion? A
    # separate field from promo_prob on purpose -- that one is a claim about
    # this unit's TEXT, this one is a claim about the VIDEO it sits under, and
    # only promo_prob is wired to credible_subset. None = never established.
    video_sponsored: Optional[bool] = None
    author_credibility: Optional[float] = None  # c(u), after shrinkage
    shap_top: Optional[list] = None  # top-5 attributions for the phi judgement

    def __post_init__(self):
        if self.source not in VALID_SOURCES:
            raise ValueError(f"source must be one of {VALID_SOURCES}, got {self.source!r}")
        if self.timestamp is not None and self.timestamp.tzinfo is None:
            raise ValueError(
                "timestamp must be timezone-aware UTC; "
                "normalise it in the collector, not downstream"
            )
