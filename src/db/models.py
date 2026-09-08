"""
Database models for Truthified AI / TRF AI (PostgreSQL via SQLAlchemy ORM).

Design principle: RAW EVIDENCE IS IMMUTABLE; ANALYSIS IS A SEPARATE, VERSIONED,
REPLACEABLE LAYER.

The 20% milestone kept everything in one `opinion_units` table. That blocked
Phase 3 three ways: re-running a model meant touching the evidence table, there
was nowhere to store per-source distributions or factor values, and
`sentiment_scores` was a String holding JSON so it could not be queried.

Now: evidence in `opinion_units`, model output in `unit_analysis`. Re-running the
sentiment model is `TRUNCATE unit_analysis` plus a re-run -- the evidence is
never at risk.

MIGRATION NOTE: `opinion_units` has changed shape and the analysis columns have
moved. This is not an in-place upgrade. Either drop and reload (the data is
re-derivable from data/raw_cache.jsonl in minutes) or write an Alembic migration.

Narrower, in-place column changes since that split live in `_MIGRATIONS` and are
applied by init_db(). There is no Alembic here, so anything create_all() cannot
do to an existing table has to be written there explicitly -- create_all() only
ever CREATEs, and its silence about a table that already exists is what makes a
model/schema divergence survive unnoticed.
"""

import os

from sqlalchemy import (
    ARRAY,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    Numeric,
    String,
    UniqueConstraint,
    create_engine,
    func,
    inspect,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql+psycopg2://truthified_app:changeme@localhost:5432/truthified",
)

engine = create_engine(DATABASE_URL, future=True)
SessionLocal = sessionmaker(bind=engine, future=True)
Base = declarative_base()


class ProductRecord(Base):
    __tablename__ = "products"

    product_id = Column(String, primary_key=True)  # Amazon parent_asin
    canonical_title = Column(String, nullable=False)
    brand = Column(String, nullable=True)
    category = Column(String, nullable=True)
    price = Column(Numeric, nullable=True)
    avg_rating = Column(Float, nullable=True)  # baseline B1 for E6
    rating_number = Column(Integer, nullable=True)
    embedding_id = Column(String, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class ProductAliasRecord(Base):
    """Alternative names, so product identity resolution is never repeated."""

    __tablename__ = "product_aliases"
    __table_args__ = (UniqueConstraint("product_id", "alias", "source", name="uq_alias"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    product_id = Column(String, ForeignKey("products.product_id"), nullable=False)
    alias = Column(String, nullable=False)
    source = Column(String, nullable=False)
    match_score = Column(Float, nullable=True)
    match_method = Column(String, nullable=True)  # exact | cosine | llm_verified


class OpinionUnitRecord(Base):
    """Immutable evidence. Analysis output does NOT belong here."""

    __tablename__ = "opinion_units"
    __table_args__ = (
        UniqueConstraint(
            "product_id", "author_hash", "timestamp", name="uq_opinion_unit_identity"
        ),
    )

    id = Column(String, primary_key=True)  # sha256(product_id|author_hash|timestamp)
    product_id = Column(String, nullable=False, index=True)
    source = Column(String, nullable=False, index=True)
    text = Column(String, nullable=False)
    text_hash = Column(String, nullable=True, index=True)  # exact-duplicate detection
    # Nullable since 2026-07-30, when Flipkart became a source. That dataset
    # carries no review dates at all, and OpinionUnit.timestamp has always been
    # Optional -- this column was the stricter of the two and rejected rows the
    # dataclass accepts. Downstream already handles it: f5 skips timestamp-less
    # units per source rather than assuming a date, which is the honest
    # behaviour. Inventing a placeholder date to satisfy NOT NULL would have
    # been the alternative, and it would have fabricated the arrival pattern
    # that f5 exists to measure.
    timestamp = Column(DateTime(timezone=True), nullable=True)
    author_hash = Column(String, nullable=False, index=True)
    rating = Column(Float, nullable=True)  # NULL for reddit / youtube
    source_url = Column(String, nullable=True)
    verified_purchase = Column(Boolean, nullable=True)
    helpful_vote = Column(Integer, nullable=True)
    # YouTube's equivalent of helpful_vote, and the ONLY credibility signal
    # that source supplies. Added 2026-08-08: it was missing from this table
    # entirely, so `credibility._youtube_signals` found nothing for any YouTube
    # unit loaded from the database, every YouTube author scored exactly
    # CRED_PRIOR, and the demo reported a different Trust Score from the
    # analysis for the same product (50.7 vs 49.3 on IN-BOAT-RKZ255PRO).
    #
    # Kept separate from helpful_vote rather than reused, for the reason
    # schema.py already gives: they saturate at different scales (100 vs 50)
    # and merging them would silently apply Amazon's calibration to YouTube.
    like_count = Column(Integer, nullable=True)
    # Mirrors OpinionUnit.timestamp_inherited (schema.py) -- added 2026-08-14
    # when Reddit became a live-cached 4th source (src/collect/reddit_live.py).
    # Without this column, a unit's inherited-timestamp flag was lost on the
    # round trip through Postgres: every comment in a reddit_opencli thread
    # would come back from the database as if it had its OWN timestamp, and
    # f5 would read a 25-comment thread as 25 independent arrivals -- exactly
    # the fabricated-burstiness bug schema.py's own docstring describes.
    # Nullable with a FALSE default so every pre-existing row (which never had
    # an inherited timestamp) is unaffected.
    timestamp_inherited = Column(Boolean, nullable=True, default=False)
    # Added 2026-09-02, when YouTube video transcripts became a source
    # (src/collect/youtube_transcript.py / src/intelligence/transcript_evidence.py).
    # Mirrors the matching OpinionUnit fields (schema.py) exactly. These were
    # already round-tripping through the JSONL caches (every collector's
    # to/from-cache-dict pair) but had no Postgres columns at all, so loading
    # a transcript unit into the database silently dropped its sponsorship
    # disclosure trail and its extraction audit trail -- the very things
    # DASHBOARD_DESIGN_BRIEF.md's explainability surfaces depend on.
    #
    # video_sponsored already existed on OpinionUnit for YouTube comment units
    # (the platform's own paid-promotion flag) and is reused as-is here, not
    # duplicated, for transcript units too.
    video_sponsored = Column(Boolean, nullable=True)
    # [{"start": float, "text": str}, ...] -- the passages `extract()` kept as
    # product-relevant evidence. JSONB (queryable), not TEXT, matching this
    # file's own established convention for structured optional fields (see
    # UnitAnalysisRecord.sentiment_scores below).
    transcript_passages = Column(JSONB, nullable=True)
    # [{"start": float, "text": str, "reason": str}, ...] -- passages DROPPED
    # during extraction (channel plug / no product content / sponsor read),
    # kept for the same reason src/intelligence/transcript_evidence.py keeps
    # them: "why these passages and not the other forty" is the question a
    # ten-minute video collapsing to one score has to answer.
    transcript_dropped = Column(JSONB, nullable=True)
    # {"kind": "paid"|"gifted"|"affiliate", "quote": str, "start": float,
    #  "phrase": str} or NULL -- the actual spoken sentence a creator's
    # disclosure was detected from, plus a timestamp so it can be checked by
    # ear, not just trusted. NULL is a real, distinct value here (no spoken
    # disclosure found), never conflated with False.
    sponsorship_disclosure = Column(JSONB, nullable=True)
    collected_at = Column(DateTime(timezone=True), server_default=func.now())

    analysis = relationship(
        "UnitAnalysisRecord", uselist=False, back_populates="unit",
        cascade="all, delete-orphan",
    )


class UnitAnalysisRecord(Base):
    """Model output: versioned and freely replaceable."""

    __tablename__ = "unit_analysis"

    unit_id = Column(
        String, ForeignKey("opinion_units.id", ondelete="CASCADE"), primary_key=True
    )
    sentiment_label = Column(String, nullable=True)
    sentiment_scores = Column(JSONB, nullable=True)  # JSONB, not TEXT: queryable
    aspect_polarities = Column(JSONB, nullable=True)
    fabrication_prob = Column(Float, nullable=True, index=True)
    promo_prob = Column(Float, nullable=True)
    is_disclosed = Column(Boolean, default=False)
    author_credibility = Column(Float, nullable=True)
    shap_top = Column(JSONB, nullable=True)
    embedding_id = Column(String, nullable=True)  # ChromaDB reference
    model_version = Column(String, nullable=False, default="milestone-20pct")
    analysed_at = Column(DateTime(timezone=True), server_default=func.now())

    unit = relationship("OpinionUnitRecord", back_populates="analysis")


class AuthorProfileRecord(Base):
    """Credibility is per author, not per unit -- compute it once, consistently."""

    __tablename__ = "author_profiles"

    author_hash = Column(String, primary_key=True)
    source = Column(String, nullable=False)
    account_age_days = Column(Integer, nullable=True)
    karma = Column(Integer, nullable=True)
    n_reviews = Column(Integer, nullable=True)
    verified_purchase_rate = Column(Float, nullable=True)
    rating_extremity = Column(Float, nullable=True)
    credibility_raw = Column(Float, nullable=True)
    credibility = Column(Float, nullable=True)  # after shrinkage toward 0.5
    n_signals = Column(Integer, nullable=True)  # drives shrinkage strength
    updated_at = Column(DateTime(timezone=True), server_default=func.now())


class ProductSummaryRecord(Base):
    """
    One cached AI-generated review summary per product -- src/intelligence/
    llm_summary.py's cache, in the exact same shape as AuthorProfileRecord
    above (singleton row per PK, upserted, never appended): the API calls a
    paid external model, so this must be compute-once-reuse-until-stale, not
    recomputed on every dashboard view. `n_credible_at_generation` is what
    "stale" is checked against -- regenerate only once the evidence base has
    actually changed, not on a timer.
    """

    __tablename__ = "product_summaries"

    product_id = Column(String, primary_key=True)
    summary = Column(String, nullable=True)
    pros = Column(ARRAY(String), nullable=True)
    cons = Column(ARRAY(String), nullable=True)
    model = Column(String, nullable=True)
    n_credible_at_generation = Column(Integer, nullable=True)
    generated_at = Column(DateTime(timezone=True), server_default=func.now())


class SourceDistributionRecord(Base):
    """Per-source sentiment distributions, for f4 and the dashboard."""

    __tablename__ = "source_distributions"
    __table_args__ = (
        UniqueConstraint("product_id", "source", "aspect", name="uq_source_dist"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    product_id = Column(String, ForeignKey("products.product_id"), nullable=False)
    source = Column(String, nullable=False)
    aspect = Column(String, nullable=True)  # NULL = overall distribution
    p_positive = Column(Float, nullable=False)
    p_neutral = Column(Float, nullable=False)
    p_negative = Column(Float, nullable=False)
    n_units = Column(Integer, nullable=False)
    weight_sum = Column(Float, nullable=False)
    computed_at = Column(DateTime(timezone=True), server_default=func.now())


class WeightVersionRecord(Base):
    """
    Weight versions, so historical scores stay reproducible.

    Weights drift as the corpus grows, and two scores computed under different
    weight versions are NOT comparable. Every trust_scores row records which
    version produced it.
    """

    __tablename__ = "weight_versions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    w1 = Column(Float, nullable=False)
    w2 = Column(Float, nullable=False)
    w3 = Column(Float, nullable=False)
    w4 = Column(Float, nullable=False)
    w5 = Column(Float, nullable=False)
    w6 = Column(Float, nullable=False)
    method = Column(String, nullable=False)  # entropy_bounded | equal | ahp
    corpus_hash = Column(String, nullable=True)
    n_products = Column(Integer, nullable=True)
    is_active = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    def as_dict(self) -> dict:
        return {
            "f1": self.w1, "f2": self.w2, "f3": self.w3,
            "f4": self.w4, "f5": self.w5, "f6": self.w6,
        }


class TrustScoreRecord(Base):
    """
    Score history. `trust_score` is nullable and `refused` is a real flag: a
    refusal is a first-class outcome recorded with its reason, not an error.
    """

    __tablename__ = "trust_scores"

    id = Column(Integer, primary_key=True, autoincrement=True)
    product_id = Column(String, nullable=False, index=True)
    trust_score = Column(Float, nullable=True)  # NULL when refused
    ci_lower = Column(Float, nullable=True)
    ci_upper = Column(Float, nullable=True)
    f1 = Column(Float, nullable=True)
    f2 = Column(Float, nullable=True)
    f3 = Column(Float, nullable=True)
    f4 = Column(Float, nullable=True)
    f5 = Column(Float, nullable=True)
    f6 = Column(Float, nullable=True)
    factors_available = Column(ARRAY(String), nullable=True)
    weight_version_id = Column(Integer, ForeignKey("weight_versions.id"), nullable=True)
    n_total = Column(Integer, nullable=False)
    n_credible = Column(Integer, nullable=False)
    n_eff = Column(Float, nullable=True)
    n_excluded_fab = Column(Integer, nullable=True)
    n_excluded_promo = Column(Integer, nullable=True)
    n_excluded_irrelevant = Column(Integer, nullable=True)
    single_source = Column(Boolean, default=False)
    refused = Column(Boolean, default=False)
    refusal_reason = Column(String, nullable=True)
    computed_at = Column(DateTime(timezone=True), server_default=func.now())


class AnnotationRecord(Base):
    """Human annotations backing E5 (Trust Score validity)."""

    __tablename__ = "annotations"
    __table_args__ = (
        UniqueConstraint("target_type", "target_id", "annotator", name="uq_annotation"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    target_type = Column(String, nullable=False)  # unit | product
    target_id = Column(String, nullable=False)
    annotator = Column(String, nullable=False)
    trust_rating = Column(Integer, nullable=True)  # 1..7 for product targets
    sentiment = Column(String, nullable=True)
    is_promo = Column(Boolean, nullable=True)
    is_disclosed = Column(Boolean, nullable=True)
    justification = Column(String, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class CollectionStatusRecord(Base):
    """
    Per-(product_id, source) last-successful-live-collection timestamp --
    added 2026-09-05 as the persistent 24h staleness marker behind the live
    collection path (src/db/collection_cache.py). Deliberately NOT one row
    per product overall: reddit/amazon/youtube/youtube_transcript have
    independent collection costs and failure modes (see each ensure_*_
    collected module's own docstring), and one source being fresh must never
    force a refresh of another.

    Written even when a live attempt found ZERO units for that source --
    "checked recently, confirmed nothing there" must be a cache hit too, or a
    product with one genuinely quiet source pays that source's full
    collection cost on every single view, forever.

    product_id is a plain String, NOT a ForeignKey to products.product_id --
    matching OpinionUnitRecord.product_id above, for the same reason: every
    live/ephemeral product id (demo.mint_ephemeral_product) is never
    inserted into `products`, which is the offline research corpus's table
    only. An FK here would reject every row this table exists to hold.
    """

    __tablename__ = "collection_status"

    product_id = Column(String, primary_key=True)
    source = Column(String, primary_key=True)  # reddit | amazon | youtube | youtube_transcript
    collected_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())


# In-place column changes that create_all() CANNOT make. create_all() issues
# CREATE TABLE IF NOT EXISTS and nothing else: on a database that already has
# the table it is a silent no-op, so a column whose nullability changed in the
# model stays as it was on disk. Each statement here must be idempotent, because
# it runs on every init_db().
_MIGRATIONS = (
    # 2026-07-30, when Flipkart became a source: opinion_units.timestamp became
    # nullable (see the column comment). Any database created before that date
    # still has NOT NULL on it and rejects every Flipkart row, with the model
    # and the schema disagreeing and only the schema being enforced. DROP NOT
    # NULL on an already-nullable column is accepted and does nothing, so this
    # is safe to re-run. "timestamp" is quoted because it is a type name.
    'ALTER TABLE opinion_units ALTER COLUMN "timestamp" DROP NOT NULL',
    # 2026-08-14, when Reddit became a live-cached source: see the column
    # comment on OpinionUnitRecord.timestamp_inherited for why this cannot be
    # left unset. DEFAULT FALSE backfills every existing row correctly, since
    # no pre-existing source ever inherited a timestamp.
    'ALTER TABLE opinion_units ADD COLUMN IF NOT EXISTS '
    "timestamp_inherited BOOLEAN DEFAULT FALSE",
    # 2026-08-29, when the relevance filter (src/intelligence/relevance.py)
    # started excluding non-product-opinion units from credible_subset,
    # alongside n_excluded_fab/n_excluded_promo which this table already had.
    # NULL-default is correct, not 0: existing rows were scored before this
    # exclusion existed, so "0 excluded" would misreport them as checked and
    # clean, the same distinction irrelevance_prob=None preserves on the unit
    # itself.
    'ALTER TABLE trust_scores ADD COLUMN IF NOT EXISTS '
    "n_excluded_irrelevant INTEGER",
    # 2026-09-02, when YouTube transcripts became a source: see the column
    # comments on OpinionUnitRecord above. All four are additive and
    # NULL-default, so every pre-existing row (none of which could have had
    # transcript evidence) is correctly read back as "not a transcript unit"
    # rather than backfilled with an invented value.
    'ALTER TABLE opinion_units ADD COLUMN IF NOT EXISTS '
    "video_sponsored BOOLEAN",
    'ALTER TABLE opinion_units ADD COLUMN IF NOT EXISTS '
    "transcript_passages JSONB",
    'ALTER TABLE opinion_units ADD COLUMN IF NOT EXISTS '
    "transcript_dropped JSONB",
    'ALTER TABLE opinion_units ADD COLUMN IF NOT EXISTS '
    "sponsorship_disclosure JSONB",
)


def apply_migrations():
    """
    Bring an EXISTING database in line with the models above.

    Skipped entirely when the table is absent -- create_all() has just built it
    from the current models, so there is nothing to migrate and issuing ALTER
    would only be an error waiting to happen on a fresh install.
    """
    if not inspect(engine).has_table("opinion_units"):
        return
    with engine.begin() as conn:
        for stmt in _MIGRATIONS:
            conn.execute(text(stmt))


def init_db():
    Base.metadata.create_all(engine)
    apply_migrations()


def save_trust_score(session, product_id: str, result: dict) -> TrustScoreRecord:
    """Persist a compute_trust_score() result, refusals included."""
    factors = result.get("factors") or {}
    row = TrustScoreRecord(
        product_id=product_id,
        trust_score=result.get("trust_score"),
        ci_lower=result["confidence_interval"][0] if result.get("confidence_interval") else None,
        ci_upper=result["confidence_interval"][1] if result.get("confidence_interval") else None,
        f1=factors.get("f1"), f2=factors.get("f2"), f3=factors.get("f3"),
        f4=factors.get("f4"), f5=factors.get("f5"), f6=factors.get("f6"),
        factors_available=result.get("factors_available") or [],
        weight_version_id=result.get("weight_version_id"),
        n_total=result["n_total"],
        n_credible=result["n_credible"],
        n_eff=result.get("n_eff"),
        n_excluded_fab=result.get("n_excluded_fabrication"),
        n_excluded_promo=result.get("n_excluded_promotion"),
        n_excluded_irrelevant=result.get("n_excluded_irrelevant"),
        single_source=result.get("single_source", False),
        refused=result.get("refused", False),
        refusal_reason=result.get("refusal_reason"),
    )
    session.add(row)
    return row
