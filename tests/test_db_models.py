"""
Postgres persistence for the four YouTube-transcript fields on OpinionUnit
(video_sponsored, transcript_passages, transcript_dropped,
sponsorship_disclosure).

These fields have round-tripped through the JSONL caches (every collector's
to/from-cache-dict pair) since transcripts became a source, but had NO
Postgres columns at all -- loading a transcript unit into the database
silently dropped its sponsorship disclosure trail and its extraction audit
trail. This file pins the fix at both layers: the column metadata (no live
database needed, same technique tests/test_flipkart_loader.py already uses
for the timestamp column) and the unit -> row mapping in src/db/load.py.

Also pins a real pre-existing bug found while making this fix: `unit_to_row`
(nee the inline dict in `load_opinion_units`) never included
`timestamp_inherited`, despite OpinionUnitRecord having had that column since
2026-08-14 -- every unit loaded into Postgres came back as if it had its own
independent timestamp. See that column's own comment in src/db/models.py for
the fabricated-burstiness bug this caused.
"""

from datetime import datetime, timezone

from src.db.load import row_id, text_hash, unit_to_row
from src.db.models import _MIGRATIONS, OpinionUnitRecord
from src.preprocess.schema import OpinionUnit

BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)

_NEW_COLUMNS = (
    "video_sponsored",
    "transcript_passages",
    "transcript_dropped",
    "sponsorship_disclosure",
)


def _unit(**overrides):
    fields = dict(
        text="the battery lasted about eight hours of continuous playback",
        source="youtube_transcript",
        timestamp=BASE,
        author_hash="creator-1",
        rating=None,
        product_id="IN-X",
    )
    fields.update(overrides)
    return OpinionUnit(**fields)


class TestColumnsExist:
    """No live database required -- same technique test_flipkart_loader.py
    already uses for the timestamp column's nullability."""

    def test_all_four_columns_are_declared(self):
        cols = OpinionUnitRecord.__table__.c
        for name in _NEW_COLUMNS:
            assert name in cols, f"missing column: {name}"

    def test_all_four_columns_are_nullable(self):
        """Every pre-existing row (none of which could have transcript
        evidence) must read back as 'not a transcript unit', never rejected
        by a NOT NULL it cannot satisfy."""
        cols = OpinionUnitRecord.__table__.c
        for name in _NEW_COLUMNS:
            assert cols[name].nullable is True, f"{name} must be nullable"

    def test_structured_fields_are_jsonb_not_text(self):
        """Matches this file's own established convention (see
        UnitAnalysisRecord.sentiment_scores) for queryable structured data --
        a TEXT column holding json.dumps() output was the exact defect the
        models.py module docstring says the analysis-table split fixed."""
        cols = OpinionUnitRecord.__table__.c
        for name in ("transcript_passages", "transcript_dropped", "sponsorship_disclosure"):
            assert cols[name].type.__class__.__name__ == "JSONB", (
                f"{name} should be JSONB, got {cols[name].type.__class__.__name__}"
            )

    def test_video_sponsored_is_boolean(self):
        assert OpinionUnitRecord.__table__.c.video_sponsored.type.__class__.__name__ == "Boolean"


class TestMigrationsCoverAnExistingDatabase:
    """create_all() is a silent no-op on a table that already exists, so an
    existing database only gets these columns via _MIGRATIONS -- see that
    tuple's own docstring."""

    def test_a_migration_adds_each_new_column(self):
        combined = " ".join(_MIGRATIONS)
        for name in _NEW_COLUMNS:
            assert name in combined, f"no migration statement mentions {name}"

    def test_new_migrations_are_idempotent(self):
        """Every statement runs on every init_db() call, so a non-idempotent
        ADD COLUMN would break on the second startup against the same
        database."""
        for stmt in _MIGRATIONS:
            if any(name in stmt for name in _NEW_COLUMNS):
                assert "IF NOT EXISTS" in stmt, f"non-idempotent migration: {stmt}"

    def test_new_migrations_target_opinion_units(self):
        for stmt in _MIGRATIONS:
            if any(name in stmt for name in _NEW_COLUMNS):
                assert "opinion_units" in stmt


class TestUnitToRow:
    """The OpinionUnit -> row-dict mapping load_opinion_units() inserts --
    exercised directly, no database required."""

    def test_transcript_fields_survive_the_mapping(self):
        disclosure = {"kind": "gifted", "quote": "this was sent to me by the brand",
                      "start": 42.5, "phrase": "sent to me"}
        passages = [{"start": 18.2, "text": "the battery lasted about eight hours"}]
        dropped = [{"start": 0.5, "text": "welcome back to the channel", "reason": "channel_plug"}]
        u = _unit(video_sponsored=True, transcript_passages=passages,
                  transcript_dropped=dropped, sponsorship_disclosure=disclosure)

        row = unit_to_row(u, text_hash(u))

        assert row["video_sponsored"] is True
        assert row["transcript_passages"] == passages
        assert row["transcript_dropped"] == dropped
        assert row["sponsorship_disclosure"] == disclosure

    def test_a_non_transcript_unit_maps_all_four_to_none(self):
        """An Amazon/Reddit/comment unit was never sponsorship-checked or
        transcript-extracted -- NULL means 'not applicable', never a
        fabricated 'no sponsorship found'."""
        u = _unit(source="amazon", rating=4.0)
        row = unit_to_row(u, text_hash(u))
        for name in _NEW_COLUMNS:
            assert row[name] is None

    def test_timestamp_inherited_is_included(self):
        """REGRESSION: this key was missing from the row dict entirely, so
        every unit loaded into Postgres came back looking like it had its own
        independent timestamp -- see OpinionUnitRecord.timestamp_inherited's
        own comment for the fabricated-burstiness bug that caused."""
        inherited = _unit(timestamp_inherited=True)
        not_inherited = _unit(timestamp_inherited=False)
        assert unit_to_row(inherited, text_hash(inherited))["timestamp_inherited"] is True
        assert unit_to_row(not_inherited, text_hash(not_inherited))["timestamp_inherited"] is False

    def test_row_keys_match_declared_columns(self):
        """Every key unit_to_row produces must be a real column -- a typo'd
        key would raise at insert time against a live database, which this
        test catches without needing one."""
        u = _unit()
        row = unit_to_row(u, text_hash(u))
        table_cols = set(OpinionUnitRecord.__table__.c.keys())
        assert set(row.keys()) <= table_cols

    def test_id_and_hash_still_present(self):
        """unit_to_row must not have dropped the two fields it doesn't take
        as a plain OpinionUnit attribute."""
        u = _unit()
        th = text_hash(u)
        row = unit_to_row(u, th)
        assert row["id"] == row_id(u)
        assert row["text_hash"] == th
