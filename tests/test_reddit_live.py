"""
Tests for lazy, cached Reddit collection (src/collect/reddit_live.py).

Everything runs offline: collect_for_product, load_progress and save_progress
are all monkeypatched, so this never touches OpenCLI, a browser session, or
the real data/reddit_opencli_progress.json file.
"""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from src.collect.reddit_live import _reddit_row_id, ensure_reddit_collected
from src.preprocess.schema import OpinionUnit


def _unit(text="some comment", author_hash="a" * 64, ts=None, product_id="P1",
          timestamp_inherited=False):
    return OpinionUnit(
        text=text, source="reddit",
        timestamp=ts or datetime(2026, 1, 1, tzinfo=timezone.utc),
        author_hash=author_hash, rating=None, product_id=product_id,
        source_url="https://reddit.com/r/x/y", timestamp_inherited=timestamp_inherited,
    )


class TestRowIdCollisionFix:
    """The exact bug this module exists to prevent: two comments by the same
    author, in the same thread, sharing an inherited timestamp -- see the
    module docstring on why src.db.load.row_id cannot be reused here."""

    def test_same_author_same_timestamp_different_text_gets_different_ids(self):
        a = _unit(text="first comment")
        b = _unit(text="second, totally different comment")
        assert _reddit_row_id(a) != _reddit_row_id(b)

    def test_identical_unit_is_deterministic(self):
        a = _unit(text="same text")
        b = _unit(text="same text")
        assert _reddit_row_id(a) == _reddit_row_id(b)

    def test_would_have_collided_under_the_batch_loaders_row_id(self):
        """Documents WHY: same author + same (inherited) timestamp is exactly
        what src.db.load.row_id hashes on, and nothing else."""
        from src.db.load import row_id as batch_row_id

        a = _unit(text="first comment")
        b = _unit(text="second, totally different comment")
        assert batch_row_id(a) == batch_row_id(b)
        assert _reddit_row_id(a) != _reddit_row_id(b)


class TestEnsureRedditCollected:
    def test_already_attempted_skips_without_calling_collect(self):
        with patch("src.collect.reddit_live.load_progress", return_value={"P1"}), \
             patch("src.collect.reddit_live.collect_for_product") as mock_collect:
            n = ensure_reddit_collected(MagicMock(), "P1", "some title", "brand")
        assert n == 0
        mock_collect.assert_not_called()

    def test_no_title_skips_without_calling_collect(self):
        """A product missing from the catalogue must not crash the query --
        it just gets no live Reddit for this one call."""
        with patch("src.collect.reddit_live.load_progress", return_value=set()), \
             patch("src.collect.reddit_live.collect_for_product") as mock_collect:
            n = ensure_reddit_collected(MagicMock(), "P1", "", "brand")
        assert n == 0
        mock_collect.assert_not_called()

    def test_search_failure_is_not_marked_attempted(self):
        """A dead session must not be cached as 'tried and found nothing' --
        the next page view has to retry, not stay broken forever."""
        save_calls = []
        with patch("src.collect.reddit_live.load_progress", return_value=set()), \
             patch("src.collect.reddit_live.save_progress", side_effect=save_calls.append), \
             patch("src.collect.reddit_live.collect_for_product",
                   return_value=([], "dead session")):
            n = ensure_reddit_collected(MagicMock(), "P1", "some title", None)
        assert n == 0
        assert save_calls == []

    def test_collection_exception_degrades_to_a_no_op(self):
        """A live product page must not 500 because Reddit collection broke."""
        with patch("src.collect.reddit_live.load_progress", return_value=set()), \
             patch("src.collect.reddit_live.collect_for_product",
                   side_effect=RuntimeError("boom")):
            n = ensure_reddit_collected(MagicMock(), "P1", "some title", None)
        assert n == 0

    def test_success_with_no_units_still_marks_attempted(self):
        """A real search that legitimately found nothing is a completed
        attempt, not a failure -- it must not retry on every future view."""
        save_calls = []
        with patch("src.collect.reddit_live.load_progress", return_value=set()), \
             patch("src.collect.reddit_live.save_progress", side_effect=save_calls.append), \
             patch("src.collect.reddit_live.collect_for_product", return_value=([], None)):
            n = ensure_reddit_collected(MagicMock(), "P1", "some title", None)
        assert n == 0
        assert save_calls and "P1" in save_calls[0]

    def test_success_with_units_inserts_and_marks_attempted(self):
        units = [_unit(text="a"), _unit(text="b")]
        session = MagicMock()
        session.execute.return_value.rowcount = 1
        save_calls = []
        with patch("src.collect.reddit_live.load_progress", return_value=set()), \
             patch("src.collect.reddit_live.save_progress", side_effect=save_calls.append), \
             patch("src.collect.reddit_live.collect_for_product",
                   return_value=(units, None)):
            n = ensure_reddit_collected(session, "P1", "some title", None)
        assert n == 2
        assert session.execute.call_count == 2
        session.commit.assert_called_once()
        assert save_calls and "P1" in save_calls[0]

    def test_insert_conflict_is_not_restricted_to_the_id_index(self):
        """
        Regression for a live crash (IN-CROMPTON-DAC75, 2026-08-15): two
        different Reddit comments from the SAME author in the SAME thread
        get different `id`s from _reddit_row_id (see its docstring), but
        opinion_units' OWN uq_opinion_unit_identity constraint on
        (product_id, author_hash, timestamp) still rejects the second one --
        regardless of id. `ON CONFLICT (id) DO NOTHING` only suppresses a
        violation of THAT index; the identity-constraint violation propagated
        as an unhandled IntegrityError and took the whole assess-stream
        request down. The fix is a bare ON CONFLICT DO NOTHING, which
        Postgres applies to a violation of ANY unique constraint. Pinned here
        by compiling the actual statement passed to session.execute, since a
        MagicMock session can't reproduce a real constraint violation.
        """
        from sqlalchemy.dialects.postgresql import dialect as pg_dialect

        session = MagicMock()
        session.execute.return_value.rowcount = 1
        captured = []
        session.execute.side_effect = lambda stmt: (captured.append(stmt), session.execute.return_value)[1]

        with patch("src.collect.reddit_live.load_progress", return_value=set()), \
             patch("src.collect.reddit_live.save_progress"), \
             patch("src.collect.reddit_live.collect_for_product",
                   return_value=([_unit()], None)):
            ensure_reddit_collected(session, "P1", "some title", None)

        assert captured, "session.execute was never called"
        compiled = str(captured[0].compile(dialect=pg_dialect()))
        assert "ON CONFLICT DO NOTHING" in compiled
        assert "ON CONFLICT (id)" not in compiled

    def test_a_failed_insert_does_not_mark_the_product_attempted(self):
        """
        The other half of the same regression. "Attempted" used to be
        recorded right after the search succeeded, BEFORE the insert ran --
        so an insert that raised left the product permanently marked
        attempted with zero rows actually written, silently hiding real
        Reddit evidence forever (no error, no retry, nothing to notice).
        save_progress must not be called when the insert itself blows up.
        """
        session = MagicMock()
        session.execute.side_effect = RuntimeError("simulated insert failure")
        save_calls = []

        with patch("src.collect.reddit_live.load_progress", return_value=set()), \
             patch("src.collect.reddit_live.save_progress", side_effect=save_calls.append), \
             patch("src.collect.reddit_live.collect_for_product",
                   return_value=([_unit()], None)):
            with pytest.raises(RuntimeError):
                ensure_reddit_collected(session, "P1", "some title", None)

        assert save_calls == []


@pytest.mark.slow
class TestRealDatabaseIntegration:
    """
    The MagicMock-based tests above can't reproduce a real PostgreSQL unique-
    constraint violation. This exercises the actual constraint against the
    real database, using a synthetic product_id so it never touches real
    data, cleaned up unconditionally afterward.
    """

    PRODUCT_ID = "TEST-RIP-COLLISION-DO-NOT-KEEP"

    def _cleanup(self, session):
        from sqlalchemy import delete

        from src.db.models import OpinionUnitRecord

        session.execute(delete(OpinionUnitRecord).where(
            OpinionUnitRecord.product_id == self.PRODUCT_ID))
        session.commit()

    def test_two_same_author_same_timestamp_comments_do_not_crash_the_insert(self):
        from src.db.models import SessionLocal

        session = SessionLocal()
        try:
            self._cleanup(session)  # in case a previous failed run left rows
            same_ts = datetime(2026, 3, 13, 8, 49, 27, tzinfo=timezone.utc)
            units = [
                _unit(text="first reply in the thread", author_hash="b" * 64,
                      ts=same_ts, product_id=self.PRODUCT_ID, timestamp_inherited=True),
                _unit(text="second, different reply, same author and time",
                      author_hash="b" * 64, ts=same_ts,
                      product_id=self.PRODUCT_ID, timestamp_inherited=True),
            ]
            with patch("src.collect.reddit_live.load_progress", return_value=set()), \
                 patch("src.collect.reddit_live.save_progress"), \
                 patch("src.collect.reddit_live.collect_for_product",
                       return_value=(units, None)):
                # Must not raise. Before the fix this is exactly the live
                # IntegrityError on uq_opinion_unit_identity.
                n = ensure_reddit_collected(session, self.PRODUCT_ID, "test title", None)
            # At most one of the two survives the identity constraint --
            # that loss is real and expected; a crash is not.
            assert n in (1, 2)
        finally:
            self._cleanup(session)
            session.close()
