"""
Guards the audit's corpus arithmetic.

The audit is the project's stated source of truth -- "reads the filesystem, not
a stale doc" -- so a wrong number here is worse than no number. It has already
been wrong once in exactly one way: it read only `raw_cache.jsonl`, so it kept
reporting "single source, f4 uncomputable" after the YouTube collector had put
3,181 units on disk. These tests pin the two claims that are easy to get
silently wrong -- how many sources exist, and how many products f4 can actually
be computed for.
"""

import json

import pytest

from src.data import audit
from src.trust.constants import N_SRC


def _unit(product_id: str, source: str) -> dict:
    return {"product_id": product_id, "source": source, "text": "x"}


def _units(product_id: str, source: str, n: int) -> list[dict]:
    return [_unit(product_id, source) for _ in range(n)]


class TestF4Eligibility:
    def test_one_source_is_never_eligible_however_many_units(self):
        """The corpus state that held for the whole first half of the project."""
        rows = _units("A", "amazon", 5000)
        assert audit.f4_eligible_products(rows) == []

    def test_two_sources_above_the_gate_are_eligible(self):
        rows = _units("A", "amazon", N_SRC) + _units("A", "youtube", N_SRC)
        assert audit.f4_eligible_products(rows) == ["A"]

    def test_second_source_below_the_gate_does_not_qualify(self):
        """
        A single YouTube comment does not make a distribution. This is the
        boundary that separates 'has two sources' from 'f4 can be computed',
        and conflating them would overstate coverage.
        """
        rows = _units("A", "amazon", 500) + _units("A", "youtube", N_SRC - 1)
        assert audit.f4_eligible_products(rows) == []

    def test_gate_applies_to_the_first_source_too(self):
        rows = _units("A", "amazon", N_SRC - 1) + _units("A", "youtube", 500)
        assert audit.f4_eligible_products(rows) == []

    def test_counts_are_per_product_not_corpus_wide(self):
        """
        Product B borrows nothing from product A's coverage. Summing across
        products would report B as eligible on A's evidence.
        """
        rows = (_units("A", "amazon", N_SRC) + _units("A", "youtube", N_SRC)
                + _units("B", "amazon", N_SRC))
        assert audit.f4_eligible_products(rows) == ["A"]

    def test_three_sources_need_only_two_above_the_gate(self):
        rows = (_units("A", "amazon", N_SRC) + _units("A", "youtube", N_SRC)
                + _units("A", "reddit", 1))
        assert audit.f4_eligible_products(rows) == ["A"]

    def test_missing_source_key_defaults_to_amazon(self):
        """Older cache rows predate the explicit `source` field."""
        rows = [{"product_id": "A", "text": "x"} for _ in range(N_SRC)]
        rows += _units("A", "youtube", N_SRC)
        assert audit.f4_eligible_products(rows) == ["A"]

    def test_empty_corpus(self):
        assert audit.f4_eligible_products([]) == []


class TestLoadCorpus:
    def test_reads_every_source_cache_not_just_amazon(self, tmp_path, monkeypatch):
        """The regression that motivated this file."""
        monkeypatch.setattr(audit, "DATA_ROOT", tmp_path)
        (tmp_path / "raw_cache.jsonl").write_text(
            "\n".join(json.dumps(u) for u in _units("A", "amazon", 3)), encoding="utf-8")
        (tmp_path / "youtube_cache.jsonl").write_text(
            "\n".join(json.dumps(u) for u in _units("A", "youtube", 2)), encoding="utf-8")

        rows, present = audit._load_corpus()
        assert len(rows) == 5
        assert present == {"amazon": 3, "youtube": 2}

    def test_absent_caches_are_skipped_not_errors(self, tmp_path, monkeypatch):
        """Reddit is deferred; its cache will not exist, and that is not a failure."""
        monkeypatch.setattr(audit, "DATA_ROOT", tmp_path)
        (tmp_path / "raw_cache.jsonl").write_text(
            json.dumps(_unit("A", "amazon")), encoding="utf-8")

        rows, present = audit._load_corpus()
        assert len(rows) == 1
        assert "reddit" not in present

    def test_source_inferred_from_filename_when_row_omits_it(self, tmp_path, monkeypatch):
        monkeypatch.setattr(audit, "DATA_ROOT", tmp_path)
        (tmp_path / "youtube_cache.jsonl").write_text(
            json.dumps({"product_id": "A", "text": "x"}), encoding="utf-8")

        rows, _ = audit._load_corpus()
        assert rows[0]["source"] == "youtube"

    def test_no_caches_at_all(self, tmp_path, monkeypatch):
        monkeypatch.setattr(audit, "DATA_ROOT", tmp_path)
        assert audit._load_corpus() == ([], {})


class TestMeasuredSentiment:
    def test_absent_report_reads_as_unmeasured(self, tmp_path, monkeypatch):
        """
        None must mean 'never run'. Returning a default dict here would let the
        audit print an accuracy nobody measured -- the exact failure the
        'measured means a script produced it' rule exists to prevent.
        """
        monkeypatch.setattr(audit, "DATA_ROOT", tmp_path)
        assert audit._measured_sentiment() is None

    def test_corrupt_report_reads_as_unmeasured(self, tmp_path, monkeypatch):
        monkeypatch.setattr(audit, "DATA_ROOT", tmp_path)
        (tmp_path / "eval").mkdir()
        (tmp_path / "eval" / "sentiment_eval.json").write_text("{truncated", encoding="utf-8")
        assert audit._measured_sentiment() is None

    def test_report_is_read_back_verbatim(self, tmp_path, monkeypatch):
        monkeypatch.setattr(audit, "DATA_ROOT", tmp_path)
        (tmp_path / "eval").mkdir()
        (tmp_path / "eval" / "sentiment_eval.json").write_text(
            json.dumps({"accuracy": 0.94, "ece": 0.0137, "passed": True}), encoding="utf-8")
        assert audit._measured_sentiment()["ece"] == pytest.approx(0.0137)
