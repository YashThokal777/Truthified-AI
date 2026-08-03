"""
Tests for the f1 transfer-check sheet (E9b).

Two properties carry the whole experiment, and both are easy to get wrong in a
way that produces a confident, meaningless number:

  1. BLINDING -- the annotator must not be able to infer the detector's verdict,
     or the check measures suggestibility rather than deception.
  2. REWEIGHTING -- the bands are sampled at deliberately different rates, so
     raw counts describe the sheet and not the corpus. Reading the sheet's
     precision as the corpus precision would overstate it roughly tenfold,
     because the flagged band is over-sampled by about that much.
"""

import csv

import numpy as np
import pytest

from src.eval.build_f1_validation import (
    BANDS,
    MIN_WORDS,
    estimate_performance,
    sample_units,
    write_sheet,
)
from src.trust.constants import TAU_FAB


def _corpus(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    phi = np.clip(rng.beta(1.5, 6.0, n), 0, 1)          # mostly low, a few high
    texts = [" ".join(["word"] * 20) + f" {i}" for i in range(n)]
    meta = [{"product_id": f"P{i%7}", "source": "amazon"} for i in range(n)]
    return phi, texts, meta


class TestSampling:
    def test_draws_from_every_band_present(self):
        phi, texts, meta = _corpus()
        s = sample_units(phi, texts, meta)
        assert {r["band"] for r in s} == {b[0] for b in BANDS}

    def test_records_the_sampling_rate_per_band(self):
        """Without this the sample cannot be reweighted and the whole exercise
        yields a number that describes only the sheet."""
        phi, texts, meta = _corpus()
        for r in sample_units(phi, texts, meta):
            assert 0.0 < r["sampling_rate"] <= 1.0
            assert r["band_size"] >= 1

    def test_flagged_band_is_over_sampled(self):
        """Deliberate: flagged units are rare, so an even draw would return
        almost none of them and recall would rest on a handful of rows."""
        phi, texts, meta = _corpus()
        s = sample_units(phi, texts, meta)
        rate = {r["band"]: r["sampling_rate"] for r in s}
        assert rate["flagged"] > rate["clean"]

    def test_excludes_texts_too_short_to_judge(self):
        phi, texts, meta = _corpus(200)
        texts = ["tiny"] * 200
        assert sample_units(phi, texts, meta) == []

    def test_is_deterministic(self):
        phi, texts, meta = _corpus()
        a = [r["unit_index"] for r in sample_units(phi, texts, meta, seed=5)]
        b = [r["unit_index"] for r in sample_units(phi, texts, meta, seed=5)]
        assert a == b

    def test_no_unit_is_drawn_twice(self):
        phi, texts, meta = _corpus()
        idx = [r["unit_index"] for r in sample_units(phi, texts, meta)]
        assert len(idx) == len(set(idx))


class TestBlinding:
    def test_sheet_leaks_neither_phi_nor_band(self, tmp_path):
        phi, texts, meta = _corpus()
        s = sample_units(phi, texts, meta)
        sheet, key = tmp_path / "s.csv", tmp_path / "k.csv"
        write_sheet(s, sheet, key)
        cols = next(csv.reader(sheet.open(encoding="utf-8")))
        assert "phi" not in cols and "band" not in cols
        body = sheet.read_text(encoding="utf-8")
        assert "flagged" not in body and "borderline" not in body

    def test_key_retains_what_the_analyst_needs(self, tmp_path):
        phi, texts, meta = _corpus()
        s = sample_units(phi, texts, meta)
        sheet, key = tmp_path / "s.csv", tmp_path / "k.csv"
        write_sheet(s, sheet, key)
        cols = next(csv.reader(key.open(encoding="utf-8")))
        for c in ("row_id", "phi", "band", "sampling_rate"):
            assert c in cols

    def test_rows_are_shuffled_out_of_band_order(self):
        """If the sheet ran flagged-then-clean, the order itself is the answer."""
        phi, texts, meta = _corpus()
        bands = [r["band"] for r in sample_units(phi, texts, meta)]
        grouped = [b for i, b in enumerate(bands) if i == 0 or b != bands[i - 1]]
        assert len(grouped) > len(BANDS), "bands appear contiguous, i.e. unshuffled"


class TestReweighting:
    @staticmethod
    def _key(rows):
        return [{"row_id": str(i + 1), "phi": str(p), "sampling_rate": str(r)}
                for i, (p, r) in enumerate(rows)]

    def test_perfect_detector_scores_one(self):
        rows = [(0.9, 0.5), (0.8, 0.5), (0.1, 0.05), (0.05, 0.05)]
        labels = {1: False, 2: False, 3: True, 4: True}   # False = fabricated
        r = estimate_performance(labels, self._key(rows))
        assert r["precision"] == pytest.approx(1.0)
        assert r["recall"] == pytest.approx(1.0)

    def test_a_missed_fabrication_lowers_recall_not_precision(self):
        rows = [(0.9, 0.5), (0.1, 0.05)]
        labels = {1: False, 2: False}      # both fabricated, only one flagged
        r = estimate_performance(labels, self._key(rows))
        assert r["precision"] == pytest.approx(1.0)
        assert r["recall"] < 1.0

    def test_rare_band_oversampling_is_corrected(self):
        """
        THE test. One flagged true positive sampled at 50% and one missed
        fabrication sampled at 5% must not read as 50% recall -- the unflagged
        unit stands for 20 units, the flagged one for 2.
        """
        rows = [(0.9, 0.5), (0.1, 0.05)]
        labels = {1: False, 2: False}
        r = estimate_performance(labels, self._key(rows))
        assert r["weighted_tp"] == pytest.approx(2.0)
        assert r["weighted_fn"] == pytest.approx(20.0)
        assert r["recall"] == pytest.approx(2 / 22, abs=1e-9)

    def test_unlabelled_rows_are_ignored(self):
        rows = [(0.9, 1.0), (0.8, 1.0)]
        r = estimate_performance({1: False}, self._key(rows))
        assert r["n_labelled"] == 1

    def test_tau_fab_is_the_flag_boundary(self):
        rows = [(TAU_FAB, 1.0), (TAU_FAB - 0.01, 1.0)]
        labels = {1: False, 2: False}
        r = estimate_performance(labels, self._key(rows))
        assert r["weighted_tp"] == pytest.approx(1.0)
        assert r["weighted_fn"] == pytest.approx(1.0)


class TestBandConfiguration:
    def test_bands_tile_the_probability_range_without_gaps(self):
        edges = sorted((lo, hi) for _, lo, hi, _ in BANDS)
        assert edges[0][0] == 0.0
        for (_, hi), (lo, _) in zip(edges, edges[1:]):
            assert hi == pytest.approx(lo), "a phi gap would be unsampleable"

    def test_the_flag_threshold_is_a_band_edge(self):
        assert any(lo == TAU_FAB or hi == TAU_FAB for _, lo, hi, _ in BANDS)

    def test_sample_is_about_a_hundred_units(self):
        """The annotation plan budgets ~2 hours; 100 units is what that buys."""
        assert 80 <= sum(n for *_, n in BANDS) <= 120

    def test_min_words_is_high_enough_to_judge(self):
        assert MIN_WORDS >= 5
