"""
Tests for the E5 annotation set builder.

The property that matters most: stratification must produce VARIED products.
A random sample gives 60 near-identical mid-range cases, annotators rate them
all 4-5, variance collapses and Spearman's rho is meaningless.
"""

import csv

import pytest

from src.eval.build_annotation_set import (
    RUBRIC, STRATA, assign_stratum, profile, select, write_outputs,
)


def make_units(n, source="amazon", rating=4.0, day_step=3.0):
    from datetime import datetime, timedelta, timezone
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    return [{"product_id": "P", "source": source, "rating": rating,
             "timestamp": (base + timedelta(days=i * day_step)).isoformat(),
             "text": "x", "author_hash": f"a{i}"} for i in range(n)]


class TestProfile:
    def test_counts_sources(self):
        p = profile("P", make_units(20) + make_units(15, source="reddit"))
        assert p["n_sources"] == 2
        assert p["n_units"] == 35

    def test_scorable_flag(self):
        assert profile("P", make_units(5))["scorable"] is False
        assert profile("P", make_units(40))["scorable"] is True

    def test_extreme_share(self):
        p = profile("P", make_units(10, rating=5.0))
        assert p["extreme_share"] == 1.0

    def test_handles_missing_ratings(self):
        p = profile("P", make_units(10, source="reddit", rating=None))
        assert p["mean_rating"] is None


class TestStratumAssignment:
    def test_thin_products(self):
        assert assign_stratum(profile("P", make_units(6))) == "thin"

    def test_multi_source_is_contradictory(self):
        p = profile("P", make_units(30) + make_units(15, source="reddit"))
        assert assign_stratum(p) == "contradictory"

    def test_dense_arrivals_are_suspicious(self):
        p = profile("P", make_units(60, day_step=0.05))
        assert assign_stratum(p) == "suspicious"

    def test_large_spread_corpus_is_popular(self):
        p = profile("P", make_units(150, day_step=5.0, rating=4.0))
        assert assign_stratum(p) == "popular"

    def test_every_product_gets_a_stratum(self):
        for n in (1, 5, 20, 25, 60, 200):
            assert assign_stratum(profile("P", make_units(n))) in STRATA


class TestSelection:
    def test_produces_variety(self):
        """The whole point: the sample must not be uniform."""
        profiles = (
            [profile(f"thin{i}", make_units(6)) for i in range(20)]
            + [profile(f"pop{i}", make_units(150, day_step=5.0)) for i in range(20)]
            + [profile(f"sus{i}", make_units(60, day_step=0.05)) for i in range(20)]
            + [profile(f"multi{i}", make_units(30) + make_units(15, source="reddit"))
               for i in range(20)]
        )
        chosen = select(profiles, n=40)
        strata = {p["stratum"] for p in chosen}
        assert len(strata) >= 3, f"sample not varied enough: {strata}"

    def test_deterministic(self):
        profiles = [profile(f"p{i}", make_units(30)) for i in range(50)]
        a = [p["product_id"] for p in select(profiles, n=20)]
        b = [p["product_id"] for p in select(profiles, n=20)]
        assert a == b

    def test_no_duplicates(self):
        profiles = [profile(f"p{i}", make_units(30)) for i in range(80)]
        chosen = select(profiles, n=60)
        assert len({p["product_id"] for p in chosen}) == len(chosen)

    def test_handles_fewer_products_than_requested(self):
        profiles = [profile(f"p{i}", make_units(30)) for i in range(10)]
        assert len(select(profiles, n=60)) == 10


class TestOutputs:
    def test_writes_one_sheet_per_annotator(self, tmp_path):
        profiles = [profile(f"p{i}", make_units(30)) for i in range(10)]
        written = write_outputs(select(profiles, n=10), {}, ["a", "b", "c"], tmp_path)
        names = {p.name for p in written}
        assert {"annotation_a.csv", "annotation_b.csv", "annotation_c.csv"} <= names

    def test_stratum_hidden_from_annotators(self, tmp_path):
        """Knowing a product was picked as 'suspicious' would bias the rating."""
        profiles = [profile(f"p{i}", make_units(30)) for i in range(10)]
        write_outputs(select(profiles, n=10), {}, ["a"], tmp_path)
        with (tmp_path / "annotation_a.csv").open(encoding="utf-8") as f:
            header = next(csv.reader(f))
        assert "stratum" not in header
        assert "trust_rating_1_7" in header

    def test_strata_key_written_separately(self, tmp_path):
        profiles = [profile(f"p{i}", make_units(30)) for i in range(10)]
        write_outputs(select(profiles, n=10), {}, ["a"], tmp_path)
        key = tmp_path / "_strata_key_DO_NOT_SHOW_ANNOTATORS.csv"
        assert key.exists()
        with key.open(encoding="utf-8") as f:
            assert "stratum" in next(csv.reader(f))

    def test_rubric_written(self, tmp_path):
        profiles = [profile(f"p{i}", make_units(30)) for i in range(5)]
        write_outputs(select(profiles, n=5), {}, ["a"], tmp_path)
        text = (tmp_path / "RUBRIC.txt").read_text(encoding="utf-8")
        assert "NOT RATING THE PRODUCT" in text

    def test_rubric_separates_product_from_evidence(self):
        assert "YOU ARE NOT RATING THE PRODUCT" in RUBRIC
        assert "Krippendorff" in RUBRIC


class TestCorpusSourcesAreNotDuplicated:
    """
    REGRESSION. build_annotation_set carried its own CACHES list, and it drifted
    the moment a collector was added: flipkart_cache.jsonl landed 2026-07-30 and
    was never registered here, so the E5 sampler could not see 7,209 units.

    The cost was not slightly-wrong counts. Stratification is computed from
    n_units, so IN-PIGEON-KETTLE15 profiled at 27 units when it has 772 and
    landed in `obscure` -- the stratum for products nobody discusses -- and the
    Indian half of the corpus was effectively excluded from the validation set.
    """

    def test_load_corpus_uses_the_canonical_source_list(self):
        import inspect

        import src.eval.build_annotation_set as B

        assert not hasattr(B, "CACHES"), (
            "a second source list here is what caused the Flipkart drift; "
            "register collectors in src.data.audit.SOURCE_CACHES only"
        )
        assert "_load_corpus" in inspect.getsource(B.load_corpus)

    def test_every_source_on_disk_reaches_the_sampler(self):
        """
        Behavioural, not a source-text grep: whatever collectors have written
        caches, the sampler must see units from all of them. This is the check
        that would have failed during the week Flipkart was invisible.
        """
        from src.data.audit import DATA_ROOT, SOURCE_CACHES
        import src.eval.build_annotation_set as B

        on_disk = {s for s, f in SOURCE_CACHES.items() if (DATA_ROOT / f).exists()}
        if not on_disk:
            pytest.skip("no collector caches present in this checkout")

        seen = {u.get("source") for units in B.load_corpus().values() for u in units}
        assert on_disk <= seen, f"sampler cannot see {on_disk - seen}"
