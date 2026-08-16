"""
Tests for the Reddit backfill CLI's product-selection logic
(src/collect/reddit_backfill.py).

select_products() takes pre-fetched (product_id, n_units) counts and source
sets as plain data -- no database session -- so these run fully offline.
"""

from src.collect.reddit_backfill import select_products
from src.trust.constants import N_MIN


def test_refused_products_are_selected():
    counts = [("A", N_MIN - 1), ("B", N_MIN)]
    sources = {"A": {"amazon"}, "B": {"amazon", "youtube"}}
    assert select_products(counts, sources, refused=True, single_source=False) == ["A"]


def test_single_source_products_at_or_above_n_min_are_selected():
    counts = [("A", N_MIN), ("B", N_MIN)]
    sources = {"A": {"amazon"}, "B": {"amazon", "youtube"}}
    assert select_products(counts, sources, refused=False, single_source=True) == ["A"]


def test_a_refused_product_is_not_also_counted_as_single_source():
    """Below N_MIN the relevant gap is evidence volume, not source
    diversity -- a refused product must not be silently reclassified as
    'just needs a second platform' when it needs more of everything."""
    counts = [("A", N_MIN - 1)]
    sources = {"A": {"amazon"}}
    assert select_products(counts, sources, refused=False, single_source=True) == []
    assert select_products(counts, sources, refused=True, single_source=True) == ["A"]


def test_neither_flag_selects_nothing():
    counts = [("A", N_MIN - 1), ("B", N_MIN)]
    sources = {"A": {"amazon"}, "B": {"amazon"}}
    assert select_products(counts, sources, refused=False, single_source=False) == []


def test_both_flags_select_the_union():
    counts = [("A", N_MIN - 1), ("B", N_MIN), ("C", N_MIN)]
    sources = {"A": {"amazon"}, "B": {"amazon"}, "C": {"amazon", "youtube"}}
    got = select_products(counts, sources, refused=True, single_source=True)
    assert set(got) == {"A", "B"}
    assert "C" not in got


def test_a_product_missing_from_the_sources_map_is_not_selected():
    """A product with units but no matching row in the sources dict (should
    not happen in practice -- if it has >= N_MIN units it has at least one
    source) must not raise, and correctly fails the EXACTLY-one-source test
    rather than being miscounted as single-source."""
    counts = [("A", N_MIN)]
    got = select_products(counts, sources={}, refused=False, single_source=True)
    assert got == []


def test_two_source_products_are_never_selected_as_single_source():
    counts = [("A", N_MIN)]
    sources = {"A": {"amazon", "youtube", "reddit"}}
    assert select_products(counts, sources, refused=False, single_source=True) == []
