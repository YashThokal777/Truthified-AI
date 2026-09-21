"""
Suite-wide fixtures.
"""

from datetime import datetime, timedelta, timezone

import pytest

from src.preprocess.schema import OpinionUnit

# Ten distinct, review-like sentences reused (with a per-source prefix so
# text never collides ACROSS sources -- demo._dedup_by_text works on text
# content, and three sources cycling the same ten strings verbatim would
# collapse to ten total units instead of thirty) to build realistic-enough
# canned evidence for any test that exercises the assess path.
_TEMPLATES = [
    "the battery lasts about two days on a full charge in normal use",
    "sound quality is decent for the price, bass is a bit weak",
    "comfortable to wear for long sessions, no ear fatigue",
    "connectivity drops occasionally when walking away from the phone",
    "arrived quickly and packaging was solid",
    "call quality is clear, no complaints there",
    "build feels a bit plasticky but nothing broke yet",
    "price is fair compared to similar products",
    "had to return the first one, replacement works fine",
    "would recommend to a friend looking for a budget option",
]


def fake_units(source: str, n: int = 10, product_id: str = "TEST") -> list[OpinionUnit]:
    """
    `n` realistic canned units for one source. The default (10 per source,
    called for all three) clears compute_trust_score's refusal gate
    (N_MIN=20 total, >=10 in at least one source) so most tests exercise the
    scored path by default; a test that wants a refusal or a 404 overrides
    the relevant collector patch locally with a smaller/empty list.
    """
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return [
        OpinionUnit(
            text=f"({source} review {i}) {_TEMPLATES[i % len(_TEMPLATES)]}",
            source=source, timestamp=base + timedelta(days=i * 11),
            author_hash=f"{source}author{i:04d}".ljust(64, "0"),
            rating=3.0 + (i % 3), product_id=product_id,
            source_url=f"https://example.test/{source}/{i}",
            # heuristic_fabrication legitimately flags this fixture's own
            # predictability (evenly-spaced timestamps, a handful of reused
            # templates) as suspicious -- pre-set rather than left for that
            # heuristic to infer, since these tests exercise the SCORING
            # pipeline, not f1's own detector (see test_credibility.py /
            # the heuristic's own test file for that).
            fabrication_prob=0.0,
        )
        for i in range(n)
    ]


@pytest.fixture(autouse=True, scope="session")
def _no_live_collection_in_tests():
    """
    Nothing in this suite may trigger a live OpenCLI/Agent Reach collection or
    a live YouTube API call, ever, regardless of which test imports what.

    Returns canned units rather than a bare no-op: every assessment collects
    live now (there is no database to fall back to), so returning nothing
    would 404 every single test that exercises the assess path instead of
    just skipping network access the way the old no-op did. A test that
    specifically wants a refusal or a 404 overrides one or more of these
    three patches locally with monkeypatch.
    """
    from src.collect import amazon_in_live, reddit_live, youtube_live

    originals = (reddit_live.ensure_reddit_collected,
                 amazon_in_live.ensure_amazon_in_collected,
                 youtube_live.ensure_youtube_collected)
    reddit_live.ensure_reddit_collected = lambda *a, **k: fake_units("reddit")
    amazon_in_live.ensure_amazon_in_collected = lambda *a, **k: fake_units("amazon")
    youtube_live.ensure_youtube_collected = lambda *a, **k: (fake_units("youtube"), {})
    yield
    (reddit_live.ensure_reddit_collected, amazon_in_live.ensure_amazon_in_collected,
     youtube_live.ensure_youtube_collected) = originals


@pytest.fixture(autouse=True, scope="session")
def _no_live_collection_cache_in_tests():
    """
    Nothing in this suite may open a real Postgres connection via
    src/db/collection_cache.py::get_or_refresh, ever.

    get_or_refresh added a persistent 24h cache in front of the three
    ensure_*_collected patches above (2026-09-05) -- collect_live_units and
    _assess_events both import it fresh, per call, from
    src.db.collection_cache, so patching the module attribute here is
    observed exactly the same way _no_live_collection_in_tests' patches
    already are. Forced to always-miss (`collect_fn()` called directly, its
    result returned uncached) rather than skipped/no-op, so every existing
    test still exercises the real collection+scoring pipeline through the
    canned units above -- only the persistence layer is bypassed. Without
    this, every test that reaches the assess path would need a real,
    reachable Postgres just to run, which tests/test_api.py's own module
    docstring explicitly promises is never required.

    A test that specifically wants to exercise the cache itself (hits,
    misses, staleness, merging) lives in tests/test_collection_cache.py and
    tests/test_demo.py, which patch src.db.collection_cache.get_or_refresh
    directly rather than relying on this fixture's always-miss behaviour.
    """
    from src.db import collection_cache

    original = collection_cache.get_or_refresh
    collection_cache.get_or_refresh = lambda product_id, source, collect_fn: collect_fn()
    yield
    collection_cache.get_or_refresh = original


@pytest.fixture(autouse=True, scope="session")
def _no_live_web_specs_in_tests(tmp_path_factory):
    """
    src/collect/web_specs.py searches Google and opens pages through the
    OpenCLI browser bridge -- never in tests. Both network entry points
    return nothing, so the spec chain falls through exactly as a real miss
    would, and the cache points at a throwaway file, never the real
    data/web_specs_cache.jsonl. tests/test_web_specs.py monkeypatches these
    per test to exercise the chain itself.
    """
    from src.collect import web_specs

    originals = (web_specs.google_search, web_specs._fetch_page, web_specs.CACHE_PATH)
    web_specs.google_search = lambda *a, **k: []
    web_specs._fetch_page = lambda *a, **k: ""
    web_specs.CACHE_PATH = tmp_path_factory.mktemp("web_specs") / "cache.jsonl"
    yield
    web_specs.google_search, web_specs._fetch_page, web_specs.CACHE_PATH = originals


@pytest.fixture(autouse=True)
def _no_persistent_identity_cache_in_tests(tmp_path):
    """
    src/resolve/identity_cache.py persists to data/product_identity_cache.jsonl
    so a later, differently-phrased query can find an earlier mint -- never
    the real file in tests: this suite mints many ephemeral products with
    generic, similar-sounding titles ("Test Earbuds", "Test Wireless
    Earbuds", "Some Product", ...) across many files, and confident
    fuzzy-matches between UNRELATED tests would make mint_ephemeral_product
    silently return a stale product_id from a previous test instead of a
    fresh one -- exactly the kind of cross-contamination every other
    autouse fixture in this file exists to prevent for its own cache.
    """
    from src.resolve import identity_cache

    original = identity_cache.CACHE_PATH
    identity_cache.CACHE_PATH = tmp_path / "product_identity_cache.jsonl"
    yield
    identity_cache.CACHE_PATH = original


@pytest.fixture(autouse=True)
def _clear_assess_cache():
    """
    src/api/services.py's _ASSESS_CACHE is process-wide (see its own docstring
    -- it exists so one page view's several HTTP requests collect live only
    once) and this suite runs many tests against the same product_id/title
    pairs with a different monkeypatched collector each time. Without this,
    a later test would silently get an earlier test's canned units back out
    of the cache instead of the ones it just patched in.
    """
    try:
        from src.api import services as api_services
    except ImportError:
        yield
        return
    api_services._ASSESS_CACHE.clear()
    yield
    api_services._ASSESS_CACHE.clear()
