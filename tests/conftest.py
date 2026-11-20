"""
Suite-wide fixtures.
"""

import os
from datetime import datetime, timedelta, timezone

import pytest

from src.preprocess.schema import OpinionUnit

# The optional local models (src/intelligence/local_models.py) stay off for
# the whole suite: loading ~3 GB of weights would make every assess-path test
# slow and dependent on what happens to be downloaded. Tests of those
# features inject small fakes; src/eval/ml_smoke.py exercises the real ones.
os.environ["TRUTHIFIED_LOCAL_ML"] = "off"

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


@pytest.fixture(autouse=True, scope="session")
def _no_live_expert_reviews_in_tests(tmp_path_factory):
    """
    src/collect/expert_reviews.py fetches review articles over plain HTTP
    (its search and browser fallback go through web_specs, already stubbed
    above) -- never in tests. fetch_html returns nothing and the cache is a
    throwaway file, never the real data/expert_reviews_cache.jsonl.
    tests/test_expert_reviews.py passes its own fetch/search functions to
    exercise the pipeline.
    """
    from src.collect import expert_reviews

    originals = (expert_reviews.fetch_html, expert_reviews.CACHE_PATH)
    expert_reviews.fetch_html = lambda *a, **k: ""
    expert_reviews.CACHE_PATH = tmp_path_factory.mktemp("expert_reviews") / "cache.jsonl"
    yield
    expert_reviews.fetch_html, expert_reviews.CACHE_PATH = originals


@pytest.fixture(autouse=True, scope="session")
def _no_background_or_wiki_lookups_in_tests(tmp_path_factory):
    """
    Two more network paths added 2026-09-24, both off for the whole suite:
      - src.api.research's background expert-review prefetch, which every
        finished assessment would otherwise start in a worker thread that
        outlives the test that triggered it;
      - src.collect.wiki_facts (Wikipedia / Wikidata over plain HTTP) --
        its one network function returns nothing and its cache is a
        throwaway file, never the real data/wiki_facts_cache.jsonl.
    tests/test_wiki_facts.py and tests/test_product_score.py switch each
    back on locally with fakes.
    """
    from src.api import research
    from src.collect import wiki_facts

    originals = (research.PREFETCH_ENABLED, wiki_facts.http_json, wiki_facts.CACHE_PATH)
    research.PREFETCH_ENABLED = False
    wiki_facts.http_json = lambda *a, **k: None
    wiki_facts.CACHE_PATH = tmp_path_factory.mktemp("wiki_facts") / "cache.jsonl"
    yield
    research.PREFETCH_ENABLED, wiki_facts.http_json, wiki_facts.CACHE_PATH = originals


@pytest.fixture(autouse=True, scope="session")
def _no_live_amazon_listing_in_tests(tmp_path_factory):
    """
    The product page's photo gallery (src.api.product_profile.build_images)
    opens the Amazon.in listing through amazon_in_opencli -- never in tests.
    Every OpenCLI browser command fails the way it does when OpenCLI isn't
    connected, so callers take their own degrade path, and the spec/gallery
    cache is a throwaway file, never the real data/amazon_specs_cache.jsonl.
    Tests that exercise collection patch _fetch_reviews_page /
    search_amazon_in themselves, above this layer.
    """
    from src.collect import amazon_in_opencli, amazon_specs_cache

    def _refuse(*a, **k):
        raise amazon_in_opencli.OpenCliError("live OpenCLI is disabled in tests")

    originals = (amazon_in_opencli._browser_cmd, amazon_specs_cache.CACHE_PATH)
    amazon_in_opencli._browser_cmd = _refuse
    amazon_specs_cache.CACHE_PATH = tmp_path_factory.mktemp("amazon_specs") / "cache.jsonl"
    yield
    amazon_in_opencli._browser_cmd, amazon_specs_cache.CACHE_PATH = originals


@pytest.fixture(autouse=True, scope="session")
def _no_live_llm_calls_in_tests():
    """
    Nothing in this suite may reach a real LLM provider, ever, regardless of
    which module calls src.intelligence.gemini.api_key/generate_json --
    same "block by default, whichever module imports it" rule
    _no_live_collection_in_tests already applies to the three collectors.

    Added 2026-09-23 alongside /api/resolve's own family-lineup fallback
    (src.api.services._expand_family_candidates), the first LLM caller a
    plain, unmocked /api/resolve test can reach without the test itself
    being about LLM behaviour. That function imports api_key/generate_json
    freshly from this module INSIDE the function body (same lazy-import
    style resolve()'s own search_amazon_in/OpenCliError imports use), so
    patching the attribute here is observed by it. product_specs.py and
    llm_summary.py instead do `from src.intelligence.gemini import
    api_key, ...` at their OWN module level, binding their own separate
    name -- patching gemini.api_key here does NOT reach those; they stay
    protected exactly as before, by their own test files' explicit
    per-test `patch("src.intelligence.product_specs.any_api_key", ...)` calls.

    api_key() forced to None (not a network stub) so any caller's own "not
    configured" branch runs exactly as it would with no key in the
    environment. A test that specifically wants to exercise the
    LLM-configured path for a lazy-import caller overrides this LOCALLY
    with unittest.mock.patch/monkeypatch, which layers on top of this
    fixture's patch and is restored back to it (never to a real key) when
    that test ends.
    """
    from src.intelligence import gemini

    names = ("api_key", "_groq_api_key", "_anthropic_api_key", "_openai_api_key")
    originals = {n: getattr(gemini, n) for n in names}
    # All four, not just Gemini's: callers gate on gemini.any_api_key(), so a
    # real GROQ/ANTHROPIC/OPENAI key in a developer's .env must not reach a
    # provider either.
    for n in names:
        setattr(gemini, n, lambda: None)
    yield
    for n, fn in originals.items():
        setattr(gemini, n, fn)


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
def _no_live_searxng_or_resolve_cache_in_tests(tmp_path):
    """
    src/resolve/fast_search.py never reaches a real SearXNG instance or a
    real Amazon.in product page in tests (SEARXNG_URL from the real .env
    would otherwise be picked up), and
    its query/preview caches are per-test throwaway files: /api/resolve tests
    monkeypatch search_amazon_in / fetch_preview with different results for
    the same query, and a cached hit from an earlier test would hide them.
    """
    from src.resolve import fast_search

    fast_search.AMAZON_HTTP_SEARCH = False
    originals = (fast_search._searxng_url, fast_search._fetch_listing_http,
                 fast_search.SEARCH_CACHE_PATH, fast_search.PREVIEW_CACHE_PATH,
                 fast_search.LISTING_CACHE_PATH)
    fast_search._searxng_url = lambda: None
    fast_search._fetch_listing_http = lambda asin: None
    fast_search.SEARCH_CACHE_PATH = tmp_path / "resolve_search_cache.jsonl"
    fast_search.PREVIEW_CACHE_PATH = tmp_path / "resolve_preview_cache.jsonl"
    fast_search.LISTING_CACHE_PATH = tmp_path / "resolve_listing_cache.jsonl"
    yield
    (fast_search._searxng_url, fast_search._fetch_listing_http,
     fast_search.SEARCH_CACHE_PATH, fast_search.PREVIEW_CACHE_PATH,
     fast_search.LISTING_CACHE_PATH) = originals
    fast_search.AMAZON_HTTP_SEARCH = True


@pytest.fixture(autouse=True)
def _verdict_cache_in_tmp(tmp_path):
    """src/intelligence/verdict.py's cache is a per-test throwaway file and
    its in-memory state starts empty, so no test sees another's verdict."""
    from src.intelligence import verdict

    original = verdict.CACHE_PATH
    verdict.CACHE_PATH = tmp_path / "verdict_cache.jsonl"
    verdict._MEM.clear(); verdict._JOBS.clear(); verdict._FAILED.clear()
    yield
    verdict.CACHE_PATH = original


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


@pytest.fixture(autouse=True, scope="session")
def _similar_products_store_in_tmp(tmp_path_factory):
    """The insights endpoint records every product it sees for the
    "similar products" k-NN (src/intelligence/similar_products.py). Tests
    must never append to the real data/product_profiles.jsonl."""
    from src.intelligence import similar_products

    original = similar_products.STORE
    similar_products.STORE = tmp_path_factory.mktemp("profiles") / "product_profiles.jsonl"
    yield
    similar_products.STORE = original


@pytest.fixture(autouse=True, scope="session")
def _no_live_tavily_in_tests():
    """Tavily (src.collect.expert_reviews.tavily_search) spends the free
    monthly credits -- never from a test, even with TAVILY_API_KEY in .env.
    tests/test_expert_reviews.py patches tavily_search itself where needed."""
    from src.collect import expert_reviews

    original = expert_reviews._tavily_key
    expert_reviews._tavily_key = lambda: None
    yield
    expert_reviews._tavily_key = original
