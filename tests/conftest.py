"""
Suite-wide fixtures.
"""

import pytest


@pytest.fixture(autouse=True, scope="session")
def _no_live_reddit_in_tests():
    """
    Nothing in this suite may trigger a live OpenCLI/Agent Reach collection,
    ever, regardless of which test imports what.

    demo.py's _to_opinion_units already takes live_reddit=False for exactly
    this reason wherever it is called directly (see tests/test_api.py). But
    src/api/main.py's _assess() is reached via TestClient HTTP calls in that
    same file, and it is a route handler -- a query-string flag for "skip
    live collection" has no business leaking into the public API contract
    just to make it testable. Patching the one function that actually reaches
    the network is the boundary that covers both call paths at once.
    """
    from src.collect import reddit_live

    original = reddit_live.ensure_reddit_collected
    reddit_live.ensure_reddit_collected = lambda *a, **k: 0
    yield
    reddit_live.ensure_reddit_collected = original
