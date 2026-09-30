"""
GOLDEN: the Trust Score must not move.

The E19 held-out protocol freezes every factor, weight and threshold, and
everything built alongside the score since (Research tab, product profile,
Product Score, speed work) is meant to be display-only or pure plumbing.
This pins the full pipeline's output -- collection stubbed, every real
model and factor running -- to the values recorded on 2026-09-24, before
that work started. A change here is a change to the score itself: it needs
its own protocol amendment, not a test update.
"""

from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from src.preprocess.schema import OpinionUnit

_PRAISE = ["absolutely love it, the battery easily lasts two days", "best purchase this year, camera is superb",
           "amazing display and really smooth performance", "excellent build quality, feels premium",
           "fantastic value, would happily buy again"]
_COMPLAINTS = ["terrible, it broke after a week of normal use", "awful battery, dies before lunch every day",
               "the camera is blurry and disappointing", "keeps overheating and lagging, regret buying it",
               "poor build, the frame cracked on a small drop"]


def _units(source, texts, n, start_day=0):
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return [OpinionUnit(text=f"({source} {i}) {texts[i % len(texts)]}", source=source,
                        timestamp=base + timedelta(days=start_day + i * 9),
                        author_hash=f"{source}golden{i:04d}".ljust(64, "0"),
                        rating=(5.0 if texts is _PRAISE else 1.0) if source == "amazon" else None,
                        product_id="GOLDEN", source_url=f"https://example.test/{source}/{i}",
                        fabrication_prob=0.0)
            for i in range(n)]


def _score(product_id, title):
    from src.api import services

    services._ASSESS_CACHE.clear()
    _units_, result = services._assess(product_id, title)
    factors = {f["key"]: (None if f["value"] is None else round(f["value"], 6))
               for f in services._product_payload(product_id, title, _units_, result)["factors"]}
    return round(result["trust_score"], 6), result["band"], factors


def test_canned_evidence():
    """tests/conftest.py's canned units -- three sources, agreeing."""
    assert _score("GOLDEN-A", "Apple iPhone 17 (256 GB) - Black") == (
        81.67508, "Strong",
        {"f1": 1.0, "f2": 0.487288, "f3": None, "f4": None, "f5": 1.0, "f6": 0.41912})


def test_sources_that_disagree():
    """Amazon.in all praise, Reddit all complaints -- exercises f4."""
    with patch("src.collect.amazon_in_live.ensure_amazon_in_collected",
               lambda *a, **k: _units("amazon", _PRAISE, 15)), \
         patch("src.collect.reddit_live.ensure_reddit_collected",
               lambda *a, **k: _units("reddit", _COMPLAINTS, 15, start_day=3)), \
         patch("src.collect.youtube_live.ensure_youtube_collected", lambda *a, **k: ([], {})):
        got = _score("GOLDEN-B", "boAt Airdopes 141 TWS Earbuds")
    assert got == GOLDEN_DISAGREE


GOLDEN_DISAGREE = (57.166275, "Mixed",
                   {"f1": 1.0, "f2": 0.457163, "f3": None, "f4": 0.061845, "f5": 1.0, "f6": 0.382982})
