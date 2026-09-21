"""
src/resolve/identity_cache.py -- cross-phrasing product identity.

CACHE_PATH isolation is already handled by conftest.py's autouse
_no_persistent_identity_cache_in_tests fixture; this file exercises the
module directly rather than mocking similarity(), so it's really testing
the real live-measured numbers the module's own docstring cites.
"""

import json
from datetime import datetime, timedelta, timezone

from src.resolve import identity_cache as C


class TestFindExisting:
    def test_empty_registry_is_a_miss(self):
        assert C.find_existing("poco x5 pro") is None

    def test_empty_query_is_a_miss(self):
        C.remember("LIVE-poco-x5-pro", "poco x5 pro")
        assert C.find_existing("") is None
        assert C.find_existing(None) is None

    def test_an_exact_repeat_is_found(self):
        C.remember("LIVE-poco-x5-pro", "poco x5 pro")
        assert C.find_existing("poco x5 pro") == ("LIVE-poco-x5-pro", "poco x5 pro")

    def test_the_real_reported_case_is_found(self):
        """A confirmed candidate pick stores the real Amazon.in title
        ('X5 Pro 5G ...'), not the user's typed words -- a later, more
        specific query for the same phone must reuse it. Live-measured
        similarity for this exact pair is 0.90, comfortably above the
        0.82 bar."""
        C.remember("LIVE-x5-pro-5g-horizon-blue-256-gb-8-gb-ram",
                   "X5 Pro 5G (Horizon Blue, 256 GB) (8 GB RAM)")
        assert C.find_existing("Xiaomi poco x5 pro") == (
            "LIVE-x5-pro-5g-horizon-blue-256-gb-8-gb-ram",
            "X5 Pro 5G (Horizon Blue, 256 GB) (8 GB RAM)")

    def test_a_different_tier_is_not_merged(self):
        """matcher.similarity's own model-tier veto applies for free --
        live-measured 0.40 for this pair, well below the bar."""
        C.remember("LIVE-galaxy-s24-ultra", "Galaxy S24 Ultra")
        assert C.find_existing("Galaxy S24") is None

    def test_an_unrelated_product_is_not_merged(self):
        C.remember("LIVE-sony-wh-1000xm5", "Sony WH-1000XM5")
        assert C.find_existing("poco x5 pro") is None

    def test_an_entry_past_the_ttl_is_not_matched(self):
        stale = datetime.now(timezone.utc) - timedelta(seconds=C.LIVE_CACHE_TTL_S + 60)
        C.CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with C.CACHE_PATH.open("w", encoding="utf-8") as f:
            f.write(json.dumps({"product_id": "LIVE-poco-x5-pro", "title": "poco x5 pro",
                                "minted_at": stale.isoformat()}) + "\n")
        assert C.find_existing("poco x5 pro") is None

    def test_a_malformed_row_is_skipped_not_raised(self):
        C.CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with C.CACHE_PATH.open("w", encoding="utf-8") as f:
            f.write('{"product_id": "LIVE-x", "title": "x"}\n')  # no minted_at
            f.write("not even json\n")
        assert C.find_existing("poco x5 pro") is None

    def test_the_best_of_several_candidates_wins(self):
        C.remember("LIVE-weak", "Some Other Phone")
        C.remember("LIVE-strong", "poco x5 pro")
        assert C.find_existing("poco x5 pro") == ("LIVE-strong", "poco x5 pro")


class TestRemember:
    def test_writes_a_row_that_find_existing_can_read_back(self):
        C.remember("LIVE-test-1", "Test Product 1")
        rows = [json.loads(l) for l in C.CACHE_PATH.open(encoding="utf-8")]
        assert any(r["product_id"] == "LIVE-test-1" and r["title"] == "Test Product 1"
                  for r in rows)

    def test_remembering_the_same_id_again_refreshes_it_in_place(self):
        C.remember("LIVE-test-1", "Test Product 1")
        C.remember("LIVE-test-1", "Test Product 1")
        rows = [json.loads(l) for l in C.CACHE_PATH.open(encoding="utf-8")]
        assert sum(1 for r in rows if r["product_id"] == "LIVE-test-1") == 1

    def test_never_raises_when_the_cache_path_is_unusable(self, monkeypatch):
        # A plain FILE standing where a directory needs to be created --
        # mkdir(parents=True) must fail, and both remember and
        # find_existing must degrade rather than raise.
        C.CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        blocker = C.CACHE_PATH.parent / "blocker"
        blocker.write_text("x")
        monkeypatch.setattr(C, "CACHE_PATH", blocker / "unreachable.jsonl")
        C.remember("LIVE-x", "X")
        assert C.find_existing("X") is None
