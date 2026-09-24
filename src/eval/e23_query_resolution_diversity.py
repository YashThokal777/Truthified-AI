"""
E23 -- query-resolution candidate diversity: /api/resolve's CURRENT
behaviour (post 2026-09-23 fix -- 2nd-review panel finding: searching
"raspberry pi" returned only one candidate).

REVISED 2026-09-23, same day: a live run of the fixed code against real
Amazon.in for "raspberry pi" (screenshot in session notes) surfaced only
TWO hits clearing the relevance bar at all -- one real board, one
accessory (a bare power-supply listing that carries no marker in
matcher.py's own _ACCESSORY_MARKERS). Direct panel feedback on that
screenshot: stop inferring the model from a thin search, ASK. Phase 2 was
rebuilt around that (src.api.services._family_clarify, reusing the
existing bare-brand clarify UI with model-name chips instead of category
ones) -- see that module's own section header for the full story. `main()`
below now also replays that exact live scenario and checks the endpoint
clarifies as designed, alongside the five diversity fixtures.

NOT LIVE DATA. This project had no opencli/browser access in the session
that wrote this script, so every query below is scored against a
SYNTHETIC but realistic Amazon.in results page -- titles shaped like real
listings (a handful of genuine variants, mixed with the kit/accessory
listings that in practice crowd a vague query's own results), not a live
capture. Treat every number this script prints as "what the current code
does to this fixture", not "what Amazon.in returns today" -- re-run this
project's actual /api/resolve against live queries (see REVIEW_GUIDE.md)
for the real figures before citing them in the report or the panel deck.

WHY NO "BEFORE" NUMBER IS COMPUTED HERE
    The pre-fix behaviour is not re-derived by monkeypatching the current
    code's internals back to their old values -- tried, and dropped: the
    constants this fix changed are consumed through THREE different
    binding styles across services.py/collection.py/demo.py (a plain
    `from x import y` copies the value at import time; a module-qualified
    call like `D.mint_ephemeral_product` re-reads the source module's
    current attribute; a function's own internal global lookup does too),
    so patching the wrong one silently no-ops instead of erroring, and a
    silently-wrong "before" number would be worse than none. The actual
    before/after delta for THIS bug is not in doubt: it is the diff of
    src/api/services.py in this commit (_RESOLVE_SEARCH_DEPTH 6->20,
    _RESOLVE_MAX_CANDIDATES 3->8, _clean_candidate_title's max_words 8->12)
    plus demo.mint_ephemeral_product gaining check_existing, and the
    conversation that produced this commit already ran the pre-fix code
    against this exact "raspberry pi" fixture and got 1 candidate. This
    script's job going forward is different: a repeatable regression check
    on the CURRENT and FUTURE state, not a one-time historical comparison.

METRICS, PER QUERY
    n_candidates   -- what /api/resolve actually returns
    n_distinct     -- distinct (brand, model, tier) signatures among them
                      (src.api.services._distinct_model_signature_count --
                      the same diagnostic Phase 2's own expansion gate
                      uses, so this script measures with the production
                      code's own yardstick, not a second one)
    n_accessories  -- candidates whose title carries an accessory marker
                      (matcher.accessory_markers) -- a rough "junk that
                      took a slot" count, not a claim every one is wrong
                      to show (a legitimate kit bundle can carry one too)

Run:  python -m src.eval.e23_query_resolution_diversity
      python -m src.eval.e23_query_resolution_diversity --save
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

OUT_PATH = Path(__file__).resolve().parents[2] / "data" / "eval" / "e23_query_resolution_diversity.json"

# ------------------------------------------------------------------ fixtures
#
# Each entry: (query, [(title, asin), ...]) -- a synthetic but realistic
# Amazon.in results PAGE for that query (see module docstring). Covers the
# demo's own Indian-market targets (boAt, Noise -- see this repo's own
# memory on why the demo panel searches these) and the reported Raspberry
# Pi case, plus a couple of others in the same "bare family name" shape.
_FIXTURES: list[tuple[str, list[tuple[str, str]]]] = [
    ("raspberry pi", [
        ("Raspberry Pi 5 8GB Model B Development Board", "B0PI5A8GB0"),
        ("Robocraze Raspberry Pi 5 Starter Kit with Case Heatsink and Fan", "B0PI5KIT001"),
        ("Quimat Raspberry Pi 5 Complete Kit with Cooling Case and Power Supply", "B0PI5KIT002"),
        ("Raspberry Pi 5 Official Case Black/Grey", "B0PI5CASE01"),
        ("Raspberry Pi 4 Power Supply USB-C 5.1V 3A Adapter", "B0PI4PSU001"),
        ("Raspberry Pi Camera Module 3 for Raspberry Pi 4/5", "B0PICAM0003"),
        ("Vilros Raspberry Pi 4 Heatsink Cooling Fan Kit", "B0PIFANKIT1"),
        ("MicroSD Card 32GB for Raspberry Pi Boards Class 10", "B0PISDCARD1"),
        ("Raspberry Pi 5 4GB Model B Development Board", "B0PI5A4GB0"),
        ("Raspberry Pi 4 Model B 8GB RAM Board", "B0PI4A8GB0"),
        ("Raspberry Pi 400 All-in-One Keyboard Computer", "B0PI400X001"),
        ("Raspberry Pi Zero 2 W Board", "B0PIZERO2W1"),
        ("Raspberry Pi Pico 2 Microcontroller Board", "B0PIPICO2X1"),
    ]),
    ("boat rockerz", [
        ("Boat Rockerz 255 Pro+ Bluetooth Neckband", "B0BOATR255P"),
        ("Boat Rockerz 255 Pro+ Carry Case", "B0BOATCASE1"),
        ("Boat Rockerz 235v2 Bluetooth Neckband", "B0BOATR235V"),
        ("Boat Rockerz 450 Wireless Headphones", "B0BOATR450X"),
        ("Boat Rockerz 510 Wireless Headphones", "B0BOATR510X"),
        ("Replacement Eartips for Boat Rockerz Neckbands", "B0BOATTIPS1"),
    ]),
    ("noise colorfit", [
        ("Noise ColorFit Pro 5 Smart Watch", "B0NOISEPRO5"),
        ("Noise ColorFit Pulse 3 Smart Watch", "B0NOISEPUL3"),
        ("Noise ColorFit Icon 2 Smart Watch", "B0NOISEICN2"),
        ("Strap for Noise ColorFit Smart Watches (Universal)", "B0NOISESTRP"),
        ("Noise ColorFit Pro 5 Screen Protector (2-Pack)", "B0NOISESCRN"),
    ]),
    ("jbl flip", [
        ("JBL Flip 6 Portable Bluetooth Speaker", "B0JBLFLIP6X"),
        ("JBL Flip 5 Portable Bluetooth Speaker", "B0JBLFLIP5X"),
        ("Silicone Carry Case for JBL Flip 6", "B0JBLFLPCSE"),
        ("JBL Flip Essential 2 Portable Speaker", "B0JBLFLPES2"),
    ]),
    ("iphone", [
        ("Apple iPhone 17 (128GB) - Black", "B0IPHONE17X"),
        ("Apple iPhone 17 Pro (256GB) - Titanium", "B0IPHONE17P"),
        ("Spigen Case for iPhone 17", "B0IPHONCASE"),
        ("Apple iPhone 16 (128GB) - Blue", "B0IPHONE16X"),
        ("Apple 20W USB-C Power Adapter for iPhone", "B0IPHONEPSU"),
        ("Tempered Glass Screen Protector for iPhone 17", "B0IPHONGLAS"),
    ]),
]


def _fetch_preview_stub(url: str, title_fallback: Optional[str] = None) -> dict:
    return {"available": True, "title": title_fallback, "image_url": None,
            "price": None, "source_url": url}


def _run_one(client, query: str, hits: list[tuple[str, str]], monkeypatch) -> dict:
    """
    REVISED 2026-09-23 (second Phase 2 revision): a bare family query with
    >= 2 real distinct results now ALWAYS clarifies -- see
    src.api.services._live_family_clarify's own docstring -- so
    /api/resolve's own `candidates` list is empty for every fixture below
    by design, not a regression. What this now measures instead:

    n_relevant       -- how many of Amazon's own hits clear
                        _CANDIDATE_MIN_RELEVANCE at all (computed directly,
                        the SAME filter /api/resolve itself applies)
    n_distinct       -- distinct (brand, model, tier) signatures among the
                        relevant hits (src.api.services._distinct_model_
                        signature_count -- diagnostic only, same yardstick
                        the codebase itself uses)
    n_accessories    -- relevant hits whose title carries an accessory
                        marker (matcher.accessory_markers)
    clarifies        -- did /api/resolve actually return a clarify step
    chip_labels      -- what it offered, if so (should read like real,
                        distinct products, not "Kit"/"Case"/"Power Supply")
    """
    from src.resolve import matcher

    # No LLM key configured for this run -- measures the live-results path
    # (_live_family_clarify) alone, which needs no LLM call to trust. The
    # curated/LLM fallback path is exercised separately, in
    # tests/test_api.py::TestResolveFamilyClarify, with controlled inputs.
    monkeypatch.setattr("src.intelligence.gemini.api_key", lambda: None)
    monkeypatch.setattr("src.collect.amazon_in_opencli.search_amazon_in", lambda q: hits)
    monkeypatch.setattr("src.resolve.link_preview.fetch_preview", _fetch_preview_stub)

    from src.api.services import (_CANDIDATE_MIN_RELEVANCE, _KNOWN_BRANDS,
                                   _candidate_relevance, _distinct_model_signature_count)

    relevant_titles = [t for t, _asin in hits
                        if _candidate_relevance(query, t) >= _CANDIDATE_MIN_RELEVANCE]
    n_distinct = _distinct_model_signature_count(relevant_titles, _KNOWN_BRANDS)
    n_accessories = sum(1 for t in relevant_titles if matcher.accessory_markers(t))

    r = client.get("/api/resolve", params={"q": query})
    body = r.json()
    clarifies = "clarify" in body
    chip_labels = [c["label"] for c in body["clarify"]["chips"]] if clarifies else []

    return {"n_relevant": len(relevant_titles), "n_distinct": n_distinct,
            "n_accessories": n_accessories, "clarifies": clarifies, "chip_labels": chip_labels}


# The exact hits observed live (screenshot, 2026-09-23) for "raspberry pi"
# after the Phase 1 fix alone -- Amazon's own ranking, not a synthetic
# guess. One real board, one accessory. This is what Phase 2's clarify
# step exists to replace.
_LIVE_OBSERVED_RASPBERRY_PI = [
    ("Official Raspberry Pi 5 1GB RAM | Quad Core Single Board Computer", "B0LIVEPI5X"),
    ("Official Raspberry Pi 5 27W USB-C Power Supply | 5.1V 5A PD", "B0LIVEPI5P"),
]


def _run_clarify_check(client, monkeypatch) -> dict:
    monkeypatch.setattr("src.intelligence.gemini.api_key", lambda: None)
    monkeypatch.setattr("src.collect.amazon_in_opencli.search_amazon_in",
                         lambda q: _LIVE_OBSERVED_RASPBERRY_PI)
    monkeypatch.setattr("src.resolve.link_preview.fetch_preview", _fetch_preview_stub)

    r = client.get("/api/resolve", params={"q": "raspberry pi"})
    body = r.json()
    clarifies = "clarify" in body
    return {"clarifies": clarifies,
            "chip_labels": [c["label"] for c in body["clarify"]["chips"]] if clarifies else []}


def run(save: bool) -> list[dict]:
    import pytest
    from fastapi.testclient import TestClient

    from src.api.main import build_app
    from src.resolve import identity_cache

    client = TestClient(build_app())
    scratch = OUT_PATH.parent / ".e23_identity_cache_scratch.jsonl"
    rows = []
    for query, hits in _FIXTURES:
        with pytest.MonkeyPatch.context() as mp:
            # Isolated from the real, persistent identity cache -- same
            # reason tests/conftest.py's own _no_persistent_identity_cache_
            # in_tests fixture exists: this script must never write
            # synthetic entries into data/product_identity_cache.jsonl,
            # the file the actual running app also reads.
            mp.setattr(identity_cache, "CACHE_PATH", scratch)
            result = _run_one(client, query, hits, mp)
        rows.append({"query": query, **result})

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(identity_cache, "CACHE_PATH", scratch)
        clarify_check = _run_clarify_check(client, mp)
    scratch.unlink(missing_ok=True)

    print(f"{'query':<18} {'n_relevant':>10} {'n_distinct':>11} {'n_accessories':>14} {'clarifies':>10}")
    print("-" * 68)
    for row in rows:
        print(f"{row['query']:<18} {row['n_relevant']:>10} "
              f"{row['n_distinct']:>11} {row['n_accessories']:>14} {str(row['clarifies']):>10}")
        if row["clarifies"]:
            print(f"  chips: {', '.join(row['chip_labels'])}")

    print(f"\nLive-observed 'raspberry pi' (1 board + 1 accessory) clarifies: "
          f"{clarify_check['clarifies']}")
    if clarify_check["clarifies"]:
        print(f"  chips: {', '.join(clarify_check['chip_labels'])}")

    if save:
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(
            json.dumps({"diversity_fixtures": rows, "live_observed_clarify_check": clarify_check},
                       indent=2),
            encoding="utf-8")
        print(f"\nSaved to {OUT_PATH}")

    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true",
                         help=f"write results to {OUT_PATH}")
    args = parser.parse_args()
    run(save=args.save)
