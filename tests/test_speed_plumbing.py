"""
The 2026-09-24 speed work: one-at-a-time browser bridge, pacing only after
page loads, model warm-up, longer caches, per-stage timings. None of it may
change what gets scored -- tests/test_trust_golden.py pins that; this file
checks the plumbing itself.
"""

import importlib.util
import json
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from src.collect import bridge_lock


class TestBridgeLock:
    def test_jobs_never_overlap(self):
        spans = []

        @bridge_lock.one_browser_job()
        def job():
            start = time.perf_counter()
            time.sleep(0.05)
            spans.append((start, time.perf_counter()))

        threads = [threading.Thread(target=job) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        spans.sort()
        assert len(spans) == 4
        assert all(a_end <= b_start for (_, a_end), (b_start, _) in zip(spans, spans[1:]))

    def test_reentrant_in_one_thread(self):
        @bridge_lock.one_browser_job()
        def inner():
            return "inner"

        @bridge_lock.one_browser_job()
        def outer():
            return inner()

        assert outer() == "inner"

    def test_busy_degrades_the_way_each_caller_expects(self):
        class Busy(RuntimeError):
            pass

        @bridge_lock.one_browser_job(busy_error=Busy, wait_s=0.05)
        def raises():
            return "ran"

        @bridge_lock.one_browser_job(on_busy=lambda *a, **k: "fallback", wait_s=0.05)
        def never_raises():
            return "ran"

        held, release = threading.Event(), threading.Event()

        def hold():
            with bridge_lock.browser_turn():
                held.set()
                release.wait(2)

        t = threading.Thread(target=hold)
        t.start()
        held.wait(2)
        try:
            with pytest.raises(Busy):
                raises()
            assert never_raises() == "fallback"
        finally:
            release.set()
            t.join()
        assert raises() == "ran"


def _fresh(module_path: str, name: str):
    """A private copy of a module, so its real _browser_cmd is reachable even
    though conftest replaces the shared module's for the whole session."""
    spec = importlib.util.spec_from_file_location(name, Path(module_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("path", ["src/collect/amazon_in_opencli.py", "src/resolve/link_preview.py"])
def test_pacing_only_after_a_page_load(path):
    mod = _fresh(path, f"_fresh_{Path(path).stem}")
    mod._OPENCLI = "opencli"
    done = subprocess.CompletedProcess([], 0, stdout=json.dumps({"ok": True}), stderr="")
    sleeps = []
    with patch.object(mod.subprocess, "run", return_value=done), \
         patch.object(mod.time, "sleep", side_effect=lambda s: sleeps.append(s)), \
         patch.object(mod, "_require_opencli", lambda: None, create=True):
        for cmd in (("open", "https://www.amazon.in/dp/B0FQFYXCC4"), ("extract",), ("eval", "1"), ("close",)):
            mod._browser_cmd(*cmd)
    assert sleeps == [mod.REQUEST_SLEEP]


class TestWarmup:
    def test_off_under_pytest(self):
        from src.api.warmup import start_warmup

        assert start_warmup() is None

    def test_loads_both_models_and_never_raises(self):
        from src.api import warmup

        calls = []
        with patch("src.intelligence.sentiment.analyze_sentiment_batch",
                   lambda texts: calls.append("sentiment") or [{"label": "neutral", "scores": {}}]), \
             patch("src.intelligence.absa._cached_deberta", lambda: calls.append("absa") or None):
            warmup.warm_models()
        assert calls == ["sentiment", "absa"]
        with patch("src.intelligence.sentiment.analyze_sentiment_batch", side_effect=OSError("no model")), \
             patch("src.intelligence.absa._cached_deberta", side_effect=OSError("no model")):
            warmup.warm_models()  # logged, not raised


class TestCaches:
    def test_assess_cache_outlives_a_reading_session(self):
        from src.api import services

        assert services._ASSESS_CACHE_TTL_S >= 60 * 60

    def test_found_spec_sheets_kept_a_week_misses_a_day(self):
        from src.collect import amazon_specs_cache as C

        three_days_ago = (datetime.now(timezone.utc) - timedelta(days=3)).isoformat()
        rows = [{"asin": "FOUND00001", "cached_at": three_days_ago, "details": {"available": True, "groups": []}},
                {"asin": "PHOTOS0001", "cached_at": three_days_ago, "details": {"available": False, "images": ["x"]}},
                {"asin": "MISSED0001", "cached_at": three_days_ago, "details": {"available": False, "images": []}}]
        C.CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        C.CACHE_PATH.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        assert C.get_cached("FOUND00001") == {"available": True, "groups": []}
        assert C.get_cached("PHOTOS0001") is not None
        assert C.get_cached("MISSED0001") is None


def test_stage_clock():
    from src.api.services import _StageClock

    clock = _StageClock()
    assert clock.lap("collect") >= 0
    clock.lap("scoring")
    line = clock.summary()
    assert line.startswith("collect=") and "scoring=" in line and line.endswith("s") and "total=" in line


def test_stream_reports_elapsed_seconds():
    from fastapi.testclient import TestClient

    from src.api.main import build_app

    with TestClient(build_app()).stream("GET", "/api/product/LIVE-timing/assess-stream",
                                        params={"title": "Timing Test Earbuds"}) as r:
        events = [json.loads(line[5:]) for line in r.iter_lines() if line.startswith("data:")]
    done = {e["stage"]: e for e in events if e.get("status") in ("done", "unavailable")}
    for stage in ("reddit", "amazon_in", "youtube", "sentiment", "analysis", "scoring"):
        assert isinstance(done[stage]["elapsed_s"], (int, float))
    assert events[-1]["stage"] == "complete"
