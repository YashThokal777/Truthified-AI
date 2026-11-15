"""
One OpenCLI browser job at a time, across the whole server.

Every live source that goes through OpenCLI -- Amazon.in search, reviews
and listing pages, Reddit, Google search, GSMArena and review-site pages,
link previews -- drives the SAME Browser Bridge: one daemon, one Chrome
extension connection. OpenCLI's own changelog records real races around
concurrent session/tab creation, which is why the assessment already
collects Reddit and Amazon.in one after the other (see
services._assess_events). But the dashboard now has other entry points
that can fire while an assessment is still collecting: the product
gallery, the Specs tab, the Research tab's search. This lock makes "one
at a time" true for all of them, not just inside one assessment.

Held for ONE page's open ... close sequence (or one CLI call), never
across a whole assessment, so a second request waits seconds, not minutes.
Reentrant, so a helper that already holds it can call another that takes
it. A caller that can't get it within WAIT_S gets `busy_error` raised --
each module passes its own error type, so the usual "OpenCLI unavailable"
degrade path handles it with no new failure mode.
"""

from __future__ import annotations

import os

import threading
from contextlib import contextmanager

WAIT_S = 240.0

_LOCK = threading.RLock()


@contextmanager
def browser_turn(busy_error: type[Exception] = RuntimeError, wait_s: float = WAIT_S):
    if not _LOCK.acquire(timeout=wait_s):
        raise busy_error(f"the OpenCLI browser bridge stayed busy for {wait_s:.0f}s")
    try:
        yield
    finally:
        _LOCK.release()


def one_browser_job(busy_error: type[Exception] = RuntimeError, on_busy=None, wait_s: float = WAIT_S):
    """
    Decorator form of browser_turn for a function that runs one whole
    open ... close sequence. A timed-out wait raises `busy_error`, or -- for
    a function whose contract is "never raises" -- returns
    `on_busy(*args, **kwargs)` instead.
    """
    import functools

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if not _LOCK.acquire(timeout=wait_s):
                if on_busy is not None:
                    return on_busy(*args, **kwargs)
                raise busy_error(f"the OpenCLI browser bridge stayed busy for {wait_s:.0f}s")
            try:
                return fn(*args, **kwargs)
            finally:
                _LOCK.release()
        return wrapper
    return decorate


# Every opencli call opens a real Chrome window. Left at its default it pops
# over whatever the user is looking at -- the dashboard, during a demo -- on
# every collection step. `--window background` keeps it behind. Set
# TRUTHIFIED_OPENCLI_WINDOW=foreground to watch the browser work while debugging.
OPENCLI_WINDOW_ARGS: list[str] = ["--window", os.environ.get("TRUTHIFIED_OPENCLI_WINDOW", "background")]
