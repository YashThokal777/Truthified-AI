"""
Load the NLP models when the server starts, not on the first user's check.

The sentiment model and the ~740 MB DeBERTa ABSA model otherwise load
lazily inside the first assessment, so whoever checks a product first after
a restart waits for both on top of the live collection. This loads them in
a background thread at startup (the server still answers immediately) and
runs one tiny inference so the first real batch doesn't pay for lazy
initialisation either. Both loaders are lock-guarded, so a request that
arrives mid-warm-up waits for the same load rather than starting a second.

Off under pytest and with TRUTHIFIED_WARMUP=0. Never raises: a model that
fails to load here fails the same way it always did, on first use.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from typing import Optional

_LOG = logging.getLogger("truthified.timing")


def warm_models() -> None:
    t = time.perf_counter()
    try:
        from src.intelligence.sentiment import analyze_sentiment_batch

        analyze_sentiment_batch(["warm-up"])
    except Exception as e:  # noqa: BLE001
        _LOG.warning("warm-up: sentiment model failed to load: %s", e)
    try:
        from src.intelligence import absa

        if absa.ABSA_MODEL == "deberta":
            absa._cached_deberta()
    except Exception as e:  # noqa: BLE001
        _LOG.warning("warm-up: ABSA model failed to load: %s", e)
    _LOG.info("warm-up: models ready in %.1fs", time.perf_counter() - t)


def start_warmup() -> Optional[threading.Thread]:
    if os.environ.get("TRUTHIFIED_WARMUP", "1") != "1" or "pytest" in sys.modules:
        return None
    thread = threading.Thread(target=warm_models, name="model-warmup", daemon=True)
    thread.start()
    return thread
