"""
One place that decides whether an optional local model can be used, and loads
it at most once per process.

WHY THIS EXISTS
    The ML additions of 2026-09-26 (semantic retrieval, topic discovery,
    multilingual sentiment, sarcasm flags, the local summary fallback) each
    need a Hugging Face checkpoint. Every one of them is OPTIONAL: the app
    must behave exactly as before when a checkpoint is missing. So each
    feature asks `get(name)` and treats None as "not available, use the old
    path", rather than each module inventing its own try/except around
    from_pretrained.

NEVER DOWNLOADS AT REQUEST TIME
    Weights are read only from data/models/<dir>, placed there once by
    `python -m src.intelligence.local_models --download`. A first-run
    network download inside the demo path is exactly the failure retrieve.py's
    docstring already records (Chroma's 80 MB default embedder timing out
    twice), so a missing directory means "unavailable", never "fetch it now".

SWITCH
    TRUTHIFIED_LOCAL_ML=off disables every model here (get() returns None).
    tests/conftest.py sets it so the suite never loads ~3 GB of weights by
    accident; tests that exercise a feature inject a small fake instead.
"""

from __future__ import annotations

import argparse
import os
import threading
from pathlib import Path
from typing import Callable, Optional

MODELS_DIR = Path(__file__).resolve().parents[2] / "data" / "models"

# name -> (Hub repo id, local directory under data/models, what it is for)
REGISTRY: dict[str, tuple[str, str, str]] = {
    "embedder": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "paraphrase_minilm",
                 "sentence embeddings: semantic chat retrieval, topic discovery"),
    "xlmr_sentiment": ("cardiffnlp/twitter-xlm-roberta-base-sentiment", "xlmr_sentiment",
                       "multilingual sentiment for Hindi and Hinglish text"),
    "irony": ("cardiffnlp/twitter-roberta-base-irony", "irony",
              "sarcasm and irony flags"),
    "summarizer": ("google/flan-t5-base", "flan_t5_base",
                   "local summary fallback when no LLM key is configured"),
    "deberta_small": ("microsoft/deberta-v3-small", "deberta_v3_small",
                      "base checkpoint for the E25 fake-review detector"),
}

_CACHE: dict[str, object] = {}
_FAILED: set[str] = set()
_LOCK = threading.Lock()


def enabled() -> bool:
    return os.environ.get("TRUTHIFIED_LOCAL_ML", "on").strip().lower() not in ("off", "0", "false")


def model_dir(name: str) -> Path:
    return MODELS_DIR / REGISTRY[name][1]


def is_downloaded(name: str) -> bool:
    d = model_dir(name)
    return d.is_dir() and (d / "config.json").exists() and any(
        (d / f).exists() for f in ("model.safetensors", "pytorch_model.bin"))


def get(name: str, loader: Callable[[Path], object]) -> Optional[object]:
    """
    The loaded model for `name`, or None when disabled, not downloaded, or
    the load failed. `loader(path)` builds the object; it runs once per
    process, under a lock, so a warm-up thread racing a first request cannot
    load the same weights twice. A failed load is remembered and not retried,
    so a broken checkpoint costs one exception, not one per request.
    """
    if not enabled() or name in _FAILED:
        return None
    with _LOCK:
        if name in _CACHE:
            return _CACHE[name]
        if not is_downloaded(name):
            return None
        try:
            obj = loader(model_dir(name))
        except Exception:  # noqa: BLE001 -- optional feature, never fatal
            _FAILED.add(name)
            return None
        _CACHE[name] = obj
        return obj


def status() -> dict[str, dict]:
    """What is present on disk, for the /api/ml/status endpoint and the CLI."""
    return {name: {"repo": repo, "downloaded": is_downloaded(name),
                   "loaded": name in _CACHE, "purpose": purpose,
                   "enabled": enabled()}
            for name, (repo, _d, purpose) in REGISTRY.items()}


def download(names: Optional[list[str]] = None) -> None:
    from huggingface_hub import list_repo_files, snapshot_download

    for name in names or list(REGISTRY):
        repo, d, _ = REGISTRY[name]
        files = list_repo_files(repo)
        weights = "model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"
        snapshot_download(repo, local_dir=str(MODELS_DIR / d), allow_patterns=[
            "*.json", "*.txt", "*.model", "spiece.model", "sentencepiece*",
            "tokenizer*", "vocab*", "merges*", weights])
        print(f"{name}: {repo} -> data/models/{d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--download", nargs="*", metavar="NAME",
                    help="download all models, or only the named ones")
    args = ap.parse_args()
    if args.download is not None:
        download(args.download or None)
    for n, s in status().items():
        print(f"{n:15s} downloaded={s['downloaded']!s:5s} {s['repo']}")
