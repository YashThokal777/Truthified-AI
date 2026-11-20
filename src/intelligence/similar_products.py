"""
"Similar products": k-nearest neighbours over what reviewers said about each
feature.

Every assessed product leaves a profile: its category and the per-aspect
"% of credible mentions that were positive" scores (services._aspect_breakdown).
Two earbuds whose reviewers praise the sound and complain about the mic end
up close together, whatever their brand or price. So the question this
answers is "which products do reviewers describe the same way", which is a
claim about the EVIDENCE, like everything else on the page (NFR11).

DISTANCE
    sklearn's nan_euclidean_distances: Euclidean over the aspects BOTH
    products have scores for, rescaled for the missing ones. A pair must
    share at least MIN_SHARED_ASPECTS scored aspects, or it is not compared
    at all -- two products that agree on one aspect are not "similar".
    Only products in the same category are candidates.

    similarity = 1 - distance / max_distance, where max_distance is the
    distance between two products 100 points apart on every aspect.

THE STORE
    data/product_profiles.jsonl, one line per assessment, last line per
    product wins. Written from the insights endpoint only, so tests and the
    scoring path never touch it. It grows as people use the app; with fewer
    than two products in a category there is nothing to recommend, and the
    endpoint says so.
"""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path
from typing import Optional, Sequence

STORE = Path(__file__).resolve().parents[2] / "data" / "product_profiles.jsonl"
MIN_SHARED_ASPECTS = 3
DEFAULT_K = 3
_LOCK = threading.Lock()


def profile_from(product_id: str, title: str, category: str, aspects: Sequence[dict],
                 band: Optional[str]) -> Optional[dict]:
    scores = {a["aspect"]: a["score"] for a in aspects if a.get("score") is not None}
    if len(scores) < MIN_SHARED_ASPECTS:
        return None
    return {"product_id": product_id, "title": title, "category": category,
            "aspects": scores, "band": band, "updated": time.time()}


def record(profile: dict, store: Optional[Path] = None) -> None:
    store = store or STORE
    with _LOCK:
        store.parent.mkdir(parents=True, exist_ok=True)
        with store.open("a", encoding="utf-8") as f:
            f.write(json.dumps(profile) + "\n")


def load(store: Optional[Path] = None) -> dict[str, dict]:
    store = store or STORE
    out: dict[str, dict] = {}
    if not store.exists():
        return out
    with _LOCK, store.open(encoding="utf-8") as f:
        for line in f:
            try:
                p = json.loads(line)
                out[p["product_id"]] = p
            except (json.JSONDecodeError, KeyError):
                continue
    return out


def nearest(profile: dict, others: Sequence[dict], k: int = DEFAULT_K) -> list[dict]:
    import numpy as np
    from sklearn.metrics.pairwise import nan_euclidean_distances

    pool = [o for o in others if o["product_id"] != profile["product_id"]
            and o["category"] == profile["category"]]
    if not pool:
        return []
    keys = sorted(set(profile["aspects"]).union(*(o["aspects"] for o in pool)))
    nan = float("nan")

    def vec(p):
        return [p["aspects"].get(key, nan) for key in keys]

    q = np.asarray([vec(profile)], dtype="float64")
    P = np.asarray([vec(o) for o in pool], dtype="float64")
    d = nan_euclidean_distances(q, P)[0]
    max_d = 100.0 * math.sqrt(len(keys))

    out = []
    for o, dist in zip(pool, d):
        shared = [key for key in profile["aspects"] if key in o["aspects"]]
        if len(shared) < MIN_SHARED_ASPECTS or math.isnan(dist):
            continue
        closest = sorted(shared, key=lambda key: abs(profile["aspects"][key] - o["aspects"][key]))
        out.append({"product_id": o["product_id"], "title": o["title"],
                    "similarity": round(max(0.0, 1.0 - dist / max_d), 3),
                    "shared_aspects": len(shared),
                    "most_alike_on": closest[:2], "band": o.get("band")})
    out.sort(key=lambda r: -r["similarity"])
    return out[:k]


def similar_products(profile: Optional[dict], store: Optional[Path] = None, k: int = DEFAULT_K,
                     save: bool = True) -> dict:
    """Records `profile` (when given and `save`), then returns its k nearest."""
    if profile is None:
        return {"available": False, "items": [],
                "reason": f"Fewer than {MIN_SHARED_ASPECTS} features have enough reviews to compare."}
    if save:
        record(profile, store)
    items = nearest(profile, list(load(store).values()), k)
    if not items:
        return {"available": False, "items": [],
                "reason": "No other assessed product in this category is described "
                          "on enough of the same features yet."}
    return {"available": True, "reason": None, "items": items}
