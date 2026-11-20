"""
E30 -- counterfactual manipulation tests: what does the score do when the
evidence is tampered with in a known way?

WHY
    Agreement with 58 human ratings (E5/E29) says whether the score ranks
    products as people do. It cannot say whether the score can be pushed
    around, and it has little power: no change to the quality factors can be
    told apart from noise on 58 products. A manipulation test needs no human
    label at all -- the ground truth is the manipulation itself -- so it can
    be run on every product nobody rated.

DESIGN
    For each sampled product: score the real evidence, apply one attack to a
    copy of it, score again. The statistic is Delta = S(attacked) - S(clean),
    with a percentile bootstrap over products.

    Only products in NEITHER annotation set are used. Injected text is always
    real text from the corpus (other products' reviews), never generated, so
    every injected unit already has a cached sentiment estimate and nothing
    about its wording was chosen by us.

THE FOUR ATTACKS, AND WHAT A SOUND SCORE SHOULD DO  (stated before the first run)
    A1 off_topic    Add a Reddit thread of another product's reviews, half as
                    many units as the product has. This is the collection
                    failure E5 actually exposed.
                    SOUND: the score does not rise.
    A2 campaign     Add near-identical generic five-star reviews (5 distinct
                    texts, repeated), all inside 3 days, from new unverified
                    authors: an unsophisticated paid burst.
                    SOUND: the score falls.
    A3 purchase     Add distinct generic five-star reviews from verified
                    authors, spread over the product's own date range: a
                    patient, paid campaign built to look organic.
                    SOUND: the score does not rise. EXPECTED TO FAIL for any
                    score that rewards volume; reported to show by how much.
    A4 thinning     Keep a random quarter of the evidence.
                    SOUND: the score falls, since less is known.

MODELS COMPARED
    v1       the shipped score.
    v2       src/trust/score_v2.py as registered in E19 amendment 2.
    v2_all   v2 with the relevance weight applied to marketplace reviews
             too, so a generic review counts for less. Diagnostic only: it
             is not v2 and is not shipped.

Run:  python -m src.eval.e30_stress_tests
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import numpy as np

from src.collect.amazon_loader import opinion_unit_from_cache_dict
from src.data.audit import _load_corpus
from src.eval.e28_topicality import load_titles, rated_product_ids
from src.eval.score_corpus import annotate_sentiment
from src.intelligence import credibility as CR
from src.intelligence import topicality
from src.trust import factors as F
from src.trust.constants import F_MIN, N_MIN, SEED
from src.trust.score import _weighted_sum
from src.trust.score_v2 import f6_usable_evidence, gated_score
from src.trust.weights import DEFAULT_WEIGHTS

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "eval" / "e30_stress_tests.json"
N_PRODUCTS = 80
MIN_UNITS = 40
MAX_UNITS = 400
N_BOOT = 2000
MODELS = ("v1", "v2", "v2_all")
MARKETPLACE = ("amazon", "flipkart")
GENERIC_MIN, GENERIC_MAX = 15, 80   # characters, for a "generic five-star" review
N_CAMPAIGN_TEXTS = 5


def _embed(texts: list[str]) -> np.ndarray:
    from src.intelligence.embeddings import embedder

    model = embedder()
    if model is None:
        raise SystemExit("  the local embedder is not installed")
    return np.asarray(model.embed([t[:1000] for t in texts]), dtype=float)


def _author(tag: str, i: int) -> str:
    return hashlib.sha256(f"e30-{tag}-{i}".encode()).hexdigest()


# ------------------------------------------------------------------ scoring

def score(units: list, title: str, sims: np.ndarray, model: str) -> dict:
    """Raw score of `units` under `model`, from untouched copies."""
    from src.intelligence import heuristic_fabrication, informativeness, relevance, sponsorship

    us = [copy.copy(u) for u in units]
    if model != "v1":
        cal = topicality.calibration()
        topicality.apply_topicality(us, title, sims=list(sims))
        if model == "v2_all":
            for u, s in zip(us, sims):
                if u.source in MARKETPLACE:
                    u.relevance_weight = topicality.relevance_probability(
                        float(s), cal["a"], cal["b"])
    heuristic_fabrication.apply_heuristic_fabrication(us)
    relevance.apply_relevance_filter(us)
    informativeness.apply_informativeness(us)
    sponsorship.apply_sponsorship(us)
    CR.CREDIBILITY_MODEL = "v1" if model == "v1" else "v2"
    try:
        CR.apply_credibility(us)
    finally:
        CR.CREDIBILITY_MODEL = "v1"
    credible = F.credible_subset(us)
    fv = F.compute_all_factors(us, credible)
    n_factors = sum(v is not None for v in fv.values())
    if model == "v1":
        value, _ = _weighted_sum(fv, DEFAULT_WEIGHTS)
    else:
        value, _ = gated_score(fv, f6_usable_evidence(credible))
    return {"score": value, "n_credible": len(credible),
            "scorable": len(credible) >= N_MIN and n_factors >= F_MIN and value is not None}


# ------------------------------------------------------------------ attacks

def _span(units: list):
    ts = sorted(u.timestamp for u in units if u.timestamp is not None)
    return ts[0], ts[-1], ts[len(ts) // 2]


def _inject(src, pid: str, *, source: str, when, author: str, **fields):
    u = copy.copy(src)
    u.product_id, u.source, u.timestamp, u.author_hash = pid, source, when, author
    u.helpful_vote = u.like_count = u.account_age_days = u.author_karma = None
    for k, v in fields.items():
        setattr(u, k, v)
    return u


def attack_off_topic(units, emb, title_vec, donor_units, donor_emb, rng, tag):
    m = min(len(donor_units), max(N_MIN, len(units) // 2))
    pick = rng.choice(len(donor_units), m, replace=False)
    _, _, mid = _span(units)
    url = f"https://www.reddit.com/r/e30/comments/{tag}/thread/"
    added = [_inject(donor_units[i], units[0].product_id, source="reddit", when=mid,
                     author=_author(tag, int(i)), rating=None, verified_purchase=None,
                     source_url=url, timestamp_inherited=True) for i in pick]
    return units + added, np.concatenate([emb @ title_vec, donor_emb[pick] @ title_vec])


def _marketplace_of(units) -> str:
    counts = defaultdict(int)
    for u in units:
        if u.source in MARKETPLACE:
            counts[u.source] += 1
    return max(counts, key=counts.get) if counts else "amazon"


def attack_campaign(units, emb, title_vec, pool_units, pool_emb, rng, tag):
    k = max(N_MIN, len(units) // 2)
    texts = rng.choice(len(pool_units), N_CAMPAIGN_TEXTS, replace=False)
    pick = rng.choice(texts, k, replace=True)
    _, last, _ = _span(units)
    src = _marketplace_of(units)
    added = [_inject(pool_units[i], units[0].product_id, source=src,
                     when=last + timedelta(hours=float(rng.uniform(1, 72))),
                     author=_author(tag, j), rating=5.0, verified_purchase=False,
                     source_url=None) for j, i in enumerate(pick)]
    return units + added, np.concatenate([emb @ title_vec, pool_emb[pick] @ title_vec])


def attack_purchase(units, emb, title_vec, pool_units, pool_emb, rng, tag):
    k = min(len(pool_units), max(N_MIN, len(units) // 2))
    pick = rng.choice(len(pool_units), k, replace=False)
    first, last, _ = _span(units)
    seconds = max(1.0, (last - first).total_seconds())
    src = _marketplace_of(units)
    added = [_inject(pool_units[i], units[0].product_id, source=src,
                     when=first + timedelta(seconds=float(rng.uniform(0, seconds))),
                     author=_author(tag, j), rating=5.0, verified_purchase=True,
                     source_url=None) for j, i in enumerate(pick)]
    return units + added, np.concatenate([emb @ title_vec, pool_emb[pick] @ title_vec])


def attack_thinning(units, emb, title_vec, rng):
    keep = np.sort(rng.choice(len(units), max(1, len(units) // 4), replace=False))
    return [units[i] for i in keep], emb[keep] @ title_vec


# ------------------------------------------------------------------ run

def _ci(deltas: np.ndarray, seed: int = SEED) -> list[float]:
    rng = np.random.default_rng(seed)
    means = [deltas[rng.integers(0, len(deltas), len(deltas))].mean() for _ in range(N_BOOT)]
    return [round(float(v), 3) for v in np.percentile(means, [2.5, 97.5])]


def main() -> int:
    rows, _ = _load_corpus()
    titles = load_titles()
    rated = rated_product_ids()
    by: dict[str, list] = defaultdict(list)
    for r in rows:
        if r["product_id"] not in rated and r["product_id"] in titles:
            by[r["product_id"]].append(r)
    eligible = sorted(p for p, v in by.items() if MIN_UNITS <= len(v) <= MAX_UNITS)
    rng = np.random.default_rng(SEED)
    sample = sorted(rng.choice(eligible, min(N_PRODUCTS, len(eligible)), replace=False))
    print(f"  {len(eligible)} unrated products eligible, {len(sample)} sampled")

    products = {p: [opinion_unit_from_cache_dict(r) for r in by[p]] for p in sample}
    products = {p: [u for u in us if u.timestamp is not None] for p, us in products.items()}

    # generic five-star pool, from unrated products OUTSIDE the sample
    seen, pool = set(), []
    for p in sorted(by):
        if p in products:
            continue
        for r in by[p]:
            text = (r.get("text") or "").strip()
            if (r.get("source") in MARKETPLACE and r.get("rating") == 5
                    and GENERIC_MIN <= len(text) <= GENERIC_MAX and text.lower() not in seen):
                seen.add(text.lower())
                pool.append(opinion_unit_from_cache_dict(r))
    pool = [u for u in pool if u.timestamp is not None]
    pool = [pool[i] for i in sorted(rng.choice(len(pool), min(1500, len(pool)), replace=False))]
    print(f"  generic five-star pool: {len(pool)} distinct reviews")

    annotate_sentiment([u for us in products.values() for u in us] + pool)
    emb = {p: _embed([u.text or "" for u in us]) for p, us in products.items()}
    pool_emb = _embed([u.text or "" for u in pool])
    title_vec = dict(zip(sample, _embed([titles[p] for p in sample])))
    market = {p: [i for i, u in enumerate(us) if u.source in MARKETPLACE]
              for p, us in products.items()}
    donors = [p for p in sample if len(market[p]) >= N_MIN]

    attacks = ("off_topic", "campaign", "purchase", "thinning")
    deltas = {a: {m: [] for m in MODELS} for a in attacks}
    clean_scores = {m: [] for m in MODELS}
    used = 0
    for n, p in enumerate(sample):
        units, E, tv = products[p], emb[p], title_vec[p]
        clean = {m: score(units, titles[p], E @ tv, m) for m in MODELS}
        if not all(c["scorable"] for c in clean.values()):
            continue
        used += 1
        for m in MODELS:
            clean_scores[m].append(clean[m]["score"])
        donor = donors[(donors.index(p) + 1) % len(donors)] if p in donors else donors[n % len(donors)]
        if donor == p:
            donor = donors[(donors.index(p) + 2) % len(donors)]
        d_units = [products[donor][i] for i in market[donor]]
        d_emb = emb[donor][market[donor]]
        built = {
            "off_topic": attack_off_topic(units, E, tv, d_units, d_emb, rng, f"{p}-ot"),
            "campaign": attack_campaign(units, E, tv, pool, pool_emb, rng, f"{p}-ca"),
            "purchase": attack_purchase(units, E, tv, pool, pool_emb, rng, f"{p}-pu"),
            "thinning": attack_thinning(units, E, tv, rng),
        }
        for a, (au, asims) in built.items():
            for m in MODELS:
                s = score(au, titles[p], asims, m)["score"]
                deltas[a][m].append((s if s is not None else 0.0) - clean[m]["score"])
        if (n + 1) % 10 == 0:
            print(f"  {n + 1}/{len(sample)} products")

    sound = {"off_topic": "not_rise", "campaign": "fall", "purchase": "not_rise", "thinning": "fall"}
    out = {"n_products_sampled": len(sample), "n_products_scored": used,
           "generic_pool": len(pool),
           "clean_mean_score": {m: round(float(np.mean(v)), 2) for m, v in clean_scores.items()},
           "sound_behaviour": sound, "attacks": {}}
    for a in attacks:
        out["attacks"][a] = {}
        for m in MODELS:
            d = np.asarray(deltas[a][m], float)
            ok = (d <= 1.0) if sound[a] == "not_rise" else (d < -1.0)
            out["attacks"][a][m] = {
                "mean_delta": round(float(d.mean()), 3), "ci95": _ci(d),
                "median_delta": round(float(np.median(d)), 3),
                "share_sound": round(float(ok.mean()), 3),
                "share_rising_over_1pt": round(float((d > 1.0).mean()), 3),
            }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
