"""
E20 -- label-free evaluation of the heuristic f1 detector
(src/intelligence/heuristic_fabrication.py).

NO HUMAN ANNOTATION IS USED ANYWHERE IN THIS SCRIPT. Every "label" below is
one of three things:
  - BY CONSTRUCTION: units this script plants into real products itself
    (injection), or Salminen et al.'s CG/OR split, where CG means GPT-2 wrote
    the text -- a fact about how it was made, not a person's judgement.
  - A PROXY: Amazon's own verified_purchase flag. Unverified reviews are the
    population the review-spam literature finds fakes concentrated in, so a
    signal that tracks fabrication should fire more there. A proxy, not truth.
  - A NULL MODEL: the same real data with the structure a signal looks for
    deliberately destroyed (timestamps jittered by +-15 days; text pairs drawn
    across different authors), so whatever still fires is a false alarm.

PARTS
  1. Firing profile on the real corpus -- how often each signal fires, by source.
  2. Verified-purchase lift -- does each signal fire more on unverified reviews?
  3. Salminen CG/OR -- precision/recall of the text signals (b) and (c).
  4. Injection -- plant known fake campaigns into real products, measure the
     COMBINED detector's precision/recall and what it does to f1.
  5. Threshold fitting -- JACCARD_MIN, MIN_GENERIC_COVERAGE/MIN_BOILERPLATE_
     CHARS, MIN_BURST_AUTHORS/BURST_DENSITY_RATIO_MIN, ACCOUNT_AGE_
     SUSPICIOUS_DAYS, TRUST_EXEMPT_KARMA_MIN. Each fit holds a false-alarm
     budget (TARGET_FPR) against a null or a known-genuine population.
  6. Parts 1 and 4 re-run with the fitted thresholds, same planted campaigns.

This script never edits heuristic_fabrication.py's constants on disk -- the
fitted values are patched in-process only, and reported for a decision.

Run:  python -m src.eval.e20_f1_label_free
      python -m src.eval.e20_f1_label_free --max-products 40 --max-inject 20   (quick)
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import os
import random
import time
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.intelligence import duplicate_signal as DS
from src.intelligence import heuristic_fabrication as HF
from src.intelligence.label_model import ABSTAIN, VOTE_CLEAN, VOTE_FIRED
from src.preprocess.schema import OpinionUnit
from src.trust.constants import N_MIN, TAU_FAB
from src.trust.factors import source_weight

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
SALMINEN = DATA_DIR / "fake_reviews_dataset.csv"
OUT_PATH = DATA_DIR / "eval" / "e20_f1_label_free.json"
# ~6 minutes of CPU inference, so kept between runs; keyed on the exact texts
SENT_CACHE = DATA_DIR / "eval" / "e20_salminen_electronics_sentiment.json"

SIGNALS = ("a_duplicate", "b_mismatch", "c_templated", "d_burst", "e_new_account")
SEED = 20260922
TARGET_FPR = 0.01          # false-alarm budget every threshold fit is held to
JITTER_DAYS = 15           # burst null: destroys sub-day coordination, keeps month-scale trend
BURST_SPAN_S = 12 * 3600   # planted bursts land inside 12 hours
N_BOOT = 1000

# Where each tunable threshold lives, so it can be patched for a run and restored.
_HOME = {
    "JACCARD_MIN": DS,
    "MIN_GENERIC_COVERAGE": HF, "MIN_BOILERPLATE_CHARS": HF,
    "MIN_BURST_AUTHORS": HF, "BURST_DENSITY_RATIO_MIN": HF,
    "ACCOUNT_AGE_SUSPICIOUS_DAYS": HF, "TRUST_EXEMPT_KARMA_MIN": HF,
}


def current_thresholds() -> dict:
    return {k: getattr(mod, k) for k, mod in _HOME.items()}


@contextlib.contextmanager
def patched(thresholds: Optional[dict] = None, exemptions: bool = True):
    saved, saved_exempt = current_thresholds(), HF._is_trust_exempt
    try:
        for k, v in (thresholds or {}).items():
            setattr(_HOME[k], k, v)
        if not exemptions:
            HF._is_trust_exempt = lambda u: False
        yield
    finally:
        for k, v in saved.items():
            setattr(_HOME[k], k, v)
        HF._is_trust_exempt = saved_exempt


# ------------------------------------------------------------------ detector

def run_detector(units: list) -> list[tuple]:
    """[(votes, scores, phi)] per unit. The same max() rule
    apply_heuristic_fabrication uses, keeping the per-signal votes it drops."""
    out = []
    for _, votes, scores in HF._collect_votes(units):
        fired = [s for s in scores if s is not None]
        if fired:
            phi = max(fired)
        elif any(v == VOTE_CLEAN for v in votes):
            phi = 0.0
        else:
            phi = None
        out.append((votes, scores, phi))
    return out


def f1_of(units: list, phis: list) -> Optional[float]:
    """factors.f1_authenticity, over explicit phis instead of unit attributes."""
    pairs = [(source_weight(u), p) for u, p in zip(units, phis) if p is not None]
    if not pairs:
        return None
    lam = np.array([w for w, _ in pairs])
    phi = np.array([p for _, p in pairs])
    return None if lam.sum() == 0 else 1.0 - float((lam * phi).sum() / lam.sum())


def _check_matches_production(products: dict, n: int = 5) -> None:
    """run_detector must give exactly the phi apply_heuristic_fabrication writes."""
    assert HF.HEURISTIC_COMBINER == "max", "E20 evaluates the max() combiner only"
    for pid in list(products)[:n]:
        units = [copy.copy(u) for u in products[pid]]
        for u in units:
            u.fabrication_prob = None
        HF.apply_heuristic_fabrication(units)
        ours = [r[2] for r in run_detector(products[pid])]
        assert [u.fabrication_prob for u in units] == ours, f"phi mismatch on {pid}"


def _rate(k: int, n: int) -> Optional[float]:
    return round(k / n, 5) if n else None


def prf(pred: np.ndarray, truth: np.ndarray) -> dict:
    tp = int((pred & truth).sum()); fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum()); tn = int((~pred & ~truth).sum())
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": None if p is None else round(p, 4),
            "recall": None if r is None else round(r, 4),
            "fpr": _rate(fp, fp + tn), "f1": round(f, 4)}


# -------------------------------------------------------------------- data

def load_products(max_products: Optional[int]) -> dict[str, list]:
    from src.collect.amazon_loader import opinion_unit_from_cache_dict
    from src.data.audit import _load_corpus
    from src.eval.score_corpus import annotate_sentiment

    rows, _ = _load_corpus()
    by = defaultdict(list)
    for r in rows:
        by[r["product_id"]].append(r)
    pids = sorted(p for p, v in by.items() if len(v) >= N_MIN)
    if max_products and max_products < len(pids):
        pids = sorted(random.Random(SEED).sample(pids, max_products))
    products = {p: [opinion_unit_from_cache_dict(r) for r in by[p]] for p in pids}
    annotate_sentiment([u for us in products.values() for u in us])
    return products


def load_salminen() -> pd.DataFrame:
    df = pd.read_csv(SALMINEN)
    df["text_"] = df["text_"].astype(str)
    df["is_cg"] = df["label"] == "CG"
    return df.reset_index(drop=True)


def salminen_sentiment(df: pd.DataFrame) -> list[str]:
    texts = df["text_"].tolist()
    key = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()
    if SENT_CACHE.exists():
        cached = json.loads(SENT_CACHE.read_text(encoding="utf-8"))
        if cached.get("key") == key:
            return cached["labels"]
    from src.intelligence.sentiment import analyze_sentiment_batch
    labels = [r["label"] for r in analyze_sentiment_batch(texts, batch_size=32)]
    SENT_CACHE.write_text(json.dumps({"key": key, "labels": labels}), encoding="utf-8")
    return labels


def load_author_profiles() -> Optional[list[tuple]]:
    """(source, account_age_days, karma) from Postgres author_profiles -- the
    only place real account ages exist (the historical corpus carries none)."""
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        from sqlalchemy import create_engine, text
        eng = create_engine(os.environ["DATABASE_URL"])
        with eng.connect() as c:
            return c.execute(text(
                "select source, account_age_days, karma from author_profiles")).fetchall()
    except Exception as exc:  # fail soft: parts 5d/5e report unavailable
        print(f"  author_profiles unavailable: {exc!s:.120}")
        return None


def text_features(texts) -> pd.DataFrame:
    """The exact quantities _templated_language_vote thresholds on."""
    rows = []
    for t in texts:
        s = (t or "").strip()
        cov = (sum(len(m.group(0)) for m in HF._GENERIC_RE.finditer(s.lower())) / len(s)
               if s else 0.0)
        rows.append((len(s), bool(HF._SPECIFIC_RE.search(s)), cov))
    return pd.DataFrame(rows, columns=["length", "specific", "coverage"])


def templated_fires(feat: pd.DataFrame, min_chars: int, min_cov: float) -> np.ndarray:
    return ((feat["length"] >= min_chars) & ~feat["specific"]
            & (feat["coverage"] >= min_cov)).to_numpy()


# ------------------------------------------------------------ part 1: profile

def firing_profile(products: dict) -> tuple[dict, dict]:
    counts = defaultdict(lambda: {s: [0, 0] for s in SIGNALS})
    comb = defaultdict(lambda: [0, 0, 0, 0])  # units, examined, phi>0, phi>TAU_FAB
    f1s, base = [], {}
    for pid, units in products.items():
        res = run_detector(units)
        base[pid] = res
        for u, (votes, _, phi) in zip(units, res):
            for key in (u.source, "all"):
                for s, v in zip(SIGNALS, votes):
                    if v is not ABSTAIN:
                        counts[key][s][0] += 1
                        counts[key][s][1] += v == VOTE_FIRED
                c = comb[key]
                c[0] += 1
                if phi is not None:
                    c[1] += 1
                    c[2] += phi > 0
                    c[3] += phi > TAU_FAB
        f = f1_of(units, [r[2] for r in res])
        if f is not None:
            f1s.append(f)
    signals = {src: {s: {"examined": e, "fired": k, "rate": _rate(k, e)}
                     for s, (e, k) in sig.items()} for src, sig in counts.items()}
    combined = {src: {"units": n, "examined": e, "flagged_any": a, "flagged_excluded": x,
                      "rate_any": _rate(a, e), "rate_excluded": _rate(x, e)}
                for src, (n, e, a, x) in comb.items()}
    f1a = np.array(f1s)
    out = {"signals": signals, "combined": combined,
           "product_f1": {"n": len(f1s), "min": round(float(f1a.min()), 4),
                          "median": round(float(np.median(f1a)), 4),
                          "max": round(float(f1a.max()), 4),
                          "share_below_1": round(float((f1a < 1).mean()), 4)}}
    return out, base


# ---------------------------------------------------- part 2: verified lift

def verified_lift(products: dict) -> dict:
    """Exemptions OFF: verified reviews are exempt from (b)/(c)/(e) in
    production, which would make this comparison meaningless for those."""
    keys = SIGNALS + ("combined_any", "combined_excluded")
    per_product = []  # {key: [ver_exam, ver_fired, unv_exam, unv_fired]}
    five = {k: [0, 0] for k in keys}  # fired units that are 5-star, fired units
    base5 = [0, 0]
    with patched(exemptions=False):
        for units in products.values():
            if not any(u.source == "amazon" for u in units):
                continue
            c = {k: [0, 0, 0, 0] for k in keys}
            for u, (votes, _, phi) in zip(units, run_detector(units)):
                if u.source != "amazon":
                    continue
                off = 0 if u.verified_purchase else 2
                flags = [(s, v is not ABSTAIN, v == VOTE_FIRED) for s, v in zip(SIGNALS, votes)]
                flags += [("combined_any", phi is not None, phi is not None and phi > 0),
                          ("combined_excluded", phi is not None, phi is not None and phi > TAU_FAB)]
                base5[0] += u.rating == 5.0
                base5[1] += 1
                for k, exam, fired in flags:
                    if exam:
                        c[k][off] += 1
                        c[k][off + 1] += fired
                        if fired:
                            five[k][0] += u.rating == 5.0
                            five[k][1] += 1
            per_product.append(c)

    rng = np.random.default_rng(SEED)
    arr = {k: np.array([p[k] for p in per_product], dtype=float) for k in keys}

    def ratio(tot):
        ve, vf, ue, uf = tot
        rv, ru = (vf / ve if ve else np.nan), (uf / ue if ue else np.nan)
        return rv, ru, (ru / rv if rv > 0 else np.nan)

    out = {}
    for k in keys:
        rv, ru, rr = ratio(arr[k].sum(axis=0))
        boots = []
        for _ in range(N_BOOT):
            idx = rng.integers(0, len(per_product), len(per_product))
            boots.append(ratio(arr[k][idx].sum(axis=0))[2])
        boots = np.array(boots)
        boots = boots[np.isfinite(boots)]
        ci = ([round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)]
              if boots.size else None)
        out[k] = {"rate_verified": None if np.isnan(rv) else round(rv, 5),
                  "rate_unverified": None if np.isnan(ru) else round(ru, 5),
                  "lift_unverified_over_verified": None if not np.isfinite(rr) else round(rr, 3),
                  "lift_ci95": ci,
                  "lift_excludes_1": bool(ci and (ci[0] > 1 or ci[1] < 1)),
                  "five_star_share_of_fired": _rate(*five[k]),
                  "n_fired": int(arr[k][:, 1].sum() + arr[k][:, 3].sum())}
    out["five_star_share_all_amazon"] = _rate(*base5)
    return out


# ------------------------------------------------- part 3: Salminen CG / OR

def salminen_eval(df: pd.DataFrame, feat: pd.DataFrame, elec: pd.Series,
                  elec_sent: list[str]) -> dict:
    truth = df["is_cg"].to_numpy()
    c_all = templated_fires(feat, HF.MIN_BOILERPLATE_CHARS, HF.MIN_GENERIC_COVERAGE)

    # sanity: the vectorised rule is exactly the module's own vote
    probe = df.sample(2000, random_state=SEED).index
    for i in probe:
        u = OpinionUnit(text=df.at[i, "text_"], source="amazon", timestamp=None,
                        author_hash="x", rating=float(df.at[i, "rating"]), product_id="SAL")
        assert (HF._templated_language_vote(u)[0] == VOTE_FIRED) == bool(c_all[i])

    e = elec.to_numpy()
    ed = df[e]
    b = np.array([
        HF._rating_sentiment_mismatch_vote(
            OpinionUnit(text=t, source="amazon", timestamp=None, author_hash="x",
                        rating=float(r), product_id="SAL", sentiment_label=s))[0] == VOTE_FIRED
        for t, r, s in zip(ed["text_"], ed["rating"], elec_sent)])
    return {
        "n_all": int(len(df)), "n_electronics": int(e.sum()),
        "c_templated_all_categories": prf(c_all, truth),
        "c_templated_electronics": prf(c_all[e], truth[e]),
        "b_mismatch_electronics": prf(b, truth[e]),
        "b_or_c_electronics": prf(b | c_all[e], truth[e]),
    }


# ------------------------------------------------------ part 4: injection

KINDS = ("copy_ring_e00", "copy_ring_e10", "copy_ring_e25", "copy_ring_e40",
         "burst_distinct", "mg_unverified", "mg_verified", "full_campaign",
         "throwaway_new_accounts")

KIND_NOTES = {
    "copy_ring_e00": "m accounts post the same real 5-star review verbatim, spread over time",
    "copy_ring_e10": "same, each copy with 10% of words edited",
    "copy_ring_e25": "same, 25% of words edited",
    "copy_ring_e40": "same, 40% of words edited",
    "burst_distinct": "m accounts post DIFFERENT real 5-star reviews within 12 hours",
    "mg_unverified": "m GPT-2 reviews (Salminen CG), unverified, spread over time",
    "mg_verified": "m GPT-2 reviews, marked Verified Purchase, spread over time",
    "full_campaign": "one GPT-2 5-star review, 10%-edited copies, verified, within 12 hours",
    "throwaway_new_accounts": "m GPT-2 comments on YouTube from accounts 0-13 days old",
}


def perturb(text: str, rate: float, rng: random.Random, vocab: list[str]) -> str:
    out = []
    for tok in text.split():
        r = rng.random()
        if r < rate / 3:
            continue
        if r < 2 * rate / 3:
            out.append(rng.choice(vocab))
        elif r < rate:
            out.extend([tok, rng.choice(vocab)])
        else:
            out.append(tok)
    return " ".join(out) or text


def _timeline(units: list, source: str) -> list:
    return sorted(u.timestamp for u in units if u.source == source and u.timestamp is not None
                  and not getattr(u, "timestamp_inherited", False))


def build_campaigns(products: dict, pools: dict, max_inject: int) -> list[tuple]:
    rng = random.Random(SEED)
    amazon_pids = [p for p, us in products.items() if len(_timeline(us, "amazon")) >= 30]
    yt_pids = [p for p, us in products.items() if len(_timeline(us, "youtube")) >= 10]
    amazon_pids = sorted(rng.sample(amazon_pids, min(max_inject, len(amazon_pids))))
    yt_pids = sorted(rng.sample(yt_pids, min(max_inject, len(yt_pids))))
    or5, cg, cg5, vocab = pools["or5"], pools["cg"], pools["cg5"], pools["vocab"]

    def unit(pid, kind, i, text, rating, sent, ts, verified, source="amazon", age=None):
        return OpinionUnit(text=text, source=source, timestamp=ts,
                           author_hash=f"inj-{kind}-{pid}-{i}", rating=rating, product_id=pid,
                           verified_purchase=verified if source == "amazon" else None,
                           account_age_days=age, sentiment_label=sent)

    campaigns = []
    for kind in KINDS:
        source = "youtube" if kind == "throwaway_new_accounts" else "amazon"
        for pid in (yt_pids if source == "youtube" else amazon_pids):
            tl = _timeline(products[pid], source)
            m = int(np.clip(round(0.10 * len(tl)), 3, 20))
            t0, span = tl[0], max((tl[-1] - tl[0]).total_seconds(), 1.0)
            spread = [t0 + timedelta(seconds=rng.uniform(0, span)) for _ in range(m)]
            start = t0 + timedelta(seconds=rng.uniform(0, max(span - BURST_SPAN_S, 0)))
            burst = [start + timedelta(seconds=rng.uniform(0, BURST_SPAN_S)) for _ in range(m)]
            if kind.startswith("copy_ring"):
                rate = int(kind[-2:]) / 100
                seed = rng.choice(or5)
                inj = [unit(pid, kind, i, perturb(seed[0], rate, rng, vocab), 5.0, seed[2],
                            spread[i], False) for i in range(m)]
            elif kind == "burst_distinct":
                inj = [unit(pid, kind, i, t, 5.0, s, burst[i], True)
                       for i, (t, _, s) in enumerate(rng.sample(or5, m))]
            elif kind in ("mg_unverified", "mg_verified"):
                inj = [unit(pid, kind, i, t, r, s, spread[i], kind == "mg_verified")
                       for i, (t, r, s) in enumerate(rng.sample(cg, m))]
            elif kind == "full_campaign":
                seed = rng.choice(cg5)
                inj = [unit(pid, kind, i, perturb(seed[0], 0.10, rng, vocab), 5.0, seed[2],
                            burst[i], True) for i in range(m)]
            else:  # throwaway_new_accounts
                inj = [unit(pid, kind, i, t, None, s, spread[i], None, source="youtube",
                            age=rng.randint(0, 13))
                       for i, (t, _, s) in enumerate(rng.sample(cg, m))]
            campaigns.append((kind, pid, inj))
    return campaigns


def evaluate_injection(campaigns: list, products: dict, base: dict) -> dict:
    acc = defaultdict(lambda: {"products": 0, "inj": 0, "inj_any": 0, "inj_excl": 0,
                               "org": 0, "org_any": 0, "org_excl": 0, "collateral": 0,
                               "sig": [0] * len(SIGNALS), "df1": [], "eff": []})
    for kind, pid, inj in campaigns:
        units = products[pid]
        before = [r[2] for r in base[pid]]
        res = run_detector(units + inj)
        after = [r[2] for r in res]
        a = acc[kind]
        a["products"] += 1
        for (votes, _, phi) in res[len(units):]:
            a["inj"] += 1
            a["inj_any"] += phi is not None and phi > 0
            a["inj_excl"] += phi is not None and phi > TAU_FAB
            for j, v in enumerate(votes):
                a["sig"][j] += v == VOTE_FIRED
        for pb, pa in zip(before, after[:len(units)]):
            a["org"] += 1
            a["org_any"] += pa is not None and pa > 0
            a["org_excl"] += pa is not None and pa > TAU_FAB
            a["collateral"] += (pa or 0) > (pb or 0) + 1e-9
        f_before = f1_of(units, before)
        f_after = f1_of(units + inj, after)
        f_ideal = f1_of(units + inj, after[:len(units)] + [1.0] * len(inj))
        if None not in (f_before, f_after, f_ideal):
            a["df1"].append(f_after - f_before)
            if f_before - f_ideal > 1e-9:
                a["eff"].append((f_before - f_after) / (f_before - f_ideal))

    out = {}
    for kind in KINDS:
        if kind not in acc:
            continue
        a = acc[kind]
        df1 = np.array(a["df1"])
        out[kind] = {
            "what": KIND_NOTES[kind], "products": a["products"], "injected": a["inj"],
            "recall_any": _rate(a["inj_any"], a["inj"]),
            "recall_excluded": _rate(a["inj_excl"], a["inj"]),
            "precision_any": _rate(a["inj_any"], a["inj_any"] + a["org_any"]),
            "precision_excluded": _rate(a["inj_excl"], a["inj_excl"] + a["org_excl"]),
            "organic_flag_rate_any": _rate(a["org_any"], a["org"]),
            "organic_flag_rate_excluded": _rate(a["org_excl"], a["org"]),
            "collateral_organic_newly_flagged": a["collateral"],
            "signal_fire_rate_on_injected": {s: _rate(k, a["inj"]) for s, k in zip(SIGNALS, a["sig"])},
            "mean_delta_f1": round(float(df1.mean()), 4) if df1.size else None,
            "share_products_f1_fell": round(float((df1 < -1e-9).mean()), 4) if df1.size else None,
            "median_f1_detection_efficiency": (round(float(np.median(a["eff"])), 4)
                                               if a["eff"] else None),
        }
    tot = {k: sum(acc[kd][k] for kd in acc) for k in ("inj", "inj_any", "inj_excl", "org_any", "org_excl")}
    out["_pooled"] = {
        "injected": tot["inj"],
        "recall_any": _rate(tot["inj_any"], tot["inj"]),
        "recall_excluded": _rate(tot["inj_excl"], tot["inj"]),
        "precision_any": _rate(tot["inj_any"], tot["inj_any"] + tot["org_any"]),
        "precision_excluded": _rate(tot["inj_excl"], tot["inj_excl"] + tot["org_excl"]),
    }
    return out


# ---------------------------------------------------- part 5: threshold fits

def fit_jaccard(products: dict, pools: dict) -> dict:
    """Organic cross-author pairs within a product (the null: real, different
    people) vs planted paraphrase pairs (the positives). The organic curve is
    an UPPER bound on false matches -- it ignores the LSH candidate step, and
    some high-similarity organic pairs are real copies, not chance."""
    hist = np.zeros(DS.NUM_PERM + 1, dtype=np.int64)
    for units in products.values():
        el = [u for u in units if len(DS._normalise(u.text)) >= DS.MIN_TEXT_CHARS
              and not any(m in u.text for m in DS.BOT_MARKERS)]
        if len(el) < 2:
            continue
        sigs = np.stack([DS._signature(DS._shingle_hashes(u.text)) for u in el])
        authors = np.array([u.author_hash for u in el])
        for i in range(len(el) - 1):
            eq = (sigs[i + 1:] == sigs[i]).sum(axis=1)
            hist += np.bincount(eq[authors[i + 1:] != authors[i]], minlength=DS.NUM_PERM + 1)
    n_null = int(hist.sum())
    # Exact duplicates (k = 64) are caught at EVERY threshold, so they carry no
    # information about where the threshold should sit -- and here they are
    # mostly Flipkart rows repeated in the source dataset under synthetic
    # per-row authors (flipkart_loader._synthetic_author), not chance matches.
    exact = int(hist[DS.NUM_PERM])
    near = hist.copy()
    near[DS.NUM_PERM] = 0
    tail = np.cumsum(near[::-1])[::-1]  # near-duplicate pairs with k/64 >= threshold

    rng = random.Random(SEED + 1)
    rows_per_band = DS.NUM_PERM // DS.NUM_BANDS
    edit_rates = (0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50)
    pos = {}
    for e in edit_rates:
        js, cands = [], []
        for t, _, _ in rng.sample(pools["or5"], 300):
            sa = DS._signature(DS._shingle_hashes(t))
            sb = DS._signature(DS._shingle_hashes(perturb(t, e, rng, pools["vocab"])))
            js.append((sa == sb).sum())
            cands.append(any((sa[b * rows_per_band:(b + 1) * rows_per_band]
                              == sb[b * rows_per_band:(b + 1) * rows_per_band]).all()
                             for b in range(DS.NUM_BANDS)))
        pos[e] = (np.array(js), np.array(cands))

    def recall(k: int, e: float) -> float:
        js, c = pos[e]
        return float(((js >= k) & c).mean())

    # Fit: the lowest threshold whose organic near-duplicate rate stays under
    # 1 in 100,000 cross-author pairs -- ~0.3% of units at 300 reviews per
    # product, inside TARGET_FPR. Counting every such organic pair as false
    # makes this conservative: some of them are real edited copies.
    per_pair_budget = 1e-5
    grid = []
    for k in range(16, DS.NUM_PERM + 1):
        grid.append({"threshold": k / DS.NUM_PERM,  # exact k/64: j >= t must hold at k
                     "organic_pairs_at_or_above": int(tail[k]),
                     "organic_rate_per_pair": float(tail[k] / n_null),
                     "paraphrase_recall": {f"edit_{int(e*100)}pct": round(recall(k, e), 3)
                                           for e in edit_rates}})
    ok = [g for g in grid if g["organic_rate_per_pair"] <= per_pair_budget]
    fitted = min(ok, key=lambda g: g["threshold"])["threshold"] if ok else None
    cur_k = int(np.ceil(DS.JACCARD_MIN * DS.NUM_PERM - 1e-9))  # j = k/64 >= JACCARD_MIN
    return {"rule": "lowest threshold with organic cross-author near-duplicate rate "
                    "(exact duplicates excluded) <= 1e-5 per pair",
            "organic_pairs": n_null, "exact_duplicate_pairs": exact,
            "current": DS.JACCARD_MIN, "fitted": fitted,
            "at_current": grid[cur_k - 16],
            "at_fitted": next((g for g in grid if g["threshold"] == fitted), None),
            "grid": grid[::4]}


def fit_templated(df: pd.DataFrame, feat: pd.DataFrame, elec: pd.Series,
                  products: dict) -> dict:
    """Fit on Salminen's nine non-Electronics categories, test on Electronics.
    Rule: maximise recall on GPT-2 text with FPR on human-written OR text <= 1%."""
    truth = df["is_cg"].to_numpy()
    train, test = ~elec.to_numpy(), elec.to_numpy()
    grid = []
    for mc in (20, 40, 60, 80, 100):
        for cov in np.round(np.arange(0.05, 0.81, 0.05), 2):
            fires = templated_fires(feat, mc, cov)
            tr = prf(fires[train], truth[train])
            grid.append({"min_chars": mc, "min_coverage": float(cov),
                         "train_recall": tr["recall"], "train_fpr": tr["fpr"],
                         "train_f1": tr["f1"]})
    ok = [g for g in grid if g["train_fpr"] <= TARGET_FPR]
    best = max(ok, key=lambda g: (g["train_recall"], g["min_coverage"], g["min_chars"]))
    best_f1 = max(grid, key=lambda g: g["train_f1"])

    real = [u for us in products.values() for u in us
            if not (u.source == "amazon" and u.verified_purchase)
            and not (u.source == "reddit" and (u.author_karma or 0) >= HF.TRUST_EXEMPT_KARMA_MIN)]
    real_feat = text_features([u.text for u in real])

    def at(mc, cov):
        fires = templated_fires(feat, mc, cov)
        return {"min_chars": mc, "min_coverage": cov,
                "test_electronics": prf(fires[test], truth[test]),
                "real_corpus_fire_rate_non_exempt": _rate(
                    int(templated_fires(real_feat, mc, cov).sum()), len(real))}

    return {"rule": f"max recall on CG subject to FPR on OR <= {TARGET_FPR} "
                    "(fit: 9 non-Electronics categories; test: Electronics)",
            "current": at(HF.MIN_BOILERPLATE_CHARS, HF.MIN_GENERIC_COVERAGE),
            "fitted": at(best["min_chars"], best["min_coverage"]),
            "max_f1_reference": at(best_f1["min_chars"], best_f1["min_coverage"]),
            "auc_coverage_electronics": _auc(
                np.where(feat["specific"][test], 0.0, feat["coverage"][test]), truth[test])}


def _auc(score: np.ndarray, truth: np.ndarray) -> float:
    from scipy.stats import rankdata
    r = rankdata(score)
    n1, n0 = truth.sum(), (~truth).sum()
    return round(float((r[truth].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)), 4)


def _burst_arrays(times: np.ndarray, authors: np.ndarray):
    """(distinct authors in window, density ratio) per unit -- the two numbers
    _timing_burst_votes thresholds, vectorised. Same inclusive window."""
    order = np.argsort(times, kind="stable")
    t, a = times[order], authors[order]
    w = HF.BURST_WINDOW_HOURS * 3600.0
    span_h = (t[-1] - t[0]) / 3600.0
    if span_h <= 0:
        return None
    expected = len(t) * (HF.BURST_WINDOW_HOURS / span_h)
    lo = np.searchsorted(t, t - w / 2, "left")
    hi = np.searchsorted(t, t + w / 2, "right")
    distinct = np.array([len(set(a[l:h])) for l, h in zip(lo, hi)])
    ratio = (hi - lo) / expected
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    return distinct[inv], ratio[inv]


def fit_burst(products: dict) -> dict:
    """Null: every real timestamp jittered by +-JITTER_DAYS (20 draws) --
    removes same-day coordination, keeps launch/seasonal month-scale shape.
    Positives: m distinct accounts planted within 12 hours, m in {3,5,10,20}."""
    rng = np.random.default_rng(SEED + 2)
    A_grid = (2, 3, 4, 5, 6, 8)
    R_grid = (1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0)
    null_f = np.zeros((len(A_grid), len(R_grid))); null_n = 0
    real_f = np.zeros_like(null_f); real_n = 0
    ms = (3, 5, 10, 20)
    inj_f = {m: np.zeros_like(null_f) for m in ms}; inj_n = {m: 0 for m in ms}

    def tally(dist, ratio, into, mask=None):
        d, r = (dist, ratio) if mask is None else (dist[mask], ratio[mask])
        for i, A in enumerate(A_grid):
            for j, R in enumerate(R_grid):
                into[i, j] += ((d >= A) & (r >= R)).sum()

    checked = 0
    for units in products.values():
        am = [u for u in units if u.source == "amazon" and u.timestamp is not None
              and not getattr(u, "timestamp_inherited", False)]
        if len(am) < 5:
            continue
        t = np.array([u.timestamp.timestamp() for u in am])
        a = np.array([u.author_hash for u in am])
        got = _burst_arrays(t, a)
        if got is None:
            continue
        tally(*got, real_f); real_n += len(am)

        if checked < 25:  # vectorised rule == the module's own votes
            votes = HF._timing_burst_votes(am)
            fired = {i for i, u in enumerate(am)
                     if votes.get(id(u), (None,))[0] == VOTE_FIRED}
            mine = set(np.flatnonzero((got[0] >= HF.MIN_BURST_AUTHORS)
                                      & (got[1] >= HF.BURST_DENSITY_RATIO_MIN)))
            assert fired == mine, "burst vectorisation disagrees with _timing_burst_votes"
            checked += 1

        for _ in range(20):
            tj = t + rng.uniform(-JITTER_DAYS, JITTER_DAYS, len(t)) * 86400
            g = _burst_arrays(tj, a)
            if g is not None:
                tally(*g, null_f); null_n += len(am)
        for m in ms:
            for _ in range(5):
                start = rng.uniform(t.min(), max(t.max() - BURST_SPAN_S, t.min()))
                ti = np.concatenate([t, start + rng.uniform(0, BURST_SPAN_S, m)])
                ai = np.concatenate([a, np.array([f"inj{k}" for k in range(m)])])
                g = _burst_arrays(ti, ai)
                if g is not None:
                    mask = np.zeros(len(ti), bool); mask[len(t):] = True
                    tally(*g, inj_f[m], mask); inj_n[m] += m

    null_r = null_f / null_n
    real_r = real_f / real_n
    inj_r = {m: inj_f[m] / inj_n[m] for m in ms}
    mean_rec = np.mean([inj_r[m] for m in ms], axis=0)
    cands = [(mean_rec[i, j], A, R, i, j) for i, A in enumerate(A_grid) for j, R in enumerate(R_grid)
             if null_r[i, j] <= TARGET_FPR]
    _, A_fit, R_fit, i_f, j_f = max(cands, key=lambda c: (round(c[0], 3), c[1], c[2]))

    def cell(A, R):
        i, j = A_grid.index(A), R_grid.index(R)
        return {"min_authors": A, "ratio_min": R,
                "null_fire_rate": round(float(null_r[i, j]), 5),
                "real_fire_rate": round(float(real_r[i, j]), 5),
                # share of real flags NOT explained by chance arrival -- an
                # upper bound on precision (legit sales spikes also exceed it)
                "precision_upper_bound": round(float(max(0.0, 1 - null_r[i, j] / real_r[i, j])), 4)
                if real_r[i, j] else None,
                "planted_burst_recall": {f"m{m}": round(float(inj_r[m][i, j]), 3) for m in ms}}

    return {"rule": f"max mean recall over planted bursts (m=3,5,10,20) with null fire rate <= {TARGET_FPR}",
            "null": f"real timestamps jittered +-{JITTER_DAYS} days, 20 draws",
            "units": real_n, "current": cell(HF.MIN_BURST_AUTHORS, HF.BURST_DENSITY_RATIO_MIN),
            "fitted": cell(A_fit, R_fit),
            "ratio_has_effect_at_fitted_A": bool(null_r[i_f, 0] != null_r[i_f, -1]),
            "table": [cell(A, R) for A in A_grid for R in R_grid]}


def fit_account_age(profiles: Optional[list]) -> dict:
    if not profiles:
        return {"available": False}
    ages = np.array([r[1] for r in profiles if r[1] is not None], dtype=float)
    cur = HF.ACCOUNT_AGE_SUSPICIOUS_DAYS
    below = int((ages < cur).sum())
    fitted = int(np.floor(np.percentile(ages, TARGET_FPR * 100)))
    return {"rule": f"largest age threshold that catches <= {TARGET_FPR:.0%} of real observed authors on age alone",
            "n_authors": int(ages.size),
            "by_source": {s: int(sum(1 for r in profiles if r[0] == s and r[1] is not None))
                          for s in ("reddit", "youtube")},
            "min_age_days": int(ages.min()),
            "percentiles_days": {p: int(np.percentile(ages, p)) for p in (1, 5, 10, 25, 50)},
            "current": cur, "authors_below_current": below,
            "fpr_upper95_at_current": round((3.0 if below == 0 else below) / ages.size, 4),
            "fitted": fitted,
            "historical_corpus_units_with_age": 0}


def fit_karma(profiles: Optional[list]) -> dict:
    if not profiles:
        return {"available": False}
    red = [(r[1], r[2]) for r in profiles if r[0] == "reddit" and r[2] is not None]
    karma = np.array([k for _, k in red], dtype=float)
    est = np.array([k for a, k in red if a is not None and a >= 365], dtype=float)
    fitted = int(np.percentile(est, 10))
    rng = np.random.default_rng(SEED + 3)
    boots = [np.percentile(rng.choice(est, est.size), 10) for _ in range(N_BOOT)]
    cur = HF.TRUST_EXEMPT_KARMA_MIN
    return {"rule": "10th percentile of karma among Reddit accounts >= 1 year old "
                    "(90% of established accounts clear it; a fresh throwaway cannot)",
            "n_reddit_authors": int(karma.size), "n_established": int(est.size),
            "percentiles_all": {p: int(np.percentile(karma, p)) for p in (10, 25, 50, 75)},
            "current": cur, "share_exempt_at_current": round(float((karma >= cur).mean()), 4),
            "fitted": fitted,
            "fitted_ci95": [int(np.percentile(boots, 2.5)), int(np.percentile(boots, 97.5))],
            "share_exempt_at_fitted": round(float((karma >= fitted).mean()), 4)}


# --------------------------------------------------------------------- main

def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-products", type=int, default=None)
    ap.add_argument("--max-inject", type=int, default=150,
                    help="products per injected campaign type")
    args = ap.parse_args(argv)
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)

    log("loading corpus + sentiment cache")
    products = load_products(args.max_products)
    _check_matches_production(products)
    log(f"{len(products)} products, {sum(map(len, products.values())):,} units")

    log("loading Salminen CG/OR + Electronics sentiment")
    df = load_salminen()
    feat = text_features(df["text_"])
    elec = df["category"] == "Electronics_5"
    elec_sent = salminen_sentiment(df[elec])
    ed = df[elec].assign(sent=elec_sent)
    pools = {
        "or5": [(t, r, s) for t, r, s, cg in zip(ed.text_, ed.rating, ed.sent, ed.is_cg)
                if not cg and r == 5.0 and len(t) >= 80],
        "cg": [(t, float(r), s) for t, r, s, cg in zip(ed.text_, ed.rating, ed.sent, ed.is_cg)
               if cg and len(t) >= 40],
        "cg5": [(t, 5.0, s) for t, r, s, cg in zip(ed.text_, ed.rating, ed.sent, ed.is_cg)
                if cg and r == 5.0 and len(t) >= 60],
    }
    pools["vocab"] = sorted({w.lower() for t, _, _ in pools["or5"] for w in t.split() if w.isalpha()})
    profiles = load_author_profiles()

    out = {"thresholds_current": current_thresholds(), "tau_fab": TAU_FAB,
           "target_fpr": TARGET_FPR, "labels_used": "none human -- construction, proxy, null"}

    log("part 1: firing profile")
    out["p1_firing_profile"], base = firing_profile(products)
    log("part 2: verified-purchase lift")
    out["p2_verified_lift"] = verified_lift(products)
    log("part 3: Salminen CG/OR")
    out["p3_salminen"] = salminen_eval(df, feat, elec, elec_sent)
    log("part 4: injection (current thresholds)")
    campaigns = build_campaigns(products, pools, args.max_inject)
    out["p4_injection"] = evaluate_injection(campaigns, products, base)

    log("part 5: threshold fits")
    fits = {"jaccard": fit_jaccard(products, pools),
            "templated": fit_templated(df, feat, elec, products),
            "burst": fit_burst(products),
            "account_age": fit_account_age(profiles),
            "karma": fit_karma(profiles)}
    out["p5_threshold_fits"] = fits

    # A fit is adopted only if it holds its own false-alarm budget on data it
    # was not fitted on; (c) is the one fit with a held-out split to check.
    fitted, decisions = dict(current_thresholds()), {}
    if fits["jaccard"]["fitted"] is not None:
        fitted["JACCARD_MIN"] = fits["jaccard"]["fitted"]
    held_out_fpr = fits["templated"]["fitted"]["test_electronics"]["fpr"]
    if held_out_fpr <= TARGET_FPR:
        fitted["MIN_BOILERPLATE_CHARS"] = fits["templated"]["fitted"]["min_chars"]
        fitted["MIN_GENERIC_COVERAGE"] = fits["templated"]["fitted"]["min_coverage"]
    else:
        decisions["templated"] = (f"rejected: held-out FPR {held_out_fpr} exceeds "
                                  f"the {TARGET_FPR} budget; current values kept")
    fitted["MIN_BURST_AUTHORS"] = fits["burst"]["fitted"]["min_authors"]
    fitted["BURST_DENSITY_RATIO_MIN"] = fits["burst"]["fitted"]["ratio_min"]
    if fits["account_age"].get("fitted") is not None:
        fitted["ACCOUNT_AGE_SUSPICIOUS_DAYS"] = fits["account_age"]["fitted"]
    if fits["karma"].get("fitted") is not None:
        fitted["TRUST_EXEMPT_KARMA_MIN"] = fits["karma"]["fitted"]
    out["thresholds_fitted"] = fitted
    out["fit_decisions"] = decisions

    log("part 6: re-run with fitted thresholds")
    with patched(fitted):
        out["p6_fitted_firing_profile"], base_fit = firing_profile(products)
        out["p6_fitted_injection"] = evaluate_injection(campaigns, products, base_fit)

    OUT_PATH.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    log(f"wrote {OUT_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
