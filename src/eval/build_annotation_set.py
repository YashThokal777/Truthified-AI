"""
E5 - build the 60-product human validation set.

This is the irreducible manual work and the most important experiment in the
project. Everything else measures a component; this measures whether the Trust
Score means anything at all.

WHY IT CANNOT BE REPLACED BY A DATASET
    No public dataset rates "how trustworthy is this body of evidence", because
    that construct is this project's own contribution. Correlating it with human
    judgement is the validation.

THE SAMPLING IS THE EXPERIMENT
    The most common way to waste this work is to sample 60 products at random.
    Real corpora are dominated by ordinary, mildly-positive, adequately-reviewed
    products, so a random sample produces 60 near-identical cases, annotators
    rate them all 4-5 out of 7, variance collapses, and Spearman's rho is
    meaningless no matter how good the Trust Score is.

    So the sample is stratified across five deliberately different strata:

      popular        lots of evidence, mainstream       expect HIGH
      thin           barely enough to score             expect LOW-MID
      contradictory  sources disagree (high f4 penalty) expect LOW-MID
      suspicious     bursty arrivals / low credibility  expect LOW
      obscure        little discussion anywhere         expect MID

    Strata are chosen from SIGNALS, never from the Trust Score itself -- that
    would be circular, selecting products the score already rates low and then
    congratulating it for rating them low.

WHAT ANNOTATORS RATE
    The trustworthiness of the EVIDENCE, not the quality of the product.
    "Is this a good pair of headphones?" and "can I believe what these reviews
    tell me?" are different questions, and conflating them is the failure mode
    the rubric exists to prevent.

Run:  python -m src.eval.build_annotation_set
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.data.audit import _load_corpus
from src.trust.constants import N_MIN, N_SRC

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
OUT_DIR = DATA_DIR / "annotation"
# NO LOCAL SOURCE LIST. src.data.audit.SOURCE_CACHES is the single place a
# collector is registered; see load_corpus() for what a second copy cost.

N_PRODUCTS = 60
STRATA = ["popular", "thin", "contradictory", "suspicious", "obscure"]

RUBRIC = """\
E5 ANNOTATION RUBRIC - Trustworthiness of the Evidence Base
===========================================================

YOU ARE NOT RATING THE PRODUCT.
You are rating how much you would trust what this collection of reviews and
comments tells you. A superb product can have a untrustworthy evidence base
(astroturfed launch), and a mediocre product can have an excellent one
(hundreds of detailed, independent, consistent complaints).

Ask yourself: "If I had only this evidence, how confident would I be that I
know what owning this product is actually like?"

SCALE
  7  Very trustworthy   Plentiful, detailed, independent evidence. Sources
                        agree. Reviews read as lived experience: specifics,
                        trade-offs, mixed opinions from the same person.
  6  Trustworthy        As above with a minor reservation.
  5  Somewhat trustworthy  Mostly credible, some thin or generic patches.
  4  Neutral / unsure   Genuinely cannot tell. Use this sparingly.
  3  Somewhat untrustworthy  Noticeable problems: repetitive phrasing, clustered
                        dates, suspiciously uniform praise.
  2  Untrustworthy      Strong signs of manipulation, or so little evidence that
                        any conclusion would be a guess.
  1  Very untrustworthy Obvious campaign, or effectively no usable evidence.

CUES THAT LOWER TRUST
  - Many reviews within a few days, especially near launch
  - Near-identical phrasing or structure across reviewers
  - Uniform 5-star praise with no specifics and no trade-offs
  - Reviewers with no history, or histories of only 5-star reviews
  - Undisclosed promotional language ("use my code", "link in bio")
  - One platform glowing while another is scathing, with no explanation
  - Reviews describing a different product (merged listings)

CUES THAT RAISE TRUST
  - Specific, verifiable detail ("dropped to 40% battery after 6 hours at 70%")
  - Balanced reviews: the same person naming a strength and a weakness
  - Long-tailed arrivals spread over months or years
  - Independent sources reaching the same conclusion by different routes
  - Reviewers with varied rating histories
  - Follow-up edits ("update after 6 months: the hinge cracked")

PROCEDURE
  1. Read at least 15 units per product, sampled across the date range, not
     just the top-voted ones.
  2. Rate 1-7. Write ONE SENTENCE of justification. The sentence is not
     optional -- it is what lets disagreements be adjudicated afterwards.
  3. Do NOT look at the system's Trust Score, and do not discuss products with
     other annotators until all three of you have finished. Both would
     contaminate the independence the agreement statistic depends on.
  4. Flag anything odd in the notes column.

AGREEMENT
  Three annotators rate all 60 products independently. Report Krippendorff's
  alpha (ordinal). Below about 0.60, the construct is not being measured
  consistently: revisit the rubric with a shared pilot of 10 products, then
  re-rate. Reporting a strong correlation on top of poor agreement is not a
  result, and an examiner will ask.
"""


def load_corpus() -> dict[str, list[dict]]:
    """
    Every cached unit, grouped by product.

    DELEGATES to src.data.audit._load_corpus, which owns the canonical source
    list. This function used to carry its own CACHES constant, and it drifted
    the moment a source was added: `flipkart_cache.jsonl` landed 2026-07-30 and
    was never added here, so for the whole of that week the E5 sampler could not
    see 7,209 Flipkart units.

    The damage was not "slightly wrong counts". Stratification is computed from
    n_units, so IN-PIGEON-KETTLE15 was profiled at 27 units when it has 772, and
    IN-CROMPTON-DAC75 at 37 when it has 802 -- both landed in `obscure`, the
    stratum for products with little discussion anywhere, when they are among
    the best-evidenced products in the corpus. It also meant the Indian half of
    the corpus, which the demo is built around, was effectively excluded from
    the validation set, and that the sheets would have told annotators "27
    units" for a product with 772. That is a rating the rubric drives directly:
    "so little evidence that any conclusion would be a guess" is a 2.
    """
    by_product: dict[str, list[dict]] = defaultdict(list)
    rows, _ = _load_corpus()
    for rec in rows:
        by_product[rec["product_id"]].append(rec)
    return by_product


def load_titles() -> dict[str, str]:
    meta = DATA_DIR / "meta_cache.jsonl"
    if not meta.exists():
        return {}
    out = {}
    for line in meta.open(encoding="utf-8"):
        line = line.strip()
        if line:
            rec = json.loads(line)
            out[rec["product_id"]] = rec.get("canonical_title", "")
    return out


def _days_span(units: list[dict]) -> float:
    stamps = []
    for u in units:
        try:
            stamps.append(datetime.fromisoformat(u["timestamp"]).timestamp())
        except (ValueError, KeyError, TypeError):
            continue
    if len(stamps) < 2:
        return 0.0
    return (max(stamps) - min(stamps)) / 86400.0


def profile(product_id: str, units: list[dict]) -> dict:
    """
    Signal-based profile used for stratification.

    Deliberately computed from raw evidence only -- never from the Trust Score,
    which would make the selection circular.
    """
    sources = Counter(u.get("source", "amazon") for u in units)
    ratings = [u["rating"] for u in units if u.get("rating") is not None]
    span = _days_span(units)

    # Crude burst proxy: units per day at the busiest concentration.
    density = len(units) / span if span > 0 else float(len(units))

    return {
        "product_id": product_id,
        "n_units": len(units),
        "n_sources": len(sources),
        "sources": dict(sources),
        "span_days": span,
        "density": density,
        "mean_rating": statistics.mean(ratings) if ratings else None,
        "rating_sd": statistics.pstdev(ratings) if len(ratings) > 1 else 0.0,
        "extreme_share": (sum(1 for r in ratings if r in (1.0, 5.0)) / len(ratings))
        if ratings else 0.0,
        "scorable": len(units) >= N_MIN,
    }


def assign_stratum(p: dict) -> str:
    """
    Assign a product to a stratum from evidence signals.

    Order matters: the more diagnostic conditions are tested first so a product
    that is both thin and obscure lands in `thin`, which is the more useful
    stratum for this experiment.
    """
    if not p["scorable"] or p["n_units"] < N_MIN + 5:
        return "thin"
    if p["n_sources"] >= 2 and min(p["sources"].values()) >= N_SRC:
        return "contradictory"  # multi-source: the only place f4 can be checked
    if p["density"] > 1.5 or p["extreme_share"] > 0.90:
        return "suspicious"     # many units in few days, or all-or-nothing ratings
    if p["n_units"] >= 100:
        return "popular"
    return "obscure"


def select(profiles: list[dict], n: int = N_PRODUCTS, seed: int = 20260726) -> list[dict]:
    """Even quota per stratum, backfilled from the largest strata if short."""
    rng = random.Random(seed)
    buckets: dict[str, list[dict]] = defaultdict(list)
    for p in profiles:
        buckets[assign_stratum(p)].append(p)
    for b in buckets.values():
        rng.shuffle(b)

    per = max(1, n // len(STRATA))
    chosen: list[dict] = []
    for s in STRATA:
        for p in buckets.get(s, [])[:per]:
            chosen.append({**p, "stratum": s})

    if len(chosen) < n:  # backfill
        taken = {p["product_id"] for p in chosen}
        pool = [{**p, "stratum": assign_stratum(p)}
                for p in profiles if p["product_id"] not in taken]
        rng.shuffle(pool)
        chosen.extend(pool[: n - len(chosen)])

    rng.shuffle(chosen)  # so annotators cannot infer the stratum from position
    return chosen[:n]


def write_outputs(chosen: list[dict], titles: dict[str, str],
                  annotators: list[str], out_dir: Path = OUT_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    (out_dir / "RUBRIC.txt").write_text(RUBRIC, encoding="utf-8")
    written.append(out_dir / "RUBRIC.txt")

    for annotator in annotators:
        path = out_dir / f"annotation_{annotator}.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["product_id", "title", "n_units", "sources",
                        "trust_rating_1_7", "justification", "notes"])
            for p in chosen:
                # stratum deliberately omitted: knowing a product was picked as
                # "suspicious" would bias the rating it receives.
                w.writerow([
                    p["product_id"],
                    (titles.get(p["product_id"], "") or "")[:90],
                    p["n_units"],
                    ",".join(f"{k}:{v}" for k, v in sorted(p["sources"].items())),
                    "", "", "",
                ])
        written.append(path)

    # Kept separate so it is not opened alongside the annotation sheets.
    key = out_dir / "_strata_key_DO_NOT_SHOW_ANNOTATORS.csv"
    with key.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["product_id", "stratum", "n_units", "n_sources",
                    "span_days", "density", "mean_rating", "extreme_share"])
        for p in chosen:
            w.writerow([p["product_id"], p["stratum"], p["n_units"], p["n_sources"],
                        f"{p['span_days']:.1f}", f"{p['density']:.3f}",
                        f"{p['mean_rating']:.2f}" if p["mean_rating"] else "",
                        f"{p['extreme_share']:.2f}"])
    written.append(key)
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the E5 annotation set")
    ap.add_argument("-n", type=int, default=N_PRODUCTS)
    ap.add_argument("--annotators", nargs="+", default=["a", "b", "c"])
    args = ap.parse_args()

    corpus = load_corpus()
    if not corpus:
        print("No corpus found. Run: python -m src.collect.amazon_loader")
        return 1

    profiles = [profile(pid, units) for pid, units in corpus.items()]
    scorable = [p for p in profiles if p["scorable"]]

    print(f"  products in corpus   {len(profiles)}")
    print(f"  scorable (>= {N_MIN})     {len(scorable)}")
    counts = Counter(assign_stratum(p) for p in profiles)
    print("  strata available     " + ", ".join(f"{s}={counts.get(s, 0)}" for s in STRATA))

    if len(scorable) < args.n:
        print()
        print(f"  [!] Only {len(scorable)} scorable products, {args.n} needed.")
        print("      Rebuild the corpus first: python -m src.collect.amazon_loader")
        print("      Writing what is available so the format can be reviewed.")

    chosen = select(profiles, n=min(args.n, max(len(profiles), 1)))
    written = write_outputs(chosen, load_titles(), args.annotators)

    print(f"\n  selected             {len(chosen)}")
    print("  stratum balance      " + ", ".join(
        f"{s}={sum(1 for p in chosen if p['stratum'] == s)}" for s in STRATA))
    print("\n  written:")
    for p in written:
        print(f"    {p.relative_to(DATA_DIR.parent)}")
    print("\n  Give each annotator RUBRIC.txt and their own CSV only.")
    print("  Do not share the strata key, and do not show anyone the Trust Score")
    print("  until all three sheets are complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
