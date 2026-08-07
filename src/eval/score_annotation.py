"""
E5's analysis: do three humans agree with each other, and does the score agree
with them?

TWO QUESTIONS, IN THIS ORDER, AND THE ORDER IS NOT NEGOTIABLE

    1. AGREEMENT FIRST. Krippendorff's alpha (ordinal) over the three raters.
       If the humans do not agree with each other, "trustworthiness of an
       evidence base" is not being measured consistently, and there is no
       target for the score to be validated against.

    2. VALIDITY SECOND, and only if step 1 passes. Correlation between the
       mean human rating and the Trust Score.

    RUBRIC.txt states the threshold in advance: below about 0.60, revisit the
    rubric with a shared pilot of 10 products and re-rate. This module refuses
    to print the correlation as a headline when alpha is below that, because
    "reporting a strong correlation on top of poor agreement is not a result,
    and an examiner will ask" -- the rubric's own words. A correlation against
    a target nobody can reproduce is a correlation with noise.

WHY ORDINAL AND NOT NOMINAL
    The scale is 1-7 and ordered: a 6-vs-7 disagreement is smaller than a
    1-vs-7 disagreement, and nominal alpha would score both as simply "unequal",
    throwing away the ordering that makes the scale a scale. Ordinal alpha's
    metric also accounts for how the ratings are distributed -- disagreeing
    across a densely used region counts for less than crossing a sparse one.

WHY SPEARMAN AND NOT PEARSON FOR THE VALIDITY STEP
    The human scale is ordinal with 7 points; the Trust Score is continuous on
    0-100. Pearson would assume the human 1-7 spacing is linear in trust, which
    is exactly what a 7-point rubric does not promise. Both are reported, with
    Spearman as the headline.

Run:  python -m src.eval.score_annotation
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from src.eval.sheet_io import find_sheet, read_sheet, sheet_conflicts
from src.trust.constants import SEED

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
ANNOTATION_DIR = DATA_DIR / "annotation"
SCORES = DATA_DIR / "eval" / "corpus_scores.json"
OUT = DATA_DIR / "eval" / "e5_annotation.json"

# Stems, not filenames: annotators return .csv or .xlsx depending on what they
# opened the sheet in, and both are read natively. See src/eval/sheet_io.py for
# why this is not solved by converting once to CSV.
SHEET_STEMS = ("annotation_a", "annotation_b", "annotation_c")
SHEETS = SHEET_STEMS  # back-compat for callers passing explicit sheet names
ALPHA_FLOOR = 0.60  # RUBRIC.txt, stated before any data was collected
RATING_COL = "trust_rating_1_7"


def _stem(name: str) -> str:
    return name.replace(".csv", "").replace(".xlsx", "")


def _who(stem: str) -> str:
    return _stem(stem).replace("annotation_", "")


def load_ratings(directory: Optional[Path] = None,
                 sheets: Sequence[str] = SHEETS) -> dict[str, dict[str, float]]:
    """{annotator: {product_id: rating}}, skipping blanks and bad values."""
    directory = directory or ANNOTATION_DIR
    out: dict[str, dict[str, float]] = {}
    for name in sheets:
        path = find_sheet(directory, _stem(name))
        if path is None:
            continue
        got: dict[str, float] = {}
        for row in read_sheet(path):
            raw = str(row.get(RATING_COL) or "").strip()
            if not raw:
                continue
            try:
                v = float(raw)
            except ValueError:
                continue
            if 1 <= v <= 7:
                got[str(row["product_id"]).strip()] = v
        out[_who(name)] = got
    return out


def krippendorff_alpha_ordinal(ratings: dict[str, dict[str, float]]) -> float:
    """
    Krippendorff's alpha with the ordinal difference metric.

    Implemented directly rather than pulled from a dependency: it is ~30 lines,
    the project already avoids adding packages for small jobs, and an alpha that
    silently uses the NOMINAL metric -- which is what most quick implementations
    default to -- would understate agreement on an ordered scale and could send
    the whole annotation back for a re-rate it did not need.
    """
    by_unit: dict[str, list[float]] = defaultdict(list)
    for per_annotator in ratings.values():
        for pid, v in per_annotator.items():
            by_unit[pid].append(v)
    # Only units rated by >= 2 people are pairable.
    units = {u: vs for u, vs in by_unit.items() if len(vs) >= 2}
    if not units:
        return float("nan")

    values = sorted({v for vs in units.values() for v in vs})
    if len(values) < 2:
        return 1.0  # everyone gave the same value to everything

    index = {v: i for i, v in enumerate(values)}
    n_c = np.zeros(len(values))
    for vs in units.values():
        for v in vs:
            n_c[index[v]] += 1
    n_total = n_c.sum()

    # Ordinal metric: delta^2(c,k) = ( sum_{g=c..k} n_g - (n_c + n_k)/2 )^2
    cum = np.cumsum(n_c)
    delta2 = np.zeros((len(values), len(values)))
    for i in range(len(values)):
        for j in range(len(values)):
            lo, hi = min(i, j), max(i, j)
            span = cum[hi] - (cum[lo - 1] if lo > 0 else 0.0)
            delta2[i, j] = (span - (n_c[i] + n_c[j]) / 2.0) ** 2

    # Observed disagreement
    do = 0.0
    for vs in units.values():
        m = len(vs)
        if m < 2:
            continue
        for a in vs:
            for b in vs:
                do += delta2[index[a], index[b]] / (m - 1)
    do /= n_total

    # Expected disagreement
    de = 0.0
    for i in range(len(values)):
        for j in range(len(values)):
            de += n_c[i] * n_c[j] * delta2[i, j]
    de /= n_total * (n_total - 1)

    return 1.0 - do / de if de else float("nan")


def _spearman(x: Sequence[float], y: Sequence[float]) -> float:
    def rank(a):
        a = np.asarray(a, dtype=float)
        order = a.argsort()
        r = np.empty(len(a), dtype=float)
        r[order] = np.arange(len(a), dtype=float)
        # average ties, or the coefficient is wrong on a 7-point scale where
        # ties are the norm rather than an edge case
        for v in np.unique(a):
            m = a == v
            r[m] = r[m].mean()
        return r
    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _pearson(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def load_trust_scores(path: Optional[Path] = None) -> dict[str, float]:
    path = path or SCORES
    if not path.exists():
        return {}
    return {r["product_id"]: r["trust_score"]
            for r in json.loads(path.read_text(encoding="utf-8"))
            if r.get("trust_score") is not None}


def load_factors(path: Optional[Path] = None) -> dict[str, dict]:
    """{product_id: {f2: .., f3: .., ...}} for the per-factor diagnostics."""
    path = path or SCORES
    if not path.exists():
        return {}
    return {r["product_id"]: (r.get("factors") or {})
            for r in json.loads(path.read_text(encoding="utf-8"))}


def load_sheet_rows(directory: Optional[Path] = None,
                    sheets: Sequence[str] = SHEETS) -> dict[str, list[dict]]:
    """
    {annotator: [full row, ...]} -- the whole sheet, not just the rating.

    QA needs `n_units` and `justification`, which load_ratings deliberately
    drops. Kept separate rather than widening load_ratings, because the analysis
    path should not carry columns it must not look at.
    """
    directory = directory or ANNOTATION_DIR
    out: dict[str, list[dict]] = {}
    for name in sheets:
        path = find_sheet(directory, _stem(name))
        if path is None:
            continue
        out[_who(name)] = read_sheet(path)
    return out


def bootstrap_ci(values_fn, n: int, n_boot: int = 2000, seed: int = SEED,
                 percentiles: tuple[float, float] = (2.5, 97.5)):
    """
    Percentile interval for a statistic over n paired observations.

    `values_fn(idx)` returns the statistic for a resampled index array.

    EVERY coefficient in this module carries one of these, and that is not
    decoration. f4 is available on 15 of the 50 scorable annotated products and
    f3 on 22. A Spearman point estimate at n=15 is exactly the trap E9b and E14
    were built to avoid -- 0.613 looked like it beat 0.550 until the interval
    showed it contained chance.
    """
    if n < 4:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        v = values_fn(idx)
        if v == v:  # skip NaN draws (zero-variance resamples)
            out.append(v)
    if len(out) < 2:
        return float("nan"), float("nan")
    lo, hi = np.percentile(np.array(out), list(percentiles))
    return float(lo), float(hi)


def spearman_with_ci(x: Sequence[float], y: Sequence[float], seed: int = SEED):
    """(rho, lo, hi, n) -- the only correlation reporting form used here."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if n < 3:
        return float("nan"), float("nan"), float("nan"), n
    rho = _spearman(x, y)
    lo, hi = bootstrap_ci(lambda idx: _spearman(x[idx], y[idx]), n, seed=seed)
    return rho, lo, hi, n


# QA thresholds. Stated as constants so a failing annotator is a rule, not a
# judgement made after seeing whose ratings they were.
QA_NUNITS_CONFOUND_MAX = 0.70  # above this they rated evidence VOLUME
QA_MIN_SCALE_POINTS = 4        # below this the 7-point scale was not engaged
QA_UNSUPPORTED_MAX = 0.08      # share of justifications describing absent evidence

# --------------------------------------------------------------- packet checks
#
# ADDED 2026-08-07 after the first three-annotator run, because the checks above
# ALL PASSED for an annotator whose ratings were unusable. Scale engagement,
# n_units correlation and justification distinctness are properties of the
# RATINGS; none of them looks at whether the justification describes the
# evidence the annotator was actually given.
#
# The failure that motivated it: a product with `amazon:1, youtube:72` (and the
# YouTube half about an unrelated cartoon) justified as "many verified buyers
# ... praise its storage and comfort", rated 6. Another with ZERO Amazon units
# justified as "thousands of customer opinions", rated 7.
#
# This is deliberately NOT a plagiarism or authorship test. It asks one narrow,
# checkable question: does the justification assert evidence the packet does not
# contain? That is answerable from the sheet's own `sources` and `n_units`
# columns, with no reference to the Trust Score -- which matters, because
# screening annotators by agreement with the system would guarantee a good
# validation and mean nothing.
_VERIFIED_CLAIM = re.compile(
    r"verified (?:buyer|purchas|review)|amazon (?:buyer|purchas)", re.I)
_VOLUME_CLAIM = re.compile(
    r"thousands|hundreds of (?:review|customer|opinion)|extensive review|"
    r"plenty of (?:review|customer)|many (?:verified|customer) (?:buyer|review|opinion)",
    re.I)
# Scarcity language means the annotator is NOTING the absence, not claiming
# abundance -- "only one verified Amazon review" is a correct observation and
# must not be flagged. This is what separates a real check from a word search.
_SCARCITY = re.compile(
    r"\bonly\b|\bfew\b|\bsingle\b|\bjust one\b|limit(?:ed|ing)|\bno\b|without|"
    # `lack` needed its inflections: "the evidence LACKS verified purchase
    # context" is an annotator correctly noting an absence, and the bare stem
    # missed the -s form, flagging a correct observation as a false claim.
    r"\blacks?\b|\blacking\b|sparse|thin|scarce|handful|absent|missing", re.I)

_AMAZON_COUNT = re.compile(r"amazon:(\d+)")


def unsupported_claims(rows: list[dict]) -> list[dict]:
    """
    Rows whose justification asserts evidence the packet does not contain.

    Two checks, both against the sheet's own metadata:
      - claims verified/Amazon buyers where the product has < 5 Amazon units
      - claims large volume where the product has < 30 units in total
    Either is ignored when the sentence also uses scarcity language.
    """
    out = []
    for r in rows:
        just = str(r.get("justification") or "")
        if not just.strip():
            continue
        sources = str(r.get("sources") or "")
        m = _AMAZON_COUNT.search(sources)
        n_amazon = int(m.group(1)) if m else 0
        try:
            n_units = int(float(r.get("n_units") or 0))
        except (TypeError, ValueError):
            n_units = 0

        # Scarcity is scoped to the SENTENCE making the claim, not the whole
        # justification. "many verified buyers ... while a few mention
        # durability" is an abundance claim followed by an unrelated hedge, and
        # vetoing on the whole text let exactly that case through.
        why = None
        for sentence in re.split(r"(?<=[.!?])\s+", just):
            if _SCARCITY.search(sentence):
                continue
            if n_amazon < 5 and _VERIFIED_CLAIM.search(sentence):
                why = f"claims verified/Amazon buyers, but sources are {sources}"
                break
            if n_units < 30 and _VOLUME_CLAIM.search(sentence):
                why = f"claims large review volume, but n_units = {n_units}"
                break
        if why:
            out.append({"product_id": r.get("product_id"),
                        "rating": r.get(RATING_COL), "why": why,
                        "justification": " ".join(just.split())[:120]})
    return out


def annotator_qa(directory: Optional[Path] = None,
                 sheets: Sequence[str] = SHEETS) -> dict[str, dict]:
    """
    Per-annotator quality checks, run BEFORE agreement.

    Annotator A was checked by hand; B and C must get the identical treatment
    reproducibly, and catching a misread rubric before alpha is computed is the
    difference between a fixable problem and a contaminated study.

    The `n_units` check is the important one. "Rated how much evidence there is"
    is the classic failure of this construct, and it correlates with the real
    thing -- more evidence genuinely IS more trustworthy, which is what f6
    encodes -- so it cannot be caught by eye. A's value was +0.38, which is the
    right magnitude; +0.9 would mean the rubric was not applied.
    """
    out: dict[str, dict] = {}
    for who, rows in load_sheet_rows(directory, sheets).items():
        rated = []
        for r in rows:
            raw = (r.get(RATING_COL) or "").strip()
            try:
                v = float(raw)
            except ValueError:
                continue
            if 1 <= v <= 7:
                rated.append((v, r))
        if not rated:
            out[who] = {"n_rated": 0, "complete": False}
            continue

        vals = [v for v, _ in rated]
        units = [float(r.get("n_units") or 0) for _, r in rated]
        just = [(r.get("justification") or "").strip() for _, r in rated]
        rho_units = _spearman(vals, units) if len(set(units)) > 1 else float("nan")
        scale_points = len(set(vals))

        problems = []
        if rho_units == rho_units and abs(rho_units) > QA_NUNITS_CONFOUND_MAX:
            problems.append(
                f"rating correlates {rho_units:+.2f} with n_units -- this reads "
                f"as rating evidence VOLUME rather than trustworthiness")
        if scale_points < QA_MIN_SCALE_POINTS:
            problems.append(
                f"only {scale_points} of 7 scale points used -- the scale was "
                f"not engaged")
        missing_just = sum(1 for j in just if not j)
        if missing_just:
            problems.append(
                f"{missing_just} ratings have no justification -- the sentence "
                f"is what lets disagreements be adjudicated")
        if len(set(just)) < len(just) * 0.9:
            problems.append(
                f"only {len(set(just))} distinct justifications for "
                f"{len(just)} ratings -- templated rather than considered")

        unsupported = unsupported_claims([r for _, r in rated])
        if len(unsupported) > max(1, QA_UNSUPPORTED_MAX * len(rated)):
            problems.append(
                f"{len(unsupported)} of {len(rated)} justifications describe "
                f"evidence the packet does not contain -- these ratings were "
                f"not made from the evidence and are not usable")

        out[who] = {
            "n_rated": len(rated),
            "n_total": len(rows),
            "complete": len(rated) == len(rows),
            "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "scale_points_used": scale_points,
            "distribution": {int(v): vals.count(v) for v in sorted(set(vals))},
            "spearman_rating_vs_n_units": rho_units,
            "distinct_justifications": len(set(just)),
            "mean_justification_words": float(np.mean([len(j.split()) for j in just])),
            "unsupported_claims": unsupported,
            "problems": problems,
            "passes": not problems,
        }
    return out


def refusal_gate_analysis(mean_human: dict[str, float],
                          trust: dict[str, float],
                          seed: int = SEED) -> dict:
    """
    Does the system decline exactly where humans say the evidence is too thin?

    10 of the 60 annotated products have NO trust score -- they fell below
    N_MIN and `compute_trust_score` refused them. Those products otherwise drop
    out of every correlation, so this turns the sample-size limitation into the
    cleanest result available: a refusal is a first-class output of the system
    and this is the only direct test of whether it is a CORRECT one.

    Preliminary with annotator A alone: refused 2.90 vs scored 4.34, and no
    refused product rated above 4.
    """
    refused = [v for p, v in mean_human.items() if p not in trust]
    scored = [v for p, v in mean_human.items() if p in trust]
    if len(refused) < 2 or len(scored) < 2:
        return {"n_refused": len(refused), "n_scored": len(scored),
                "testable": False}

    r = np.asarray(refused, float)
    s = np.asarray(scored, float)
    diff = float(s.mean() - r.mean())

    rng = np.random.default_rng(seed)
    draws = [float(rng.choice(s, len(s)).mean() - rng.choice(r, len(r)).mean())
             for _ in range(2000)]
    lo, hi = np.percentile(np.array(draws), [2.5, 97.5])

    return {
        "n_refused": len(refused), "n_scored": len(scored),
        "mean_refused": float(r.mean()), "mean_scored": float(s.mean()),
        "max_refused": float(r.max()),
        "difference": diff, "difference_ci": [float(lo), float(hi)],
        # The interval excluding zero is the claim: refusals are not arbitrary.
        "gate_agrees_with_humans": bool(lo > 0),
        "testable": True,
    }


def per_factor_correlations(mean_human: dict[str, float],
                            factors: dict[str, dict],
                            seed: int = SEED) -> dict[str, dict]:
    """
    Which factors actually track human judgement?

    The most informative analysis available, because it scores each factor
    against an EXTERNAL target rather than against the other factors. Entropy
    weighting allocates by relative variance and cannot tell a factor that
    measures trustworthiness from one that merely varies.

    n IS REPORTED FOR EVERY COEFFICIENT AND IS NOT THE SAME ACROSS THEM. f4 is
    available on ~15 of the annotated-and-scored products, f3 on ~22, the rest
    on ~50. Comparing a rho at n=15 against one at n=50 as though they were
    equally supported is the specific misreading the intervals exist to block.
    """
    out: dict[str, dict] = {}
    for key in ("f1", "f2", "f3", "f4", "f5", "f6"):
        pairs = [(mean_human[p], factors[p][key])
                 for p in mean_human
                 if p in factors and factors[p].get(key) is not None]
        if len(pairs) < 3:
            out[key] = {"n": len(pairs), "rho": float("nan"),
                        "ci": [float("nan"), float("nan")], "testable": False}
            continue
        h = [a for a, _ in pairs]
        f = [b for _, b in pairs]
        # A factor that is CONSTANT over the annotated products has no rank
        # order to correlate, and Spearman is undefined rather than zero. f3 is
        # exactly this case: it is 1.0 for every product without a declared
        # sponsored video, so on a 60-product sample it is very nearly a
        # constant. Reporting NaN hides the reason; this names it.
        if len(set(f)) < 2:
            out[key] = {"n": len(pairs), "rho": float("nan"),
                        "ci": [float("nan"), float("nan")], "testable": False,
                        "reason": "factor is constant over these products -- "
                                  "no rank order to correlate"}
            continue
        rho, lo, hi, n = spearman_with_ci(h, f, seed=seed)
        out[key] = {"n": n, "rho": rho, "ci": [lo, hi],
                    "testable": True,
                    # Does the interval exclude zero? At n=15 it usually will
                    # not, and that is the honest answer rather than a failure.
                    "excludes_zero": bool(lo == lo and (lo > 0 or hi < 0))}
    return out


def analyse(ratings, trust) -> dict:
    per_unit = defaultdict(list)
    for per_annotator in ratings.values():
        for pid, v in per_annotator.items():
            per_unit[pid].append(v)

    alpha = krippendorff_alpha_ordinal(ratings)
    names = sorted(ratings)
    pairwise = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = sorted(set(ratings[a]) & set(ratings[b]))
            if len(shared) >= 3:
                pairwise[f"{a}-{b}"] = _spearman([ratings[a][p] for p in shared],
                                                 [ratings[b][p] for p in shared])

    complete = [p for p, vs in per_unit.items() if len(vs) == len(ratings)]
    matched = [p for p in complete if p in trust]
    mean_human = [float(np.mean(per_unit[p])) for p in matched]
    system = [trust[p] for p in matched]

    # Mean human rating over EVERY completely-rated product, including the ones
    # the system refused -- the refusal analysis needs exactly those.
    mean_by_product = {p: float(np.mean(per_unit[p])) for p in complete}

    if len(matched) >= 3:
        rho, rho_lo, rho_hi, _ = spearman_with_ci(mean_human, system)
    else:
        rho = rho_lo = rho_hi = float("nan")

    return {
        "n_annotators": len(ratings),
        "rated_per_annotator": {k: len(v) for k, v in ratings.items()},
        "n_products_all_rated": len(complete),
        "n_matched_to_score": len(matched),
        "krippendorff_alpha_ordinal": alpha,
        "alpha_floor": ALPHA_FLOOR,
        "alpha_passes": bool(alpha == alpha and alpha >= ALPHA_FLOOR),
        "pairwise_spearman": pairwise,
        "spearman_human_vs_score": rho,
        "spearman_ci": [rho_lo, rho_hi],
        "pearson_human_vs_score": _pearson(mean_human, system) if len(matched) >= 3 else float("nan"),
        "mean_human_rating": float(np.mean(mean_human)) if mean_human else float("nan"),
        "refusal_gate": refusal_gate_analysis(mean_by_product, trust),
        "per_factor": per_factor_correlations(mean_by_product, load_factors()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=None)
    args = ap.parse_args()

    # A sheet present as BOTH .csv and .xlsx means one of them is stale, and
    # picking silently is how an analysis reports ratings nobody gave.
    conflicts = sheet_conflicts(args.dir or ANNOTATION_DIR, SHEET_STEMS)
    if conflicts:
        print(f"  !! {conflicts} exist as BOTH .csv and .xlsx.")
        print("     Reading the .csv. Delete whichever is not the annotator's")
        print("     real submission before trusting these numbers.\n")

    ratings = load_ratings(args.dir)
    ratings = {k: v for k, v in ratings.items() if v}
    if not ratings:
        print("  No ratings found yet.")
        print(f"  Fill {RATING_COL} in annotation_a/_b/_c.csv, then re-run.")
        print("  Evidence to read: data/annotation/evidence_packets.html")
        return 1

    r = analyse(ratings, load_trust_scores())
    print("=" * 68)
    print("E5  TRUSTWORTHINESS ANNOTATION")
    print("=" * 68)
    print(f"\n  annotators {r['n_annotators']}   rated {r['rated_per_annotator']}")
    print(f"  products rated by all: {r['n_products_all_rated']}")

    # ---------------------------------------------------------- STEP 0: QA
    print("\n  STEP 0 -- ANNOTATOR QA (run before agreement, not after)")
    qa = annotator_qa(args.dir)
    for who, q in sorted(qa.items()):
        if not q.get("n_rated"):
            continue
        print(f"    {who}: {q['n_rated']}/{q['n_total']} rated   "
              f"mean {q['mean']:.2f} sd {q['sd']:.2f}   "
              f"{q['scale_points_used']}/7 scale points")
        print(f"       spearman(rating, n_units) {q['spearman_rating_vs_n_units']:+.3f}"
              f"   (confound limit {QA_NUNITS_CONFOUND_MAX})")
        print(f"       justifications: {q['distinct_justifications']} distinct, "
              f"mean {q['mean_justification_words']:.0f} words")
        # ALWAYS shown, not only when over threshold. This is a weak lexical
        # signal whose job is to surface candidates for a human to read, not to
        # adjudicate an annotator. Hiding sub-threshold hits would have hidden
        # the three that mattered.
        for x in q.get("unsupported_claims", []):
            print(f"       ?  [{x['rating']}] {x['why']}")
            print(f"          \"{x['justification'][:88]}\"")
        for p in q["problems"]:
            print(f"       !! {p}")
    failing = [w for w, q in qa.items() if q.get("n_rated") and not q["passes"]]
    if failing:
        print(f"\n    QA FAILED for {failing}. Resolve before trusting alpha --")
        print("    agreement computed over a misread rubric is not agreement.")
    r["annotator_qa"] = qa

    print("\n  STEP 1 -- AGREEMENT (this gates everything below)")
    print(f"    Krippendorff's alpha (ordinal)  {r['krippendorff_alpha_ordinal']:.4f}"
          f"   floor {r['alpha_floor']}")
    for k, v in r["pairwise_spearman"].items():
        print(f"    pairwise spearman {k}          {v:+.4f}")

    if r["n_annotators"] < 2:
        # Distinct from failing the floor: with one rater there is nothing to
        # agree WITH. Saying "below the floor" here would report a study as
        # failed when it has merely not finished.
        print("\n    UNDEFINED -- agreement needs at least two annotators.")
        print("    Everything below is PRELIMINARY and must not be reported.")
    elif not r["alpha_passes"]:
        print("\n    BELOW THE FLOOR. The construct is not being measured")
        print("    consistently, so the score has no stable target to be")
        print("    validated against. RUBRIC.txt's remedy: revisit the rubric")
        print("    with a shared pilot of 10 products, then re-rate.")
        print("\n    The score correlation is deliberately NOT the headline here.")
        print("    Reporting one on top of poor agreement is not a result.")

    # -------------------------------------------- STEP 2a: the refusal gate
    g = r["refusal_gate"]
    print("\n  STEP 2a -- REFUSAL GATE  (the products with no score at all)")
    if not g.get("testable"):
        print(f"    not testable: {g['n_refused']} refused, {g['n_scored']} scored")
    else:
        print(f"    refused by the system  n={g['n_refused']:<3} "
              f"mean human {g['mean_refused']:.2f}   max {g['max_refused']:.1f}")
        print(f"    scored by the system   n={g['n_scored']:<3} "
              f"mean human {g['mean_scored']:.2f}")
        print(f"    difference {g['difference']:+.2f}  "
              f"95% CI [{g['difference_ci'][0]:+.2f}, {g['difference_ci'][1]:+.2f}]")
        if g["gate_agrees_with_humans"]:
            print("    -> the interval excludes zero: the system declines where")
            print("       humans also judge the evidence too thin. A refusal is a")
            print("       first-class output, and this is the test that it is a")
            print("       CORRECT one.")
        else:
            print("    -> the interval contains zero: refusals are not")
            print("       distinguishable from scored products on human rating.")

    print(f"\n  STEP 2b -- VALIDITY   (n = {r['n_matched_to_score']} products)")
    print(f"    spearman(mean human, Trust Score)  {r['spearman_human_vs_score']:+.4f}"
          f"   95% CI [{r['spearman_ci'][0]:+.4f}, {r['spearman_ci'][1]:+.4f}]")
    print(f"    pearson                            {r['pearson_human_vs_score']:+.4f}")
    if r["alpha_passes"]:
        print("\n    Alpha cleared the floor, so this correlation is interpretable.")
    else:
        print("\n    Interpret only after alpha clears the floor.")

    # ------------------------------------------ STEP 2c: per-factor diagnostics
    print("\n  STEP 2c -- WHICH FACTORS TRACK HUMAN JUDGEMENT")
    print(f"    {'factor':<8}{'n':>5}{'rho':>9}{'95% CI':>22}")
    for key, d in r["per_factor"].items():
        if not d["testable"]:
            why = d.get("reason", "not available on enough products")
            print(f"    {key:<8}{d['n']:>5}       -- {why}")
            continue
        star = " *" if d["excludes_zero"] else ""
        print(f"    {key:<8}{d['n']:>5}{d['rho']:>+9.3f}"
              f"   [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]{star}")
    print("\n    * = interval excludes zero. n DIFFERS BY FACTOR and comparing")
    print("    a rho at n=15 against one at n=50 as though equally supported is")
    print("    the specific misreading these intervals exist to block.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(r, indent=2), encoding="utf-8")
    print(f"\n  written to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
