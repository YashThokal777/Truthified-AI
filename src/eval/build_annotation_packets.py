"""
E5's missing half: the evidence the annotators are supposed to read.

WHY THIS EXISTS
    `build_annotation_set.py` produced annotation_{a,b,c}.csv -- 60 products
    with product_id, title, n_units and a source breakdown -- and RUBRIC.txt
    tells the annotator to "read at least 15 units per product, sampled across
    the date range". Nothing gave them the units. The rating sheet was
    unusable on its own, which is why E5 could not start.

    This builds the reading material: one self-contained HTML file, 60 products,
    a fixed sample of units each.

THE THREE RULES THAT MAKE THE AGREEMENT STATISTIC MEAN ANYTHING

    1. ALL THREE ANNOTATORS SEE THE SAME UNITS. The sample is drawn from a fixed
       seed and written once. If each annotator saw a different sample,
       Krippendorff's alpha would measure sampling variation as if it were
       disagreement, and a low alpha would be uninterpretable -- you could not
       tell "the rubric is unclear" from "they read different reviews".

    2. NOTHING FROM THE SYSTEM APPEARS. No Trust Score, no factor values, no
       phi, no sentiment label, no band. E5 exists to test whether the score
       agrees with human judgement, and a human who has seen the score is no
       longer independent of it. This is the same blinding argument
       build_f1_validation makes, and it matters more here, because E5 is the
       validation of the project's own construct.

    3. SAMPLED ACROSS THE DATE RANGE, NOT BY PROMINENCE. Taking the top-voted or
       first-N units would systematically show the annotator the most engaging
       reviews, which are not representative of the arrival pattern the rubric
       asks them to judge ("many reviews within a few days", "long-tailed
       arrivals"). Units are ordered by time and sampled at even intervals, so
       clustering is visible rather than hidden by the sampling.

WHAT THE ANNOTATOR SEES PER UNIT
    date, source, star rating, verified-purchase flag, helpful votes, an
    anonymous author tag, and the text. Every one of those is named in the
    rubric as a cue -- ratings for "uniform 5-star praise", dates for "clustered
    dates", the author tag so "the same person wrote six of these" is visible
    without exposing an identifier.

Run:  python -m src.eval.build_annotation_packets
"""

from __future__ import annotations

import argparse
import csv
import html
import json
from collections import defaultdict
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from src.trust.constants import SEED

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
ANNOTATION_DIR = DATA_DIR / "annotation"
SHEET = ANNOTATION_DIR / "annotation_a.csv"
OUT_HTML = ANNOTATION_DIR / "evidence_packets.html"

UNITS_PER_PRODUCT = 20   # rubric asks for >= 15; 20 leaves room to skim past duds
MIN_WORDS = 3            # a one-word unit gives an annotator nothing to judge


def load_sheet(path: Optional[Path] = None) -> list[dict]:
    path = path or SHEET
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


# A population this size or larger gets to show its OWN shape (a burst, a
# long tail) rather than one or two token units an annotator cannot read any
# pattern from at all. See _split_proportionally's own docstring for the bug
# this floor coexists with fixing.
MIN_VISIBLE_PER_POPULATION = 4


def _split_proportionally(n_timed: int, n_untimed: int, k: int,
                          floor: int = MIN_VISIBLE_PER_POPULATION) -> tuple[int, int]:
    """
    How many of the k sample slots go to the timed population vs. the
    untimed one.

    REPLACES A REAL BUG, FOUND 2026-08-29 reading an actual evidence packet:
    the previous rule was `n_timed = min(len(timed), k - min(len(untimed),
    k // 4))` -- untimed's slot count was CAPPED at k//4 regardless of how
    much of the real evidence was actually untimed. For IN-CANON-EOS3000D
    (1021 Flipkart units, no timestamps; 80 YouTube units, timestamped) that
    produced a 20-unit sample that was 75% YouTube and 25% Flipkart, the
    exact inverse of the product's real 93%-Flipkart evidence base -- an
    annotator reading it would see page after page of YouTube "great video!"
    chatter and a handful of the real reviews, and could reasonably rate the
    evidence as thinner and noisier than it actually is.

    Proportional to the REAL population sizes now, with `floor` as a
    visibility guarantee for whichever side is smaller (so a genuinely
    YouTube-light product doesn't disappear from a Flipkart-heavy sample
    entirely) -- not a fixed quota that ignores how the evidence is actually
    distributed.
    """
    if n_timed == 0:
        return 0, min(k, n_untimed)
    if n_untimed == 0:
        return min(k, n_timed), 0

    total = n_timed + n_untimed
    a = round(k * n_timed / total)
    b = k - a
    f = min(floor, n_timed, n_untimed)
    if a < f:
        b -= (f - a)
        a = f
    if b < f:
        a -= (f - b)
        b = f
    a = min(a, n_timed)
    b = min(b, n_untimed)

    # Rounding/flooring can leave the two slightly short of k; hand any
    # leftover to whichever side still has real units left to give.
    leftover = k - a - b
    if leftover > 0:
        give_a = min(leftover, n_timed - a)
        a += give_a
        leftover -= give_a
        b += min(leftover, n_untimed - b)
    return a, b


def sample_across_time(units: Sequence, k: int = UNITS_PER_PRODUCT,
                       seed: int = SEED) -> list:
    """
    Up to `k` units spread evenly across the product's time span.

    Units with no timestamp (Flipkart supplies none) are appended at the end
    rather than dropped -- they are real evidence, and dropping a whole source
    would misrepresent the evidence base the annotator is rating. How many of
    each this function actually samples is `_split_proportionally`'s job; see
    that function's own docstring for the bug this used to have.
    """
    timed = [u for u in units if getattr(u, "timestamp", None) is not None]
    untimed = [u for u in units if getattr(u, "timestamp", None) is None]
    timed.sort(key=lambda u: u.timestamp)

    if len(timed) + len(untimed) <= k:
        return timed + untimed

    n_timed, n_untimed = _split_proportionally(len(timed), len(untimed), k)
    if n_timed and len(timed) > n_timed:
        # Even intervals, not a random draw: a random sample of a bursty stream
        # can miss the burst entirely, and the burst is exactly what the rubric
        # asks the annotator to notice.
        picks = np.linspace(0, len(timed) - 1, n_timed).round().astype(int)
        chosen_timed = [timed[i] for i in sorted(set(picks.tolist()))]
    else:
        chosen_timed = timed[:n_timed]

    rng = np.random.default_rng(seed)
    if untimed and n_untimed > 0:
        idx = rng.choice(len(untimed), size=min(n_untimed, len(untimed)), replace=False)
        chosen_untimed = [untimed[int(i)] for i in sorted(idx)]
    else:
        chosen_untimed = []
    return chosen_timed + chosen_untimed


def _author_tags(units: Sequence) -> dict:
    """Stable, anonymous per-product author labels: A1, A2, ... ."""
    tags, out = {}, {}
    for u in units:
        h = getattr(u, "author_hash", None) or "?"
        if h not in tags:
            tags[h] = f"A{len(tags) + 1}"
        out[id(u)] = tags[h]
    return out


def _unit_html(u, tag: str) -> str:
    ts = getattr(u, "timestamp", None)
    date = ts.strftime("%Y-%m-%d") if ts is not None else "no date"
    rating = getattr(u, "rating", None)
    stars = f"{'★' * int(rating)}{'☆' * (5 - int(rating))}" if rating else "—"
    vp = getattr(u, "verified_purchase", None)
    hv = getattr(u, "helpful_vote", None) or 0
    meta = [date, html.escape(str(getattr(u, "source", "?"))), stars, tag]
    if vp is True:
        meta.append("verified")
    elif vp is False:
        meta.append("NOT verified")
    if hv:
        meta.append(f"{hv} helpful")
    text = html.escape((getattr(u, "text", "") or "").strip())
    return (f'<div class="u"><div class="m">{" · ".join(meta)}</div>'
            f'<div class="t">{text}</div></div>')


def build_html(products: list[dict], units_by_product: dict) -> str:
    css = """
    body{font:16px/1.6 -apple-system,Segoe UI,Roboto,sans-serif;max-width:900px;
         margin:0 auto;padding:24px;color:#1a1a1a}
    h1{font-size:24px} h2{font-size:19px;margin-top:44px;border-top:2px solid #333;
       padding-top:16px}
    .hd{background:#f4f4f4;padding:10px 14px;border-radius:6px;font-size:14px;
        color:#444;margin-bottom:14px}
    .u{border-left:3px solid #ddd;padding:6px 0 6px 14px;margin:14px 0}
    .m{font-size:12.5px;color:#666;margin-bottom:4px}
    .t{white-space:pre-wrap}
    .toc{columns:2;font-size:14px} .toc a{text-decoration:none}
    .warn{background:#fff6d9;border:1px solid #e8cf7a;padding:12px 16px;
          border-radius:6px;margin:18px 0}
    @media print{h2{page-break-before:always}}
    """
    parts = [f"<style>{css}</style>",
             "<h1>E5 — Evidence packets for trustworthiness annotation</h1>",
             '<div class="warn"><b>Before you start:</b> read RUBRIC.txt. '
             'You are rating <b>how much you would trust this body of evidence</b>, '
             'not how good the product is. Record ratings in your own sheet '
             '(annotation_a / _b / _c.csv). Do not discuss products with the other '
             'annotators until all three of you have finished.</div>',
             '<div class="toc">']
    for i, p in enumerate(products, 1):
        parts.append(f'<a href="#p{i}">{i}. {html.escape(p["title"][:52])}</a><br>')
    parts.append("</div>")

    for i, p in enumerate(products, 1):
        us = units_by_product.get(p["product_id"], [])
        tags = _author_tags(us)
        parts.append(f'<h2 id="p{i}">{i}. {html.escape(p["title"])}</h2>')
        parts.append(f'<div class="hd">Product {i} of {len(products)} · '
                     f'{p["n_units"]} units total · sources: '
                     f'{html.escape(p["sources"])} · showing {len(us)} '
                     f'sampled across the date range</div>')
        if not us:
            parts.append("<p><i>No units found in the cache for this product.</i></p>")
        for u in us:
            parts.append(_unit_html(u, tags[id(u)]))
    return "\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_HTML)
    ap.add_argument("--sheet", type=Path, default=SHEET,
                     help="which annotation_*.csv to build packets for "
                          "(any of a/b/c share the same product set)")
    ap.add_argument("--units", type=int, default=UNITS_PER_PRODUCT)
    args = ap.parse_args()

    from src.data.audit import _load_corpus
    from src.eval.diagnose_f2 import unit_from_row

    products = load_sheet(args.sheet)
    wanted = {p["product_id"] for p in products}
    rows, _ = _load_corpus()

    by_product = defaultdict(list)
    for r in rows:
        pid = r.get("product_id")
        if pid in wanted:
            u = unit_from_row(r)
            if len((getattr(u, "text", "") or "").split()) >= MIN_WORDS:
                by_product[pid].append(u)

    sampled = {pid: sample_across_time(us, k=args.units)
               for pid, us in by_product.items()}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build_html(products, sampled), encoding="utf-8")

    shown = sum(len(v) for v in sampled.values())
    missing = [p["product_id"] for p in products if not sampled.get(p["product_id"])]
    print(f"  products in sheet   {len(products)}")
    print(f"  products with units {len(sampled)}")
    print(f"  units shown         {shown:,}  (~{shown / max(len(sampled),1):.0f} per product)")
    if missing:
        print(f"  !! NO UNITS for {len(missing)}: {missing[:6]}")
    print(f"\n  written to {args.out}")
    print("\n  Same file for all three annotators -- identical units, fixed seed.")
    print("  Contains no Trust Score, no factor values, no sentiment labels.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
