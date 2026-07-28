"""
E3b -- does f3 have anything to measure on this corpus?

WHY THIS EXISTS
    f3 Sponsorship Independence is specified as

        sigma(u) = P(promotional | text) * (1 - disclosed(u))
        f3       = 1 - sum_C(omega * sigma) / sum_C(omega)

    with P(promotional) coming from a Gemini 5-point ordinal, corrected by
    isotonic regression fitted on 300 hand-labelled units. That is roughly 4-5
    hours of engineering, an API bill, and a chunk of the annotation budget.

    Before spending any of it, this script asks the cheap question: how much
    promotional content is actually IN the corpus? If the answer is ~nothing,
    f3 returns ~1.0 for every product, discriminates between none of them, and
    the entire pipeline is built to measure a quantity that does not vary.

WHAT IT FOUND (2026-07-28, 52,000 Amazon + 3,181 YouTube units)
    Explicit disclosure language appears in 12 of 52,000 Amazon units -- 0.023%.
    Broken down by year, the reason is unmistakable:

        <= 2016   11 / 15,764   0.070%
        >  2016    1 / 36,236   0.0028%     <- 25x lower

    Amazon banned incentivized reviews in October 2016. The corpus straddles
    that change, and 69% of it is post-ban. So f3's target population was
    removed from the platform by policy six years before this corpus was
    collected.

    This is not a collection bug and not a detector failure. There is
    genuinely almost nothing there.

WHAT IT MEANS -- read before building the Gemini pipeline
    1. Undisclosed sponsorship obviously still exists; what vanished is people
       ADMITTING it. A detector trained to spot disclosure language would
       therefore measure honesty, not sponsorship, and would score a corpus of
       skilled undisclosed shills as maximally independent. That is the wrong
       direction of error for a trust system.
    2. The sponsorship problem is real, but it lives in CREATOR content --
       sponsored videos, affiliate posts -- not in retail reviews or in the
       audience comments underneath. The YouTube collector deliberately takes
       comments and not video descriptions, on the reasoning that the video is
       the creator's (often paid) opinion while the comments are the audience's.
       That reasoning is sound, and its consequence is that f3's target
       population is excluded from this corpus BY DESIGN.
    3. The entropy weighting scheme already handles a non-varying factor
       correctly: near-zero variance earns near-zero weight, so f3 will quietly
       stop mattering rather than silently inflating every score. That is a
       point in the design's favour and worth stating in the report.

    So the options are: accept f3 ~ 1.0 and let the weighting neutralise it
    (cheap, honest, needs a paragraph in the report), or change collection to
    include video descriptions so f3 has something to bite on (real work,
    changes what the corpus is). Not a decision this script should make.

Run:  python -m src.eval.diagnose_f3
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from src.data.audit import _load_corpus

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
OUT_PATH = DATA_DIR / "eval" / "f3_diagnosis.json"

# Amazon's own incentivized-review policy change was October 2016.
BAN_YEAR = 2016

# Explicit disclosure. These are the phrasings the FTC guidance and Amazon's
# pre-2016 Vine programme produced, so they are what an honestly-disclosed
# incentivized review actually looks like.
DISCLOSURE_PATTERNS = {
    "exchange_for_review": r"in exchange for (an?|my) (honest|unbiased)",
    "received_free": r"received (this|the|a) .{0,30}(free|complimentary|at no cost)",
    "discount_for_review": r"at a discount(ed)?( rate| price)? in exchange",
    "vine": r"vine customer review|review of (a )?free product",
    "sponsored_tag": r"#ad\b|#sponsored\b|paid partnership",
}

# Deliberately EXCLUDED, with the reason, so nobody re-adds them:
#
#   \bgifted\b  -- 23 hits, of which ~7/8 inspected were "I gifted this to my
#                  friend": the reviewer GIVING a gift, not receiving one. A
#                  disclosure lexicon that fires on ordinary generosity would
#                  report a sponsorship rate an order of magnitude too high.
#   "free"      -- matches "free shipping", "hands-free", "battery-free".
#   "promo"     -- matches "promo code" in complaints about promo codes.
FALSE_FRIENDS = {"gifted": r"\bgifted\b", "bare_free": r"\bfree\b"}


def _compiled(patterns: dict) -> dict:
    return {k: re.compile(v, re.I) for k, v in patterns.items()}


def disclosure_hits(text: str) -> list[str]:
    """Names of the disclosure patterns this text matches."""
    return [name for name, rx in _compiled(DISCLOSURE_PATTERNS).items() if rx.search(text)]


def is_disclosed(text: str) -> bool:
    return bool(disclosure_hits(text))


def main() -> int:
    print("=" * 74)
    print("E3b  DOES f3 HAVE ANYTHING TO MEASURE?")
    print("=" * 74)

    rows, present = _load_corpus()
    if not rows:
        print("  No corpus cached.")
        return 1

    rx = _compiled(DISCLOSURE_PATTERNS)
    ff = _compiled(FALSE_FRIENDS)

    per_source: dict[str, list] = {}
    for r in rows:
        per_source.setdefault(r.get("source", "amazon"), []).append(r)

    print(f"\n--- explicit disclosure prevalence ---")
    payload: dict = {"sources": {}, "patterns": {}, "by_year": {}}
    for src, rs in sorted(per_source.items()):
        hits = [r for r in rs if any(p.search(r["text"]) for p in rx.values())]
        rate = len(hits) / len(rs) if rs else 0.0
        print(f"  {src:<9} {len(hits):>4} / {len(rs):<7} = {rate * 100:.3f}%")
        payload["sources"][src] = {"hits": len(hits), "n": len(rs), "rate": rate}

    print(f"\n--- which patterns fire (whole corpus) ---")
    for name, p in rx.items():
        n = sum(1 for r in rows if p.search(r["text"]))
        print(f"  {name:<22} {n:>5}")
        payload["patterns"][name] = n

    print(f"\n--- excluded false friends, for comparison ---")
    for name, p in ff.items():
        n = sum(1 for r in rows if p.search(r["text"]))
        print(f"  {name:<22} {n:>5}   (excluded -- see FALSE_FRIENDS)")

    # ------------------------------------------------- the 2016 discontinuity
    amazon = per_source.get("amazon", [])
    if amazon:
        print(f"\n--- Amazon disclosure rate by year ---")
        hits_by_year: Counter = Counter()
        all_by_year: Counter = Counter()
        for r in amazon:
            try:
                y = datetime.fromisoformat(r["timestamp"]).year
            except (ValueError, KeyError):
                continue
            all_by_year[y] += 1
            if any(p.search(r["text"]) for p in rx.values()):
                hits_by_year[y] += 1

        print(f"  {'year':<7}{'disclosed':>11}{'reviews':>10}{'rate':>10}")
        for y in sorted(all_by_year):
            h, n = hits_by_year.get(y, 0), all_by_year[y]
            mark = "  <-- policy change" if y == BAN_YEAR else ""
            print(f"  {y:<7}{h:>11}{n:>10}{h / n * 100:>9.3f}%{mark}")
            payload["by_year"][str(y)] = {"hits": h, "n": n}

        pre_h = sum(v for k, v in hits_by_year.items() if k <= BAN_YEAR)
        pre_n = sum(v for k, v in all_by_year.items() if k <= BAN_YEAR)
        post_h = sum(v for k, v in hits_by_year.items() if k > BAN_YEAR)
        post_n = sum(v for k, v in all_by_year.items() if k > BAN_YEAR)
        pre_r = pre_h / pre_n if pre_n else 0.0
        post_r = post_h / post_n if post_n else 0.0

        print(f"\n  <= {BAN_YEAR}   {pre_h:>4} / {pre_n:<7} = {pre_r * 100:.4f}%")
        print(f"  >  {BAN_YEAR}   {post_h:>4} / {post_n:<7} = {post_r * 100:.4f}%")
        if post_r > 0:
            print(f"  ratio    {pre_r / post_r:.1f}x lower after the ban")
        print(f"  post-ban share of corpus: {post_n / (pre_n + post_n) * 100:.0f}%")
        payload["pre_ban_rate"] = pre_r
        payload["post_ban_rate"] = post_r

    print("\n  Amazon banned incentivized reviews in October 2016. f3's target")
    print("  population was removed from the platform by policy years before this")
    print("  corpus was collected -- this is not a detector failure.")
    print()
    print("  A detector built on disclosure language would measure HONESTY, not")
    print("  sponsorship, and would score a corpus of skilled undisclosed shills")
    print("  as maximally independent. Wrong direction of error for a trust system.")
    print()
    print("  Note the collection design interacts with this: the YouTube collector")
    print("  takes comments, not video descriptions, because the video is the")
    print("  creator's (often paid) opinion while the comments are the audience's.")
    print("  Sound reasoning -- and it excludes f3's target population by design.")
    print()
    print("  Entropy weighting already handles a non-varying factor correctly:")
    print("  near-zero variance earns near-zero weight, so f3 stops mattering")
    print("  rather than silently inflating every score. Worth stating in the report.")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n  written to {OUT_PATH.relative_to(DATA_DIR.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
