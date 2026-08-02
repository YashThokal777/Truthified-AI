"""
E4b  IS `no_product_mention` A WRONG-VIDEO PROBLEM, OR A TERSE-COMMENT PROBLEM?

WHY THIS EXISTS
    `diagnose_f4.py` reports `no_product_mention` as the largest single category
    of unusable YouTube units -- 41.5% of 5,912, measured 2026-08-02. Both
    `src/data/audit.py` and `clean_youtube_cache.py` read that number as an
    argument for wiring up `src/resolve/` product resolution, on the theory that
    the units come from videos about the wrong product.

    That reading cannot be right, and the reason is in how the number is
    measured. `mentions_product()` asks whether THIS COMMENT contains a content
    token from the product title. A comment on exactly the right video that says
    "battery lasts two days, sound is great" contains none, and is counted as
    `no_product_mention`. So the category pools two populations that have
    nothing to do with each other:

        1. comments from the WRONG VIDEO -- real contamination, and exactly what
           product resolution would prevent
        2. comments on the RIGHT video that simply do not name the product --
           normal human behaviour on a review video, and perfectly usable

    A per-comment test cannot separate them, because it never looks at where the
    comment came from. A per-VIDEO test can: a wrong video has ~no comments
    naming the product, while a right video has some, however terse the rest are.
    `source_url` carries the video id, so this is answerable offline from the
    existing cache at zero quota cost.

WHAT IT FOUND (2026-08-02, 5,912 cached units / 282 product-video pairs)

    of the 2,453 `no_product_mention` units:
        2,291  (93.4%)  are on a video that OTHER comments prove is on-topic
          162   (6.6%)  are on a video nothing vouches for

    So the category is overwhelmingly a property of the MEASUREMENT, not of the
    corpus. Product resolution would not have saved those 2,291 units, because
    there was never anything wrong with them.

A ZERO IS NOT AUTOMATICALLY EVIDENCE
    42 videos have no comment naming the product, but 36 of them carry fewer
    than 5 comments, where a zero is unremarkable: at the corpus mention rate
    p = 0.445, a 2-comment video shows zero mentions 31% of the time by chance
    alone. Screening on the observed rate would flag mostly small videos and
    call it contamination.

    So a video is flagged only when P(0 hits | n, p) < ALPHA -- the zero has to
    be surprising. That leaves:

        5 videos, 127 units  =  2.1% of the YouTube corpus

    and the two largest carry 107 of the 127. The qualitative check confirms all
    five are genuinely the wrong video:

        'Mugen Custom Yellow Legos Block Resin Keycaps for Cherry MX'
            -> 72 comments about an Indian animated TV serial
        'Mount Plus MP-L28-400 Long Arm Full Motion TV Wall Bracket'
            -> 35 comments about DJI Inspire drones

WHAT THIS MEANS FOR THE ORDER OF WORK
    The ceiling on wiring up `src/resolve/` for this problem is ~2% of the
    YouTube corpus, not 41%. That does not make resolution worthless -- 127
    units of drone chatter attached to a TV bracket is real contamination, and
    under two-bin f4 an off-topic comment inflates false AGREEMENT, which is the
    dangerous direction. It makes it a small, bounded win rather than the
    project's biggest lever, and the estimate should be corrected before anyone
    spends days on it.

    This diagnostic REPORTS and does not purge. Dropping 127 units changes f4
    and f5 inputs, and `clean_youtube_cache.py` is the place where removal
    decisions live, with their justification stated.

LIMITATION WORTH STATING
    The null uses ONE corpus-wide mention rate for every product. Products whose
    titles are generic have a genuinely lower rate, so the test over-flags them.
    It is estimated over all units INCLUDING the contaminated videos, which
    biases p downward and therefore makes the test conservative -- it under-flags
    rather than over-flags, the safe direction for a check whose false positives
    would discard a product's only second source. `also_has_vouched_video` is
    reported per flag as an independent cross-check: when the same product has
    another video that IS vouched, the product's vocabulary is demonstrably
    detectable in comments and the zero is about this video specifically.

RUN
    python -m src.eval.diagnose_video_relevance
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Optional

from src.data.audit import _load_corpus
from src.eval.diagnose_f4 import classify, load_meta, mentions_product, product_terms

# A zero has to be this unlikely under the null before it counts as evidence.
# 0.05 is the conventional choice and the value is not load-bearing: at the
# observed p = 0.445 the flag set is identical for anything in 0.02..0.08,
# because the gap between the flagged videos (n >= 6) and the rest (n <= 4) is
# wide. What matters is that SOME correction for video size is applied.
ALPHA = 0.05

_VIDEO_ID = re.compile(r"[?&]v=([A-Za-z0-9_-]+)")


def video_id(source_url: Optional[str]) -> Optional[str]:
    """The YouTube video id embedded in a unit's source_url, or None."""
    if not source_url:
        return None
    m = _VIDEO_ID.search(source_url)
    return m.group(1) if m else None


@dataclass(frozen=True)
class VideoVerdict:
    """One (product, video) pair and what its comments say about its relevance."""
    product_id: str
    video_id: str
    n_units: int
    n_mentioning: int
    p_zero_by_chance: float
    also_has_vouched_video: bool

    @property
    def mention_rate(self) -> float:
        return self.n_mentioning / self.n_units if self.n_units else 0.0

    @property
    def vouched(self) -> bool:
        """At least one comment names the product, so the video is on-topic."""
        return self.n_mentioning > 0

    @property
    def flagged(self) -> bool:
        """Zero mentions, AND that zero is surprising for a video this size."""
        return not self.vouched and self.p_zero_by_chance < ALPHA


def group_by_video(rows: Iterable[dict]) -> dict[tuple[str, str], list[dict]]:
    """YouTube units keyed by (product_id, video_id). Units with no id are dropped."""
    out: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("source") != "youtube":
            continue
        vid = video_id(r.get("source_url"))
        if vid:
            out[(r["product_id"], vid)].append(r)
    return dict(out)


def corpus_mention_rate(by_video: dict[tuple[str, str], list[dict]],
                        terms_by_product: dict[str, set]) -> float:
    """
    The per-comment probability of naming the product, pooled over the corpus.

    Deliberately estimated over ALL units, contaminated videos included. Their
    comments never mention the product, so they drag p down, which raises
    P(0 | n, p) and flags fewer videos. Under-flagging is the safe error here.
    """
    hits = total = 0
    for (pid, _), units in by_video.items():
        terms = terms_by_product.get(pid) or set()
        if not terms:
            continue  # no metadata to judge against; excluded from the estimate
        hits += sum(1 for u in units if mentions_product(u["text"], terms))
        total += len(units)
    return hits / total if total else 0.0


def assess_videos(by_video: dict[tuple[str, str], list[dict]],
                  terms_by_product: dict[str, set],
                  base_rate: Optional[float] = None) -> list[VideoVerdict]:
    """A verdict per (product, video), most units first."""
    p = corpus_mention_rate(by_video, terms_by_product) if base_rate is None else base_rate

    counted: dict[tuple[str, str], int] = {}
    for key, units in by_video.items():
        terms = terms_by_product.get(key[0]) or set()
        if not terms:
            continue
        counted[key] = sum(1 for u in units if mentions_product(u["text"], terms))

    vouched_products = {pid for (pid, _), h in counted.items() if h > 0}

    verdicts = []
    for key, hits in counted.items():
        pid, vid = key
        n = len(by_video[key])
        verdicts.append(VideoVerdict(
            product_id=pid,
            video_id=vid,
            n_units=n,
            n_mentioning=hits,
            # P(no comment names it | n independent comments) under the null
            # that this video IS on-topic. Not a calibrated test -- comments on
            # one video are not independent -- but the size correction is the
            # point, and it is monotone in n either way.
            p_zero_by_chance=(1.0 - p) ** n,
            also_has_vouched_video=(pid in vouched_products and hits == 0),
        ))
    verdicts.sort(key=lambda v: -v.n_units)
    return verdicts


def main() -> int:
    print("=" * 74)
    print("E4b  IS `no_product_mention` THE WRONG VIDEO, OR A TERSE COMMENT?")
    print("=" * 74)

    rows, present = _load_corpus()
    if not present.get("youtube"):
        print("  No YouTube units collected; nothing to diagnose.")
        return 1

    meta = load_meta()
    if not meta:
        print("  No product metadata (data/meta_cache.jsonl); cannot judge relevance.")
        return 1
    terms_by_product = {pid: product_terms(m) for pid, m in meta.items()}

    by_video = group_by_video(rows)
    yt = [r for r in rows if r.get("source") == "youtube"]
    grouped = sum(len(v) for v in by_video.values())
    print(f"\n  {len(yt):,} YouTube units -> {grouped:,} with a resolvable video id")
    print(f"  {len(by_video)} (product, video) pairs, "
          f"{len({v for _, v in by_video})} distinct videos")

    p = corpus_mention_rate(by_video, terms_by_product)
    print(f"  corpus per-comment mention rate  p = {p:.3f}")

    verdicts = assess_videos(by_video, terms_by_product, base_rate=p)

    # ---------------------------------------- 1. split the no_product_mention pool
    on_topic = {(v.product_id, v.video_id) for v in verdicts if v.vouched}
    rescuable = contaminated = 0
    for key, units in by_video.items():
        terms = terms_by_product.get(key[0]) or set()
        if not terms:
            continue
        for u in units:
            if classify(u["text"], terms) == "no_product_mention":
                if key in on_topic:
                    rescuable += 1
                else:
                    contaminated += 1
    pool = rescuable + contaminated
    print(f"\n--- the {pool:,} `no_product_mention` units, split by their VIDEO ---")
    if pool:
        print(f"  on a video other comments vouch for  {rescuable:>6}  "
              f"{rescuable / pool:6.1%}   terse, not contaminated")
        print(f"  on a video nothing vouches for       {contaminated:>6}  "
              f"{contaminated / pool:6.1%}   candidate contamination")

    # ---------------------------------------------- 2. size-corrected flagging
    zero = [v for v in verdicts if not v.vouched]
    flagged = [v for v in verdicts if v.flagged]
    print(f"\n--- which zero-mention videos are actually EVIDENCE ---")
    print(f"  videos with zero mentions            {len(zero):>4}  "
          f"({sum(v.n_units for v in zero):,} units)")
    print(f"  ... of which the zero is surprising  {len(flagged):>4}  "
          f"({sum(v.n_units for v in flagged):,} units)  P(0|n,p) < {ALPHA}")
    if yt:
        print(f"\n  contamination ceiling: {sum(v.n_units for v in flagged) / len(yt):.1%} "
              f"of the YouTube corpus, not {pool / len(yt):.1%}")

    if flagged:
        print(f"\n  flagged videos:")
        for v in flagged:
            title = (meta.get(v.product_id, {}).get("canonical_title") or "")[:52]
            cross = "same product vouched elsewhere" if v.also_has_vouched_video else ""
            print(f"    n={v.n_units:<4} P={v.p_zero_by_chance:.4f}  {v.product_id}"
                  f"  {title}")
            if cross:
                print(f"           {cross}")
            print(f"           https://youtu.be/{v.video_id}")

    print("\n  Reported, not purged: dropping these changes f4 and f5 inputs, and")
    print("  removal decisions belong in src/collect/clean_youtube_cache.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
