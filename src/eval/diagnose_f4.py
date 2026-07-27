"""
E4a -- is f4 measuring disagreement, or is it measuring noise?

WHY THIS EXISTS
    The first real f4 run gave 0.22-0.27 on the two products scored, which reads
    as severe cross-platform disagreement. Inspecting the underlying
    distributions instead of the summary number told a different story:

        amazon    pos 0.81 / neu 0.13 / neg 0.06
        youtube   pos 0.04 / neu 0.82 / neg 0.14

    An 82% neutral rate is not an opinion. Amazon reviewers and YouTube
    commenters do not actually disagree about these products six times over --
    the YouTube side is largely not being read. Three distinct failure modes
    stack up, and all three push probability mass onto `neutral`, which is
    exactly what a Jensen-Shannon divergence against a positive-skewed Amazon
    distribution reports as disagreement:

    1. WRONG VIDEO (resolution failure). The query builder searches
       "<brand> <model> review" and takes the top hits. For distinctive
       products this works. For 'AUPET Cute Wish Cat' it returns cat videos;
       for 'MarioRetro Gamecube Adaptor' it returns tokusatsu content. The
       comments are real comments, about something else entirely.

    2. OFF-TOPIC COMMENT (right video, wrong target). "Bravo for not having an
       intro music number", "Anyone who says you talk too fast can slow down
       the playback". These are opinions about the CREATOR, not the product.
       The collector docstring already argues comments are the audience's
       opinion while the video is the creator's -- true, but the audience
       talks about the creator too.

    3. NON-ENGLISH TEXT. cardiffnlp/twitter-roberta-base-sentiment-latest is an
       English model. A large share of the comments are Hindi or romanised
       Hinglish ("Mujhe aapka koi bhi video dekhkar..."). The model does not
       error on these; it returns a confident-looking neutral. That is the
       worst possible failure mode, because nothing downstream can tell it
       apart from a genuine neutral opinion.

    None of this shows up in the Amazon corpus, which is why it survived to
    here: Amazon reviews are on-topic by construction (they are attached to the
    product page) and overwhelmingly English.

WHAT THIS SCRIPT DOES
    Sizes each failure mode with deliberately crude, inspectable heuristics,
    then recomputes f4 on the surviving subset and reports how far it moved.
    The heuristics are not the deliverable -- the SIZE of the effect is. If f4
    barely moves, the disagreement is real and this file can be deleted. If it
    moves a lot, f4 cannot be reported until the YouTube side is filtered.

    Nothing here changes how f4 is computed in production. It is a measurement.

Run:  python -m src.eval.diagnose_f4
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

from src.collect.amazon_loader import opinion_unit_from_cache_dict
from src.data.audit import _load_corpus
from src.eval.score_corpus import annotate_sentiment
from src.preprocess.schema import OpinionUnit
from src.trust import factors as F
from src.trust.constants import D0, N_SRC

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
META_CACHE = DATA_DIR / "meta_cache.jsonl"
OUT_PATH = DATA_DIR / "eval" / "f4_diagnosis.json"

# The 60 most frequent English function words. Function-word density is a
# blunt but dependency-free language signal: English prose runs 30-50% function
# words, romanised Hinglish runs near zero because its function words
# ("hai", "ka", "mein", "bhai") are not in this set. It is deliberately not a
# language identifier -- it answers only "can the English sentiment model be
# expected to read this", which is the question that matters here.
ENGLISH_FUNCTION_WORDS = frozenset("""
the be to of and a in that have i it for not on with he as you do at this but his
by from they we say her she or an will my one all would there their what so up out
if about who get which go me when make can like time no just him know take people
""".split())

MIN_TOKENS_FOR_LANGUAGE_TEST = 5   # below this the ratio is pure noise
ENGLISH_RATIO_FLOOR = 0.15         # calibrated by inspection; see report output

# Words that mark a comment as being about the video or channel rather than the
# product. Kept short and literal on purpose: a long list would start silently
# discarding genuine opinion.
META_COMMENT_PATTERNS = [
    r"\b(great|nice|good|awesome|amazing|best) (video|vid|review|content|channel)\b",
    r"\b(thanks|thank you) (for|so much)\b",
    r"\bfirst\b(?!\s+(time|impression|day|one\b))",
    r"\bwho'?s watching\b",
    r"\bsub(scribe|scribed|bed)?\b.{0,20}\bchannel\b",
    r"\b(intro|outro|editing|camera work|voice|accent|playback speed)\b",
    r"\bpin(ned)? (this|my|the) comment\b",
    r"\bnotification squad\b",
]
_META_RE = re.compile("|".join(META_COMMENT_PATTERNS), re.IGNORECASE)

# A question is not an opinion. "Does it work on a Roku TV?" carries no
# sentiment about the product, but the model must return one of three labels
# and reliably returns neutral.
_QUESTION_RE = re.compile(r"^[^.!]*\?\s*$", re.DOTALL)

_TOKEN_RE = re.compile(r"[a-z']+")
_STOP_TITLE_WORDS = frozenset("""
for with and the a an in to of pack set new original genuine compatible
inch cm mm black white blue red silver gold gb tb pcs piece
""".split())


# ------------------------------------------------------------------ heuristics
def script_is_latin(text: str) -> bool:
    """
    False when the text is predominantly a non-Latin script (Devanagari, Arabic,
    CJK...). Caught separately from the function-word test because it is
    unambiguous -- no calibration judgement involved.
    """
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return True
    latin = sum(1 for c in letters if "LATIN" in unicodedata.name(c, ""))
    return latin / len(letters) >= 0.5


def english_function_word_ratio(text: str) -> Optional[float]:
    """None when the text is too short for the ratio to mean anything."""
    tokens = _TOKEN_RE.findall(text.lower())
    if len(tokens) < MIN_TOKENS_FOR_LANGUAGE_TEST:
        return None
    return sum(1 for t in tokens if t in ENGLISH_FUNCTION_WORDS) / len(tokens)


def looks_english(text: str) -> bool:
    if not script_is_latin(text):
        return False
    ratio = english_function_word_ratio(text)
    if ratio is None:
        return True  # too short to judge; excluded on length elsewhere if at all
    return ratio >= ENGLISH_RATIO_FLOOR


def is_meta_comment(text: str) -> bool:
    return bool(_META_RE.search(text))


def is_question_only(text: str) -> bool:
    return bool(_QUESTION_RE.match(text.strip()))


def product_terms(meta: dict) -> set[str]:
    """
    Content tokens from the product title and brand -- what a comment about
    THIS product would plausibly contain.
    """
    title = (meta.get("canonical_title") or "") + " " + (meta.get("brand") or "")
    terms = set()
    for t in _TOKEN_RE.findall(title.lower()):
        if len(t) >= 3 and t not in _STOP_TITLE_WORDS:
            terms.add(t)
    # Model numbers are the strongest signal and are not pure-alpha tokens.
    for t in re.findall(r"[a-z]*\d+[a-z0-9-]*", title.lower()):
        if len(t) >= 3:
            terms.add(t)
    return terms


def mentions_product(text: str, terms: set[str]) -> bool:
    if not terms:
        return True  # no metadata to judge against; do not penalise the unit
    lowered = text.lower()
    return any(t in lowered for t in terms)


def classify(text: str, terms: set[str]) -> str:
    """
    First matching category wins, most-certain first. A unit can be several of
    these at once; the ordering decides which one it is counted under so the
    totals sum to 100%.
    """
    if not script_is_latin(text):
        return "non_latin_script"
    if not looks_english(text):
        return "not_english"
    if is_meta_comment(text):
        return "about_the_video"
    if is_question_only(text):
        return "question_only"
    if not mentions_product(text, terms):
        return "no_product_mention"
    return "usable"


# ------------------------------------------------------- the second confound
def f4_two_bin(credible) -> Optional[float]:
    """
    f4 recomputed over {positive, negative} only, with neutral mass dropped and
    the remainder renormalised.

    WHY THIS IS WORTH MEASURING SEPARATELY
        This is the same bug shape that inflated ECE from 0.0137 to 0.1115 and
        nearly sent someone off replacing a working model -- neutral
        probability mass distorting a comparison it takes no real part in. It
        is worth checking whether it is also distorting f4, because the cause
        is different even though the shape is identical.

        For ECE the fix was unambiguous: 3-star reviews are discarded, so
        `neutral` was never a valid answer and counting its mass was simply
        wrong. For f4 it is NOT unambiguous. "No strong opinion either way" is
        a real state of the evidence, and a product where Amazon is polarised
        and YouTube is indifferent genuinely does have disagreeing platforms.

        The problem is that neutral rate is also driven by things that have
        nothing to do with the product: comment length, chattiness, and -- as
        the composition breakdown above shows -- whether the model can read the
        language at all. Those are platform properties, constant across every
        product, so they add a fixed divergence floor to every f4 score. A
        constant offset that looks like signal is worse than noise.

        So this is a diagnostic, not a proposed redefinition. If two-bin f4 is
        far higher and better spread, most of what f4 currently reports is the
        platforms' style differing, not their verdicts.
    """
    acc: dict[str, list] = defaultdict(list)
    for u in credible:
        scores = getattr(u, "sentiment_scores", None)
        if not scores:
            continue
        pos, neg = float(scores.get("positive", 0.0)), float(scores.get("negative", 0.0))
        if pos + neg <= 0:
            continue  # a fully-neutral unit expresses no direction to compare
        w = F.effective_weight(u)
        acc[u.source].append((w, pos / (pos + neg), neg / (pos + neg)))

    dists = {}
    for src, entries in acc.items():
        if len(entries) < N_SRC:
            continue
        wsum = sum(w for w, _, _ in entries)
        if wsum <= 0:
            continue
        dists[src] = (sum(w * p for w, p, _ in entries) / wsum,
                      sum(w * n for w, _, n in entries) / wsum)

    keys = sorted(dists)
    if len(keys) < 2:
        return None
    import math
    pair = [F.jensen_shannon_distance(dists[a], dists[b])
            for i, a in enumerate(keys) for b in keys[i + 1:]]
    return math.exp(-(sum(pair) / len(pair)) / D0)


# --------------------------------------------------------------------- report
def load_meta() -> dict[str, dict]:
    if not META_CACHE.exists():
        return {}
    out = {}
    for line in META_CACHE.open(encoding="utf-8"):
        line = line.strip()
        if line:
            r = json.loads(line)
            out[r["product_id"]] = r
    return out


def main() -> int:
    print("=" * 74)
    print("E4a  IS f4 MEASURING DISAGREEMENT, OR NOISE?")
    print("=" * 74)

    rows, present = _load_corpus()
    if "youtube" not in present:
        print("  No YouTube units collected; nothing to diagnose.")
        return 1
    meta = load_meta()

    # ------------------------------------------------ 1. classify YouTube units
    yt = [r for r in rows if r.get("source") == "youtube"]
    terms_by_product = {pid: product_terms(m) for pid, m in meta.items()}
    counts: Counter = Counter()
    per_unit: dict[int, str] = {}
    for i, r in enumerate(yt):
        cat = classify(r["text"], terms_by_product.get(r["product_id"], set()))
        counts[cat] += 1
        per_unit[i] = cat

    print(f"\n--- YouTube unit composition ({len(yt):,} units) ---")
    order = ["usable", "no_product_mention", "about_the_video", "question_only",
             "not_english", "non_latin_script"]
    for cat in order:
        n = counts.get(cat, 0)
        print(f"  {cat:<20} {n:>6}  {n / len(yt) * 100:>5.1f}%")
    usable_rate = counts.get("usable", 0) / len(yt)
    print(f"\n  {usable_rate * 100:.1f}% of collected YouTube units survive all four filters.")

    print("\n  Amazon units are not filtered: they are attached to the product page,")
    print("  so 'about the wrong product' and 'about the video' cannot occur. That")
    print("  asymmetry is the point -- f4 compares a clean distribution against a")
    print("  dirty one and attributes the difference to the platforms disagreeing.")

    # -------------------------------------- 2. does f4 actually move when filtered?
    print("\n--- effect on f4 ---")
    by_product: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_product[r["product_id"]].append(r)

    # Only products that are f4-eligible BEFORE filtering can be compared; a
    # product that drops below N_SRC after filtering is reported separately,
    # because "f4 became uncomputable" is itself a result.
    comparable = [pid for pid, rs in by_product.items()
                  if sum(1 for r in rs if r.get("source") == "amazon") >= N_SRC
                  and sum(1 for r in rs if r.get("source") == "youtube") >= N_SRC]
    print(f"  {len(comparable)} product(s) f4-eligible before filtering")

    all_units: list[OpinionUnit] = []
    kept_flags: list[bool] = []
    for pid in comparable:
        terms = terms_by_product.get(pid, set())
        for r in by_product[pid]:
            u = opinion_unit_from_cache_dict(r)
            all_units.append(u)
            kept_flags.append(
                True if r.get("source") != "youtube"
                else classify(r["text"], terms) == "usable")

    print(f"  scoring sentiment for {len(all_units):,} units "
          f"(cached from the main run where possible)")
    annotate_sentiment(all_units)

    before: dict[str, float] = {}
    after: dict[str, Optional[float]] = {}
    survived: list[str] = []
    units_by_product: dict[str, list] = defaultdict(list)
    kept_by_product: dict[str, list] = defaultdict(list)
    for u, keep in zip(all_units, kept_flags):
        units_by_product[u.product_id].append(u)
        if keep:
            kept_by_product[u.product_id].append(u)

    for pid in comparable:
        f4_before = F.f4_cross_platform_agreement(F.credible_subset(units_by_product[pid]))
        f4_after = F.f4_cross_platform_agreement(F.credible_subset(kept_by_product[pid]))
        if f4_before is None:
            continue
        before[pid] = f4_before
        after[pid] = f4_after
        if f4_after is not None:
            survived.append(pid)

    if not before:
        print("  No product produced an f4 value; nothing to compare.")
        return 1

    b = sorted(before.values())
    print(f"\n  f4 BEFORE filtering  n={len(b)}  "
          f"median {b[len(b)//2]:.3f}  mean {sum(b)/len(b):.3f}  "
          f"range {b[0]:.3f}-{b[-1]:.3f}")

    if survived:
        a = sorted(after[p] for p in survived)
        pairs = [(before[p], after[p]) for p in survived]
        moved = sum(1 for x, y in pairs if y - x > 0.05)
        print(f"  f4 AFTER  filtering  n={len(a)}  "
              f"median {a[len(a)//2]:.3f}  mean {sum(a)/len(a):.3f}  "
              f"range {a[0]:.3f}-{a[-1]:.3f}")
        deltas = sorted(y - x for x, y in pairs)
        print(f"  change               median {deltas[len(deltas)//2]:+.3f}  "
              f"max {deltas[-1]:+.3f}  min {deltas[0]:+.3f}")
        print(f"  {moved}/{len(pairs)} product(s) moved by more than 0.05")
    else:
        print("  No product retained enough usable YouTube units to recompute f4.")

    # ------------------------------- 3. how much is the neutral bin contributing?
    print("\n--- f4 with the neutral bin removed (same units, no filtering) ---")
    two_bin = {}
    for pid in comparable:
        v = f4_two_bin(F.credible_subset(units_by_product[pid]))
        if v is not None:
            two_bin[pid] = v
    if two_bin:
        t = sorted(two_bin.values())
        shared = [p for p in two_bin if p in before]
        deltas = sorted(two_bin[p] - before[p] for p in shared)
        print(f"  f4 two-bin           n={len(t)}  "
              f"median {t[len(t)//2]:.3f}  mean {sum(t)/len(t):.3f}  "
              f"range {t[0]:.3f}-{t[-1]:.3f}")
        if deltas:
            print(f"  change vs three-bin  median {deltas[len(deltas)//2]:+.3f}  "
                  f"max {deltas[-1]:+.3f}  min {deltas[0]:+.3f}")
        print(f"  spread (max-min)     three-bin {b[-1] - b[0]:.3f}  "
              f"two-bin {t[-1] - t[0]:.3f}")
        print("\n  A large positive shift means the neutral bin -- a platform style")
        print("  property, roughly constant across products -- was supplying a fixed")
        print("  divergence floor to every score. Wider spread means the two-bin form")
        print("  discriminates between products better, which is what f4 is for.")
    else:
        print("  Not computable.")

    lost = len(before) - len(survived)
    print(f"\n  {lost}/{len(before)} product(s) fell below N_SRC={N_SRC} usable YouTube")
    print("  units and lost f4 entirely. That is not a bug in the filter -- it is")
    print("  the honest coverage of this source once unreadable units are removed.")

    payload = {
        "youtube_composition": {k: counts.get(k, 0) for k in order},
        "youtube_units": len(yt),
        "usable_rate": usable_rate,
        "f4_before": before,
        "f4_after": {k: after[k] for k in survived},
        "f4_two_bin": two_bin,
        "n_lost_to_filtering": lost,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n  written to {OUT_PATH.relative_to(DATA_DIR.parent)}")

    print("\n  READ THIS AS: a measurement of how much of the current f4 signal is")
    print("  artefact, not as a proposal to ship these filters. The heuristics are")
    print("  crude by design. If the effect is large, the real fix is upstream --")
    print("  product resolution (src/resolve/, not built) and a language gate on")
    print("  collection -- not a regex applied after the fact.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
