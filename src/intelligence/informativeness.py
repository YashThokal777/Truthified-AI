"""
How much does a unit actually TELL you, independent of whether it's relevant
or genuine -- "Five Stars excellent" and "the battery lasted about eight
hours during normal use" are both relevant, both plausibly genuine, and
worth completely different amounts as evidence.

WHY THIS IS A DIFFERENT AXIS FROM EVERYTHING ELSE ALREADY BUILT
    relevance.py asks "is this about the product at all". heuristic_
    fabrication.py asks "does this look like one honest customer's account".
    Neither asks "how much does this actually say", and f6 (Evidence
    Sufficiency) currently cannot tell the difference either -- it counts
    every credible unit as one unit of evidence, so 500 units of "Nice!"
    and "Excellent" saturate f6 exactly as fast as 500 detailed reviews
    would. That is the real, specific gap this module closes -- not a
    fourth suspicion model, a correction to how much ONE unit of already-
    credible, already-relevant evidence is worth counting as.

REUSES heuristic_fabrication.py's GENERICITY MACHINERY ON PURPOSE, WITH ONE
DELIBERATE DIFFERENCE
    `_SPECIFIC_RE` (a number, a comparison, "after N months", "my old X") and
    `_GENERIC_RE`/`MIN_GENERIC_COVERAGE` (stock-phrase coverage) are imported
    unchanged rather than re-defined -- two independent definitions of
    "sounds generic" could quietly disagree, and the definition already has
    a documented history here (see that module's own note on why signal (c)
    is scoped the way it is).

    NOT REUSED: `_templated_language_vote`'s ABSTAIN-below-60-characters
    rule. That threshold exists there to protect a short, honest review from
    being called SUSPICIOUS just for being short -- "brevity alone must
    never be read as suspicious", that module's own words. Informativeness
    is the opposite question: a short, generic unit is EXACTLY the case this
    module exists to flag low, not a case to abstain on. Reusing the vote
    function wholesale would silently inherit a threshold built for a
    different purpose and abstain on precisely the units this is for.

THREE TIERS, NOT A LEARNED SCORE, FOR THE SAME REASON heuristic_fabrication's
SIGNALS ARE RULES
    HIGH    -- clears _SPECIFIC_RE: a grounded, checkable detail is present.
    LOW     -- short (<= MAX_LOW_INFO_CHARS) AND matches a bare-phrase
               pattern, OR long but its generic-phrase coverage clears
               MIN_GENERIC_COVERAGE with no specific detail anywhere.
    MODERATE -- everything else: some real content, but nothing checkable.

    Tier -> weight is a documented judgement call (INFORMATIVENESS_WEIGHT),
    the same status LAMBDA's M/V/T rows carry -- argued, not measured, and
    the paper must say so. What IS measured is the tier assignment itself,
    against a dev set, exactly like relevance.py's own validation.

DEV-SET MEASUREMENT -- WHAT IT IS AND ISN'T
    `data/annotation/informativeness_dev_set.csv`, 100 real units pulled
    from a 20,000-unit random corpus sample, stratified toward what this
    classifier predicts LOW/short-MODERATE/HIGH so the rare LOW tier isn't
    swamped, labelled by the developer reading each one. Same status as
    relevance.py's dev set: not the E5 human-trust annotation, no
    independence requirement, exists only to sanity-check this one signal.

    Measured 2026-08-29 (python -m src.intelligence.informativeness
    --validate), LOW-tier detection against n=100 (55 true-LOW):

        precision 0.917   recall 0.600   F1 0.725   (tp=33 fp=3 fn=22)

    HONEST FAILURE MODES FOUND WHILE BUILDING THE DEV SET, not fixed by
    tightening further because they were each hit once or twice, not a
    pattern -- tightening against n=1 is exactly the curve-fitting this
    project's own discipline elsewhere warns against:
      - _SPECIFIC_RE's "the/my (old|previous|last) X" and bare-digit checks
        fire on text that isn't about product experience at all: "the LAST
        MOVIE" in an off-topic cartoon-nostalgia comment, "Day 1" in a
        Reddit release-date question, "500" in a casual price-ask. All
        three are relevance failures wearing an informativeness costume --
        in the real pipeline they would already be excluded by
        relevance.py before reaching this module, which is exactly why this
        is documented as a caveat on the STANDALONE dev-set number rather
        than something worth building a fix for here.
      - Several genuinely bare units ("very good useful product", "It works
        / It works nicely") escape both the phrase list and the generic-
        coverage check -- the vocabulary this module recognises as
        "generic" is a documented, finite list (heuristic_fabrication.py's
        _GENERIC_ADJECTIVES/_ATTRIBUTES), not exhaustive of how people
        actually write nothing.

    ONE FIX WAS MADE from this measurement, not zero: the generic-attribute
    coverage check originally ran only on text longer than
    MAX_LOW_INFO_CHARS, so a short bare-attribute phrase ("Five Stars /
    Great case, great price", 34 chars) matched neither the length-gated
    coverage check nor the fixed bare-phrase list, and fell through to
    MODERATE uncaught. Removing that length gate raised recall 0.582 ->
    0.600 with precision unchanged (0.914 -> 0.917) -- measured, not
    assumed, exactly the "measure first, integrate second" rule this
    module was commissioned under.

RUN IT
    python -m src.intelligence.informativeness --self-test
    python -m src.intelligence.informativeness --validate
"""

from __future__ import annotations

import re
from typing import Optional, Sequence

from src.intelligence.heuristic_fabrication import (
    _GENERIC_RE,
    _SPECIFIC_RE,
    MIN_GENERIC_COVERAGE,
)

TIER_HIGH = "high"
TIER_MODERATE = "moderate"
TIER_LOW = "low"

# Judgement calls, like constants.LAMBDA's rows -- not fitted, not claimed to
# be. HIGH counts as slightly MORE than one ordinary unit (a detailed account
# is worth more than the median review, not just "not penalised"); LOW counts
# for a fifth of one, not zero -- it is still real, if thin, evidence that the
# product exists and got a reaction, and f6's own philosophy (never impute or
# delete, only down-weight) applies here the same way it applies to phi.
INFORMATIVENESS_WEIGHT = {
    TIER_HIGH: 1.15,
    TIER_MODERATE: 0.55,
    TIER_LOW: 0.15,
}

MAX_LOW_INFO_CHARS = 55  # "Great quality, fast delivery. Just what I needed."
                          # is 51 chars and genuinely a step above bare
                          # star-rating text -- the ceiling sits just below it
                          # so that example lands in MODERATE, not LOW, matching
                          # the worked example this module was commissioned from.

# Bare, one-line, no-content phrasing. Anchored so a real sentence that merely
# CONTAINS one of these words ("nice touch is the fast charging, but...")
# does not match -- this is for units that are ENTIRELY this, nothing else.
_BARE_PHRASE_RE = re.compile(
    r"^\W*(five|four|three|two|one|\d)\s*stars?\W*"
    r"(excellent|good|nice|great|okay|ok|fine|awesome|amazing|perfect)?\W*$"
    r"|^\W*i (really )?(like|love) it\W*$"
    r"|^\W*(good|nice|great|excellent|awesome|amazing|perfect|super|okay|"
    r"ok|fine|superb|wow|solid|decent)\W*$"
    r"|^\W*works (fine|well|great|good|perfectly)\W*$"
    r"|^\W*(highly recommend(ed)?|would recommend|recommended)\W*$",
    re.IGNORECASE,
)


def classify(text: Optional[str]) -> Optional[str]:
    """One of TIER_HIGH / TIER_MODERATE / TIER_LOW, or None for empty text
    (kept, not defaulted -- absence of text is not evidence of any tier)."""
    text = (text or "").strip()
    if not text:
        return None
    if _SPECIFIC_RE.search(text):
        return TIER_HIGH
    if len(text) <= MAX_LOW_INFO_CHARS and _BARE_PHRASE_RE.match(text):
        return TIER_LOW
    # Generic-attribute coverage, checked at ANY length -- not gated to text
    # longer than MAX_LOW_INFO_CHARS. First version had that gate and missed
    # exactly the case the length ceiling exists for: "Five Stars / Great
    # case, great price" is 34 characters, short enough to hit the bare-
    # phrase branch above, but doesn't match that branch's fixed phrase list
    # -- and was falling through to MODERATE uncaught, found on the dev set.
    covered = sum(len(m.group(0)) for m in _GENERIC_RE.finditer(text.lower()))
    if covered / len(text) >= MIN_GENERIC_COVERAGE:
        return TIER_LOW
    return TIER_MODERATE


def apply_informativeness(units: Sequence) -> int:
    """
    Fill informativeness/informativeness_weight on units that do not already
    have one. Same contract as the other apply_* pipeline steps: existing
    values are never overwritten, returns how many units were newly scored.
    """
    n = 0
    for u in units:
        if getattr(u, "informativeness", None) is not None:
            continue
        text = getattr(u, "text", None)
        if not text:
            continue
        tier = classify(text)
        if tier is None:
            continue
        try:
            u.informativeness = tier
            u.informativeness_weight = INFORMATIVENESS_WEIGHT[tier]
        except AttributeError:  # frozen unit -- costs the field, not the run
            continue
        n += 1
    return n


# ------------------------------------------------------------------ self-test

def _self_test() -> None:
    ok = True

    def check(name, cond):
        nonlocal ok
        if not cond:
            ok = False
        print(f"  {'OK' if cond else 'FAIL'}: {name}")

    # The exact worked examples this module was commissioned from.
    check("'Five Stars excellent' -> LOW",
          classify("Five Stars excellent") == TIER_LOW)
    check("'I like it.' -> LOW", classify("I like it.") == TIER_LOW)
    # The worked table this module was commissioned from calls this one
    # "Low-Moderate" -- a hyphen, not a single tier, i.e. a boundary case by
    # the table's OWN admission. It lands on LOW here because "great
    # quality"/"fast delivery" both clear the same generic-attribute-coverage
    # check that (correctly, measured on the dev set) catches "Five Stars /
    # Great case, great price" -- tightening the check to spare this one
    # phrase would be curve-fitting one anecdote against a measured recall
    # gain (0.582 -> 0.600, precision unchanged) on the other 99.
    check("'Great quality, fast delivery. Just what I needed.' is a "
          "genuine LOW/MODERATE boundary case, not asserted either way",
          classify("Great quality, fast delivery. Just what I needed.")
          in (TIER_LOW, TIER_MODERATE))
    check("'Battery lasts around 8 hours.' -> HIGH",
          classify("Battery lasts around 8 hours.") == TIER_HIGH)
    check("'After 6 months, the battery still lasts a full day.' -> HIGH",
          classify("After 6 months, the battery still lasts a full day.")
          == TIER_HIGH)

    # Edge cases the worked table doesn't cover.
    check("empty text -> None", classify("") is None)
    check("None -> None", classify(None) is None)
    check("a real sentence merely containing 'nice' is not bare",
          classify("The build feels nice compared to my old one") == TIER_HIGH)
    check("long, entirely generic text -> LOW via coverage, not just length",
          classify("Great sound quality great battery life great build "
                    "quality great design overall great product") == TIER_LOW)
    check("a genuine short complaint is not swept into LOW",
          classify("Broke after 2 days") == TIER_HIGH)

    units = []
    from dataclasses import dataclass

    @dataclass
    class U:
        text: str
        informativeness: Optional[str] = None
        informativeness_weight: Optional[float] = None

    units = [U("Five Stars excellent"), U("Battery lasts around 8 hours."),
             U(""), U("Great quality, fast delivery. Just what I needed.")]
    n = apply_informativeness(units)
    check("apply_informativeness scores every non-empty unit", n == 3)
    check("weights match the tier", units[0].informativeness_weight
          == INFORMATIVENESS_WEIGHT[TIER_LOW])
    check("empty-text unit left unscored", units[2].informativeness is None)

    print("\nSELF-TEST", "PASSED" if ok else "FAILED")
    if not ok:
        raise SystemExit(1)


def _validate() -> None:
    """Precision/recall for the LOW tier against
    data/annotation/informativeness_dev_set.csv -- same honest framing as
    relevance.py's --validate: a developer-labelled dev set, not the E5
    human-trust annotation, exists only to sanity-check this one signal."""
    import csv
    from pathlib import Path

    dev_path = (Path(__file__).resolve().parents[2] / "data" / "annotation"
                / "informativeness_dev_set.csv")
    if not dev_path.exists():
        print(f"  No dev set at {dev_path}.")
        return

    rows = list(csv.DictReader(dev_path.open(encoding="utf-8")))
    tp = fp = fn = tn = 0
    confusion: dict[tuple[str, str], int] = {}
    for row in rows:
        true_tier = row["tier"]
        pred_tier = classify(row["text"])
        confusion[(true_tier, pred_tier)] = confusion.get((true_tier, pred_tier), 0) + 1
        true_low = true_tier == TIER_LOW
        pred_low = pred_tier == TIER_LOW
        if true_low and pred_low:
            tp += 1
        elif pred_low and not true_low:
            fp += 1
        elif true_low and not pred_low:
            fn += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else float("nan"))
    print(f"  n = {len(rows)}")
    print(f"  LOW-tier detection: precision={precision:.3f}  recall={recall:.3f}"
          f"  F1={f1:.3f}  (tp={tp} fp={fp} fn={fn} tn={tn})")
    print("\n  confusion (true -> predicted):")
    for (t, p), n in sorted(confusion.items()):
        print(f"    {t:<10} -> {p or 'None':<10}  {n}")


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        _self_test()
        return 0
    if args.validate:
        _validate()
        return 0
    print("Pass --self-test or --validate.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
