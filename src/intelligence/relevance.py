"""
Product-relevance filter: is this unit an opinion about USING the product,
or something else that happens to sit in the same comment section?

WHY THIS EXISTS
    E17's error analysis (data/eval/e17_error_analysis.json) found the
    Trust Score's worst over-trusting failures shared one mechanism: units
    that are not product opinions at all, scored as if they were.

        YouTube, B07Z9QXZMW: "If this video was helpful, consider chipping
            in a few bucks to support the channel"
        YouTube, B07Z9QXZMW: "This Video was a lifesaver...I bought a car
            with Pioneer head unit..." (praises the TUTORIAL, not the item)
        YouTube, B084JBVY4S: "I remember this show when it aired" -- a
            nostalgia thread about a TV show, not a product experience
        YouTube, IN-ZEB-VITAPLUS: "Is this product useful for TV" -- a
            forward-looking QUESTION, not a report of use
        YouTube, IN-ZEB-VITAPLUS: "please tell can we use it for Microsoft
            teams call?" -- same

    None of these are fabricated, promotional, or low-credibility in the
    sense f1/f3 already check. They are simply not evidence about the
    product, and every one of them currently counts toward sentiment,
    f2, f5 and f6 as if it were a genuine review.

FOUR SIGNALS. COMBINER IS SELECTABLE, DEFAULT IS max() -- MEASURED, NOT
ASSUMED
    Each signal below votes VOTE_FIRED / VOTE_CLEAN / ABSTAIN on "is this
    NOT a product opinion". label_model.py's Dawid-Skene EM
    (src/intelligence/label_model.py, unchanged, the same combiner f1
    uses) is available as RELEVANCE_COMBINER="dawid_skene" and was the
    intended default -- until it was actually measured (below) and lost
    to plain max() badly enough that shipping it anyway would repeat the
    exact mistake absa.py's own docstring warns against under "THE
    BASELINE FIRST": a favourable-sounding architecture is not evidence,
    a measurement is.

    WHY IT LOST, DIAGNOSED, NOT JUST OBSERVED. Of the 59 truly-irrelevant
    dev-set units, 26 (44%) are invisible to all four signals at once --
    short, generic off-topic banter ("There was a live action version",
    a comment in the B084JBVY4S nostalgia thread) with no video-address
    phrasing, no donation ask, no question shape, and either too short
    for the vocabulary signal or accidentally containing a stray
    experience/aspect word. max() can only recover the other 33 (recall
    0.559) -- it has no way to see units no signal touched, but it does
    not actively make them worse either. Dawid-Skene's EM, seeded from
    the raw per-unit fire rate, sees that most units get zero or one
    CLEAN/ABSTAIN-heavy vote and converges the class prior to P(irrelevant)
    ~= 0.052 against a true rate of ~0.61 in this dev set -- a prior that
    wrong then actively suppresses the posterior for units a signal DID
    fire on, dropping recall to 0.017, worse than doing nothing. This is
    the same failure mode f1's version is protected from by construction:
    that self-test uses 4000 SYNTHETIC units with signals engineered to
    have known, non-trivial true-positive rates (specs, label_model.py
    line ~292) precisely so EM has enough correctly-shaped signal to
    estimate a sane prior from. These four real signals do not clear
    that bar yet on real, messy text.

    Falls back to max() below MIN_UNITS_FOR_LABEL_MODEL regardless of
    which combiner is selected, identical fallback rule as
    heuristic_fabrication.py, for the identical reason: EM needs enough
    units to estimate four confusion matrices from.

WHY NOT A ZERO-SHOT / LLM CLASSIFIER
    Considered. Rejected for now on the same grounds absa.py's own
    docstring gives for starting with a baseline before a trained model:
    measure the cheap thing first. The concrete next step this dev-set
    result actually points to is not "try a bigger model" but "the 44%
    invisible-to-every-signal gap is a real signal-coverage hole" -- a
    fifth signal aimed specifically at short, low-information, off-topic
    remarks (or a trained classifier, measured against this max()
    baseline the way absa_model.py was measured against ABSA's) is the
    honest next iteration, not a speculative combiner swap.

DEV-SET MEASUREMENT -- WHAT IT IS AND ISN'T
    `data/annotation/relevance_dev_set.csv`, 96 real units: the 60
    YouTube units from the five products E17's error analysis flagged as
    worst-disagreement (data/eval/e17_error_analysis.json), plus a random
    sample of ordinary units across all four sources, labelled by the
    developer reading the text directly. This is NOT the E5 human-trust
    annotation and carries none of that experiment's independence
    requirement -- it exists only to sanity-check ONE preprocessing
    heuristic's precision/recall before it is wired into scoring, the
    same supporting role F1_VALIDATION_HANDOUT.md plays for the
    fabrication signals, at much smaller scale and without the
    independence requirement that makes E5's own authenticity load-
    bearing (E5 rates THIS system's own construct against blind human
    judgement; this dev set calibrates one text-pattern detector).

    Measured 2026-08-29 (python -m src.intelligence.relevance --validate),
    n=96, 59 true-irrelevant / 37 true-relevant:

        max()          precision 1.000   recall 0.559   (tp=33 fp=0 fn=26)
        dawid_skene    precision 1.000   recall 0.017   (tp=1  fp=0 fn=58)

    Both hit perfect precision on this dev set -- no signal here ever
    fires on a genuinely relevant unit -- so the real, open cost is
    recall: max() misses the 44% no signal can see at all; dawid_skene
    additionally suppresses most of what the signals DO see, for the
    reason diagnosed above. RELEVANCE_COMBINER = "max" until a fifth
    signal or a larger, more representative dev set changes this
    measurement -- not on a hunch that the fancier combiner should
    eventually win.

RUN IT
    python -m src.intelligence.relevance --self-test
    python -m src.intelligence.relevance --validate
"""

from __future__ import annotations

import re
from typing import Optional, Sequence

VOTE_CLEAN = 0
VOTE_FIRED = 1
ABSTAIN = None

# Generic review/experience vocabulary, source-agnostic. Deliberately broad
# and recall-oriented: this signal only fires on its ABSENCE, so a false
# hit here (a word that shows up in an off-topic comment too) just makes
# the signal abstain more often, not misfire -- the safer failure mode for
# a signal near the edge of what it can support.
_EXPERIENCE_WORDS = re.compile(
    r"\b(bought|buy|purchas|order|deliver|arriv|receiv|return|refund|"
    r"warrant|use[ds]?|using|work(?:s|ed|ing)?|quality|recommend|price|"
    r"worth|value|month|week|day\d*|year|broke|broken|durab|review|"
    r"product|item|unit\b)", re.I)

# The same aspect vocabulary f4's per-aspect ABSA already uses -- reused
# rather than re-invented, so "mentions the battery" means the same thing
# in both places.
from src.intelligence.absa import ASPECT_PATTERNS  # noqa: E402

_ASPECT_RE = re.compile("|".join(ASPECT_PATTERNS.values()), re.I)

_VIDEO_ADDRESS_RE = re.compile(
    r"\b(this video|your (channel|video)|(great|nice|good|amazing|"
    r"helpful|best) (video|tutorial|explanation|guide)|thanks for\b.{0,35}?"
    r"\b(video|tutorial|explanation|guide|upload)|(like and )?"
    r"subscribe|liked (and )?subscribed)\b", re.I)

_META_COMMENTARY_RE = re.compile(
    r"\b(donate|donation|sponsor(ed|ship)?|affiliate link|link (is |in )?"
    r"(the )?(description|bio)|check out my channel|subscribe to my)\b",
    re.I)

# Two ways a unit reads as a bare question: it OPENS with a question word
# ("Is this product useful for TV" -- real corpus text, no "?" at all,
# because casual internet punctuation cannot be relied on), or it contains
# a "?" together with a question-shaped opener anywhere in the sentence
# ("please tell can we use it for Microsoft teams call?").
_QUESTION_OPENER_RE = re.compile(
    r"^\s*(does|can|could|is|are|will|would|should|do|has|have|what|why|"
    r"how|where|when)\b", re.I)
_QUESTION_INDICATOR_RE = re.compile(
    r"\b(does|can|could|is|are|will|would|should|do)\b\s+\b(it|this|that|"
    r"we|i|you|they|he|she)\b", re.I)
# True reports of USING the product -- narrower than _EXPERIENCE_WORDS on
# purpose. That broader list includes nouns like "product"/"price" that
# show up in questions too ("is this product useful for TV"); this one is
# restricted to past-tense/first-person USAGE verbs, so it only rules out
# a question that is really a review in disguise ("does it work as well
# as the one I bought last year?").
_TRUE_EXPERIENCE_RE = re.compile(
    r"\b(bought|purchas|receiv|arriv|deliver|return|refund|broke|broken|"
    r"us(?:ed|ing)|own(?:ed)?|works?\s+(?:for|on|with)\s+me|had\s+(?:it|"
    r"this|mine))\b", re.I)
MAX_QUESTION_CHARS = 200  # a longer "question" is usually a review that
                           # happens to contain one, not a bare inquiry


def _video_address_vote(unit) -> int:
    """
    Applies to every non-Amazon unit (Amazon has no "video" concept, so
    it always abstains there -- an Amazon unit is never evidence either
    way for this signal). Where it applies: FIRED if the text addresses
    the video/creator, CLEAN if it does not -- a real "checked, found
    nothing" vote, not a non-vote, which is what lets the label model
    treat "four signals looked and cleared this" as better evidence of
    relevance than "no signal could look at all".
    """
    if unit.source == "amazon":
        return ABSTAIN
    text = unit.text or ""
    return VOTE_FIRED if _VIDEO_ADDRESS_RE.search(text) else VOTE_CLEAN


def _meta_commentary_vote(unit) -> int:
    """Same applies/CLEAN/FIRED shape as _video_address_vote, for
    donation/affiliate/self-promotion language aimed at the creator."""
    if unit.source == "amazon":
        return ABSTAIN
    text = unit.text or ""
    return VOTE_FIRED if _META_COMMENTARY_RE.search(text) else VOTE_CLEAN


def _pure_question_vote(unit) -> int:
    """
    FIRED when a short unit is a forward-looking question ("does this
    work with X?", "should I return it??", or -- real corpus text with no
    terminal punctuation at all -- "Is this product useful for TV") with
    no reported experience of USING the product. A question is not an
    opinion, and scoring it as sentiment evidence either way misrepresents
    what the author actually said.

    Two ways in: the text OPENS with a question word (punctuation-
    independent, since casual comments routinely drop the "?"), or it
    carries a "?" together with a question-shaped clause anywhere
    ("please tell can we use it for Microsoft teams call?"). A longer
    unit that merely contains a rhetorical question reads as CLEAN once
    length and the true-experience check are applied.

    KNOWN FALSE-POSITIVE RISK, NOT SILENTLY PAPERED OVER: a SHORT review
    that opens with a rhetorical question ("Why would I buy anything
    else? This thing is fantastic.") still matches -- length alone does
    not distinguish it from a genuine bare question, and neither
    _TRUE_EXPERIENCE_RE nor length ruled it out in this specific case.
    Not fixed with a more elaborate rule, on purpose: the dev-set
    measurement (module docstring) found zero false positives among 37
    true-relevant units without one, so a more complex rule would be
    tuned against a hypothetical this project has not actually observed.
    Revisit if a future dev set does surface it.

    Applies to every unit short enough to judge (see MAX_QUESTION_CHARS);
    only genuinely too-long text abstains, since "does this open like a
    question" stops being a meaningful check past a certain length.
    """
    text = (unit.text or "").strip()
    if not text or len(text) > MAX_QUESTION_CHARS:
        return ABSTAIN
    opens_as_question = bool(_QUESTION_OPENER_RE.match(text))
    marked_question = "?" in text and bool(_QUESTION_INDICATOR_RE.search(text))
    if not (opens_as_question or marked_question):
        return VOTE_CLEAN
    if _TRUE_EXPERIENCE_RE.search(text):
        return VOTE_CLEAN  # "does it work as well as the one I bought last year?"
    return VOTE_FIRED


def _no_product_vocabulary_vote(unit) -> int:
    """
    FIRED when a longer, non-Amazon unit contains NEITHER generic
    review/experience vocabulary NOR any of the six-factor aspect terms
    -- the closest this module gets to a general off-topic catch (the
    nostalgia-about-a-TV-show case), at the cost of being the vaguest
    signal here.

    Scoped to length >= 8 words and source != amazon on purpose: a short
    "Works great!" or "Love it" is common, genuine, and would trip this
    signal for having no specific vocabulary at all, and Amazon reviews
    are near-universally on-topic because they are attached to a verified
    purchase of a specific listing, unlike a YouTube comment thread that
    can wander anywhere.
    """
    if unit.source == "amazon":
        return ABSTAIN
    text = unit.text or ""
    words = text.split()
    if len(words) < 8:
        return ABSTAIN
    if _EXPERIENCE_WORDS.search(text) or _ASPECT_RE.search(text):
        return VOTE_CLEAN  # checked, found real review/aspect vocabulary
    return VOTE_FIRED


HEURISTIC_RELEVANCE_ENABLED = True
# "max" or "dawid_skene" -- left at "max" because that is what the module
# docstring's dev-set measurement actually found wins (precision 1.000,
# recall 0.559 vs dawid_skene's 1.000/0.017). Change this deliberately,
# after a measurement says otherwise -- not speculatively, same rule
# absa.py's own ABSA_MODEL flag states for itself.
RELEVANCE_COMBINER = "max"
MIN_UNITS_FOR_LABEL_MODEL = 20      # same floor and same reason as
                                     # heuristic_fabrication.MIN_UNITS_FOR_LABEL_MODEL


# Plain-language reason per signal, in the SAME ORDER the votes are collected.
# A reader told only "17 comments excluded" has to take that on trust; told
# "12 were about the video, 3 were giveaway entries, 2 were questions" they can
# judge whether the filter is behaving. The signals already vote individually,
# so the reason costs nothing to carry.
SIGNAL_REASONS = (
    "about_the_video",
    "promotion_or_giveaway",
    "question_not_opinion",
    "off_topic",
)

REASON_LABELS = {
    "about_the_video": "about the video, not the product",
    "promotion_or_giveaway": "giveaway or channel promotion",
    "question_not_opinion": "a question, not an opinion",
    "off_topic": "off-topic",
}


def _collect_votes(units: Sequence) -> list[tuple]:
    """(unit, [vote_a, vote_b, vote_c, vote_d]) for every unit -- the one
    place all four signals are gathered, mirroring
    heuristic_fabrication._collect_votes exactly. Vote order matches
    SIGNAL_REASONS."""
    rows = []
    for u in units:
        rows.append((u, [
            _video_address_vote(u),
            _meta_commentary_vote(u),
            _pure_question_vote(u),
            _no_product_vocabulary_vote(u),
        ]))
    return rows


def _first_reason(votes: Sequence) -> Optional[str]:
    """The first signal that fired, as a reason string. First rather than a
    list: a unit is excluded once, and reporting one clear cause is more use
    to a reader than an intersection they then have to weigh."""
    for reason, vote in zip(SIGNAL_REASONS, votes):
        if vote == VOTE_FIRED:
            return reason
    return None


def apply_relevance_filter(units: Sequence) -> int:
    """
    Fill irrelevance_prob on units that do not already have one.

    Same contract as apply_heuristic_fabrication: existing values are
    never overwritten; returns how many units were newly scored (only
    units at least one signal actually voted on -- the rest are left at
    irrelevance_prob=None, kept rather than assumed relevant).
    """
    if not HEURISTIC_RELEVANCE_ENABLED:
        return 0
    todo = [u for u in units if getattr(u, "irrelevance_prob", None) is None
            and getattr(u, "text", None)]
    if not todo:
        return 0

    rows = _collect_votes(todo)

    if RELEVANCE_COMBINER == "dawid_skene" and len(todo) >= MIN_UNITS_FOR_LABEL_MODEL:
        from src.intelligence.label_model import fit as fit_label_model

        votes_matrix = [votes for _, votes in rows]
        try:
            out = fit_label_model(votes_matrix)
        except RuntimeError:
            pass  # inverted convergence -- fall through to max()
        else:
            n = 0
            for (u, votes), p in zip(rows, out["posteriors"]):
                if any(v is not None for v in votes):
                    u.irrelevance_prob = round(float(p), 4)
                    try:
                        u.irrelevance_reason = _first_reason(votes)
                    except AttributeError:
                        pass
                    n += 1
            return n

    n = 0
    for u, votes in rows:
        if all(v is None for v in votes):
            continue
        reason = _first_reason(votes)
        u.irrelevance_prob = 1.0 if reason else 0.0
        try:
            u.irrelevance_reason = reason
        except AttributeError:  # frozen unit -- costs the reason, not the run
            pass
        n += 1
    return n


# ------------------------------------------------------------------ self-test

def _make_unit(text: str, source: str = "youtube"):
    from dataclasses import dataclass
    from datetime import datetime, timezone

    from src.preprocess.schema import OpinionUnit

    return OpinionUnit(
        text=text, source=source, timestamp=datetime.now(timezone.utc),
        author_hash="x" * 8, rating=None, product_id="TEST",
    )


def _self_test() -> None:
    """Known-pattern checks against the exact E17 examples this module
    was built to catch, plus genuine reviews it must NOT flag."""
    ok = True

    def check(name, condition):
        nonlocal ok
        if not condition:
            ok = False
        print(f"  {'OK' if condition else 'FAIL'}: {name}")

    should_fire = [
        _make_unit("If this video was helpful, consider chipping in a few "
                   "bucks to support the channel"),
        _make_unit("Thanks for your detailed explanation of how to install "
                   "after market backup cameras"),
        _make_unit("Is this product useful for TV"),
        _make_unit("please tell can we use it for Microsoft teams call? I "
                   "mean is it having in-built mic?"),
    ]
    should_not_fire = [
        _make_unit("The battery life is terrible, dies after 2 hours of "
                    "use even after charging overnight", source="amazon"),
        _make_unit("Works great, exactly as described, fast shipping",
                    source="amazon"),
        _make_unit("Bought this three months ago and the hinge already "
                    "cracked, would not recommend", source="reddit"),
    ]

    for u in should_fire:
        votes = [_video_address_vote(u), _meta_commentary_vote(u),
                 _pure_question_vote(u), _no_product_vocabulary_vote(u)]
        check(f"fires on: {u.text[:45]!r}", any(v == VOTE_FIRED for v in votes))

    for u in should_not_fire:
        votes = [_video_address_vote(u), _meta_commentary_vote(u),
                 _pure_question_vote(u), _no_product_vocabulary_vote(u)]
        check(f"does NOT fire on: {u.text[:45]!r}",
              not any(v == VOTE_FIRED for v in votes))

    # apply_relevance_filter end-to-end, small batch -> forced max() path
    units = should_fire + should_not_fire
    n = apply_relevance_filter(units)
    check("apply_relevance_filter scores every unit with a text",
          n == len(units))
    check("irrelevance_prob=1.0 for flagged units under max() fallback",
          all(u.irrelevance_prob == 1.0 for u in should_fire))
    check("irrelevance_prob=0.0 for clean units under max() fallback",
          all(u.irrelevance_prob == 0.0 for u in should_not_fire))

    print("\nSELF-TEST", "PASSED" if ok else "FAILED")
    if not ok:
        raise SystemExit(1)


def _validate() -> None:
    """
    Precision/recall against data/annotation/relevance_dev_set.csv -- see
    the module docstring for what this dev set is and is not.
    """
    import csv
    from pathlib import Path

    from src.data.audit import _load_corpus
    from src.collect.amazon_loader import opinion_unit_from_cache_dict

    dev_path = (Path(__file__).resolve().parents[2] / "data" / "annotation"
                / "relevance_dev_set.csv")
    if not dev_path.exists():
        print(f"  No dev set at {dev_path}. Run "
              "src/eval/build_relevance_dev_set.py first.")
        return

    rows, _ = _load_corpus()
    by_key = {}
    for r in rows:
        u = opinion_unit_from_cache_dict(r)
        by_key[(r["product_id"], (u.text or "")[:80])] = u

    labelled = list(csv.DictReader(dev_path.open(encoding="utf-8")))
    matched, y_true, y_pred_max, y_pred_ds = [], [], [], []

    todo_units = []
    key_order = []
    for row in labelled:
        key = (row["product_id"], row["text_prefix"])
        u = by_key.get(key)
        if u is None:
            continue
        todo_units.append(u)
        key_order.append(key)
        y_true.append(int(row["is_irrelevant"]))

    rows_votes = _collect_votes(todo_units)
    max_scores = [1 if any(v == VOTE_FIRED for v in votes) else 0
                  for _, votes in rows_votes]

    from src.intelligence.label_model import fit as fit_label_model
    votes_matrix = [votes for _, votes in rows_votes]
    try:
        out = fit_label_model(votes_matrix)
        ds_scores = [1 if p >= 0.5 else 0 for p in out["posteriors"]]
    except RuntimeError:
        ds_scores = max_scores

    def prf(y_true, y_pred):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
        precision = tp / (tp + fp) if (tp + fp) else float("nan")
        recall = tp / (tp + fn) if (tp + fn) else float("nan")
        return precision, recall, tp, fp, fn

    print(f"  n matched to corpus: {len(y_true)} / {len(labelled)} labelled rows")
    for name, preds in (("max()", max_scores), ("dawid_skene", ds_scores)):
        p, r, tp, fp, fn = prf(y_true, preds)
        print(f"  {name:12s}  precision={p:.3f}  recall={r:.3f}  "
              f"(tp={tp} fp={fp} fn={fn})")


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
