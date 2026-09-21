"""
Aspect-Based Sentiment Analysis: what does this unit say about THIS aspect?

WHAT IT IS FOR, AND THE HONEST SIZE OF IT
    The schema has carried `aspect_polarities` since the beginning and
    `factors._scored_units` has a per-aspect branch, with nothing feeding
    either. This is the producer.

    Measured before building (regex-lexicon upper bound over the real corpus):

        products where an aspect clears N_SRC in >= 2 sources
          sound 21   price 9   connectivity 8   comfort 7
          battery 6  display 4  build 4         performance 2
          ANY aspect: 33 of 330      (overall f4 computes for 111)

    So PER-ASPECT f4 IS A MINORITY FEATURE and must be reported as one -- 33 is
    a ceiling, not an estimate, because a regex MENTION is not an opinion and a
    real extractor is stricter. The larger value is unit-level: "what do people
    say about the battery" needs no second source and no per-source gate, and it
    is what a reader of a trust report actually wants.

THE BASELINE FIRST, AND WHY
    The obvious move is to fine-tune DeBERTa on SemEval. This module starts one
    step earlier: score the EXISTING, ALREADY-VALIDATED sentiment model
    (E3a: accuracy 0.9402, ECE 0.0117) on the aspect's local clause, and measure
    it on SemEval. That number is the bar any trained model has to beat.

    Skipping the baseline is how a project ends up with a fine-tuned model that
    is worse than a two-line heuristic and nobody finds out. It is the same
    discipline E14 applied to f1: measure the cheap thing, pre-register the bar.

    NOTE THE DOMAIN. SemEval-2014 ships laptops and restaurants. LAPTOPS is
    genuinely close to this corpus (Electronics); restaurants is not, and is
    kept only as the out-of-domain contrast -- the transfer question that E9b
    settled the hard way for f1 applies here too, and this time it is measured
    before anything is deployed rather than after.

WHAT THE OFFICIAL TEST SET WOULD ADD, AND WHY IT IS ABSENT
    The mirror we have carries genuine TRAINING data but the Phase A/B test
    files are unlabelled competition inputs (see src/data/verify_semeval.py).
    So evaluation here is a held-out split of train, which is honest but is NOT
    comparable to published SemEval baselines. Do not quote it as though it
    were. One further META-SHARE record fixes that.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
SEMEVAL_DIR = DATA_DIR / "semeval2014"

# v2 is the corrected release. The mirror also ships Restaurants_Train.xml
# (3,044 sentences vs v2's 3,041) and loading both would double-count nearly
# the whole corpus -- so the filenames are pinned rather than globbed.
TRAIN_FILES = {
    "laptops": "Laptop_Train_v2.xml",
    "restaurants": "Restaurants_Train_v2.xml",
}

# SemEval has four classes. Our sentiment model has three, and `conflict`
# ("the food was great but the service was awful", about ONE aspect) has no
# counterpart in it. Conflict units are kept in the data and EXCLUDED from the
# baseline's scoring rather than silently mapped onto neutral -- mapping would
# credit the model for a distinction it cannot express.
POLARITIES = ("positive", "negative", "neutral", "conflict")
SCORABLE = ("positive", "negative", "neutral")

# Aspect taxonomy for THIS corpus. SemEval's laptop aspect terms are specific
# strings ("battery life", "screen"), which do not enumerate what electronics
# reviewers mention. These are the buckets f4 can aggregate over; the regexes
# are recall-oriented because a missed mention costs the aspect an observation
# while a false one is diluted by the polarity step.
ASPECT_PATTERNS = {
    "battery": r"\b(batter|charg|power ?bank|backup|mah\b)",
    "sound": r"\b(sound|audio|bass|treble|music|volume|noise ?cancel|anc\b|mic\b)",
    "display": r"\b(screen|display|resolution|brightness|pixel|touch)",
    "build": r"\b(build|material|plastic|sturdy|durab|flimsy)",
    "price": r"\b(price|value for money|worth|expensive|cheap|budget|cost)",
    "connectivity": r"\b(bluetooth|wi-?fi|connect|pair|range|latency)",
    "comfort": r"\b(comfort|fit\b|ear|wear|light ?weight|heavy)",
    "performance": r"\b(perform|speed|fast|slow|lag|smooth|responsive)",
}
_ASPECT_RE = {k: re.compile(v, re.I) for k, v in ASPECT_PATTERNS.items()}

# Clause boundaries. "great sound but terrible battery" must not give both
# aspects the same polarity, which is the entire point of doing ABSA rather
# than reusing the document-level sentiment score.
_CLAUSE_SPLIT = re.compile(
    r"(?:[.!?;]|\b(?:but|however|although|though|whereas|while)\b|,\s*(?=though\b))",
    re.I)
_TRAILING_CONJ = re.compile(
    r"\s*\b(?:but|however|although|though|whereas|while|and|or)\s*$", re.I)


@dataclass(frozen=True)
class AspectExample:
    """One (sentence, aspect term, polarity) triple from SemEval."""
    text: str
    term: str
    polarity: str
    start: int
    end: int
    domain: str


def load_semeval(directory: Optional[Path] = None,
                 domains: Iterable[str] = ("laptops",)) -> list[AspectExample]:
    """
    Load SemEval-2014 aspect-TERM examples.

    Defaults to laptops only: it is the in-domain half. Pass
    domains=("laptops", "restaurants") for the out-of-domain contrast.
    """
    directory = directory or SEMEVAL_DIR
    out: list[AspectExample] = []
    for dom in domains:
        fname = TRAIN_FILES.get(dom)
        if not fname:
            raise ValueError(f"unknown domain {dom!r}; expected {sorted(TRAIN_FILES)}")
        path = directory / fname
        if not path.exists():
            continue
        root = ET.parse(path).getroot()
        for s in root.findall(".//sentence"):
            text = (s.findtext("text") or "").strip()
            if not text:
                continue
            for at in s.findall(".//aspectTerm"):
                pol = at.get("polarity")
                term = at.get("term")
                if pol not in POLARITIES or not term:
                    continue
                try:
                    start, end = int(at.get("from")), int(at.get("to"))
                except (TypeError, ValueError):
                    continue
                out.append(AspectExample(text, term, pol, start, end, dom))
    return out


def clause_for(text: str, start: int, end: int) -> str:
    """
    The clause containing the span [start, end).

    Splitting on contrastive conjunctions as well as terminators is the load-
    bearing part: "great sound but terrible battery life" is ONE sentence with
    two aspects of opposite polarity, and any method that hands the whole
    sentence to a document-level classifier gets both wrong in the same
    direction. Falls back to the full text when the span cannot be located,
    which is worse but never wrong-by-construction.
    """
    if not text:
        return ""
    if not (0 <= start < end <= len(text)):
        return text
    bounds = [0] + [m.end() for m in _CLAUSE_SPLIT.finditer(text)] + [len(text)]
    for lo, hi in zip(bounds, bounds[1:]):
        if lo <= start < hi:
            # Strip a TRAILING contrastive conjunction. Boundaries are taken at
            # match END, so "The sound is great but" keeps the "but" that
            # belongs to the NEXT clause -- and a trailing "but" drags a
            # positive clause toward neutral in exactly the sentences where
            # getting the two aspects apart is the whole job.
            clause = _TRAILING_CONJ.sub("", text[lo:hi].strip(" ,;")).strip(" ,;")
            return clause or text
    return text


def _resolve_patterns(patterns: Optional[dict[str, str]]) -> dict[str, re.Pattern]:
    """The module's default compiled taxonomy when `patterns` is None (the
    fast path every existing caller still takes), or a freshly compiled
    dict when a category-specific one is given -- see
    src.intelligence.aspect_taxonomy, the only place that passes one.
    Python's own `re` module memoises identical pattern strings, so
    recompiling the same category's patterns across many units in one
    apply_absa call costs nothing extra in practice."""
    if patterns is None:
        return _ASPECT_RE
    return {k: re.compile(v, re.I) for k, v in patterns.items()}


def aspects_in(text: str, patterns: Optional[dict[str, str]] = None) -> set[str]:
    """Which taxonomy aspects this text mentions at all."""
    rx = _resolve_patterns(patterns)
    return {a for a, r in rx.items() if r.search(text or "")}


def aspect_spans(text: str, patterns: Optional[dict[str, str]] = None) -> list[tuple[str, int, int]]:
    """(aspect, start, end) for every taxonomy match, for clause extraction."""
    rx = _resolve_patterns(patterns)
    out = []
    for a, r in rx.items():
        for m in r.finditer(text or ""):
            out.append((a, m.start(), m.end()))
    return sorted(out, key=lambda t: t[1])


def polarities_for_unit(text: str, analyse, patterns: Optional[dict[str, str]] = None) -> dict[str, str]:
    """
    {aspect: polarity} for one unit, using `analyse(list[str]) -> list[dict]`.

    `analyse` is injected rather than imported so this is testable without
    loading a transformer, and so the baseline and any trained replacement are
    interchangeable at the call site. `patterns` (aspect key -> regex string)
    picks the taxonomy this text is scored against -- the module's own
    ASPECT_PATTERNS by default, or a category-specific one from
    src.intelligence.aspect_taxonomy.

    Where an aspect matches several times, the clauses are scored separately and
    the STRONGEST non-neutral verdict wins -- a review that says "battery is
    fine" and later "battery died in a week" is not neutral about the battery.
    """
    spans = aspect_spans(text, patterns)
    if not spans:
        return {}
    clauses = [clause_for(text, s, e) for _, s, e in spans]
    scored = analyse(clauses)
    best: dict[str, tuple[float, str]] = {}
    for (aspect, _, _), res in zip(spans, scored):
        scores = res.get("scores") or res
        label = max(SCORABLE, key=lambda k: scores.get(k, 0.0))
        conf = scores.get(label, 0.0)
        if label == "neutral":
            conf *= 0.5  # neutral never outranks a confident polarity
        if aspect not in best or conf > best[aspect][0]:
            best[aspect] = (conf, label)
    return {a: lab for a, (_, lab) in best.items()}


# "baseline" (default) or "finetuned" -- see src/intelligence/absa_model.py's
# module docstring for the measurement behind this choice. The fine-tuned
# model (cardiffnlp/twitter-roberta-base-sentiment-latest, continued in
# training on SemEval-2014 laptop clauses) beats the baseline on held-out
# mixed-polarity accuracy by point estimate (0.603 vs 0.539), but a paired
# exact sign test over the 11 disagreements at n=78 does NOT clear p<0.05
# (p=0.227). Left at "baseline" rather than flipped on that result -- this
# project's own E6 rule is that a favourable point estimate on a
# comparison that does not clear significance is not a win, and f1's own
# HEURISTIC_F1_ENABLED was flipped on only once --self-test AND --validate
# had BOTH run and the finding was recorded, not on a promising direction.
# Change this deliberately, after --train has produced a result that
# actually clears the bar -- not speculatively.
ABSA_MODEL = "baseline"


def _default_analyse(batch: int):
    """Whichever model ABSA_MODEL currently names. A "finetuned" request
    with no saved model on disk (absa_model.py's --train was never run
    here) degrades to the baseline rather than raising -- the same "a
    missing artifact costs a feature, not the pipeline" rule this
    project's other optional models already follow."""
    if ABSA_MODEL == "finetuned":
        from src.intelligence.absa_model import load_finetuned, make_analyse

        loaded = load_finetuned()
        if loaded is not None:
            model, tokenizer = loaded
            return make_analyse(model, tokenizer, batch_size=batch)

    from src.intelligence.sentiment import analyze_sentiment_batch

    def analyse(texts):
        return analyze_sentiment_batch(texts, batch_size=batch)

    return analyse


def apply_absa(units: Sequence, analyse=None, batch: int = 64,
               patterns: Optional[dict[str, str]] = None) -> int:
    """
    Fill `aspect_polarities` on units that do not have one.

    A separate pipeline step, like apply_credibility / apply_fabrication /
    apply_sponsorship, so "did real aspect data reach f4?" is answerable by
    looking at the pipeline rather than being a hidden default.

    `analyse` injected explicitly (tests, absa_model.py's own evaluation)
    always wins; with none given, ABSA_MODEL picks baseline or finetuned.
    `patterns` picks the aspect taxonomy every unit in this call is scored
    against (see polarities_for_unit) -- callers score a whole product's
    units in one apply_absa call, so this is set ONCE per call, from that
    product's own detected category, not per unit.
    """
    if analyse is None:
        analyse = _default_analyse(batch)

    n = 0
    for u in units:
        if getattr(u, "aspect_polarities", None) is not None:
            continue
        text = getattr(u, "text", None)
        if not text:
            continue
        pol = polarities_for_unit(text, analyse, patterns)
        if not pol:
            continue
        try:
            u.aspect_polarities = pol
        except AttributeError:  # frozen/immutable
            continue
        n += 1
    return n
