"""
Where are inputs validated, and what is actually in the corpus?

THE QUESTION
    "In which part are we checking our inputs -- text, emojis, GIFs, markup?"

    This tool answers it with counts rather than assertions. It walks every
    collector cache, measures each input hazard, and prints which stage of the
    pipeline is responsible for it.

THE FOUR STAGES THAT TOUCH INPUT
    1. Collector `is_noise()`      -- rejects: too short, bot text, affiliate
                                      spam, non-English (via language.py)
    2. `preprocess/language.py`    -- script and function-word density gate
    3. `preprocess/clean.py`       -- HTML, entities, invisibles, URL/mention
                                      convention. Emoji deliberately KEPT.
    4. `intelligence/sentiment.py` -- 512-token truncation

    Stage 3 did not exist until 2026-07-28. Before that, raw cached text went
    straight into RoBERTa carrying whatever markup the platform embedded, which
    is what this tool was written to size.

WHAT IS STILL NOT HANDLED, AND WHY THAT IS DEFENSIBLE
    GIFs, images, stickers and video attachments never enter the corpus at all.
    Both collectors read text fields only -- Amazon's review body and YouTube's
    comment text. There is no ingestion path for binary media, so there is
    nothing to validate. Worth stating explicitly in the report, because
    "we do not handle GIFs" and "GIFs cannot reach our pipeline" are very
    different answers to the same question.

Run:  python -m src.eval.diagnose_inputs
      python -m src.eval.diagnose_inputs --sentiment   (measures model impact)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from src.preprocess.clean import (
    clean_for_sentiment,
    emoji_count,
    is_emoji_only,
    needs_cleaning,
)
from src.preprocess.language import looks_english, script_is_latin

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
EVAL_DIR = DATA_DIR / "eval"
OUT_PATH = EVAL_DIR / "input_diagnosis.json"

SOURCE_CACHES = {
    "amazon": "raw_cache.jsonl",
    "youtube": "youtube_cache.jsonl",
    "reddit": "reddit_cache.jsonl",
}

_TAG_RE = re.compile(r"<[a-zA-Z/][^>]*>")
_ENT_RE = re.compile(r"&(?:#\d+|#x[0-9a-fA-F]+|[a-zA-Z]+);")
_URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
_INVIS_RE = re.compile("[​-‏⁠-⁤﻿‪-‮]")
_MENTION_RE = re.compile(r"(?<![\w])@\w{2,}")
_WS_RE_AUDIT = re.compile(r"\s+")

# Long reviews are silently truncated at 512 tokens. Word count is a cheap
# proxy -- RoBERTa averages ~1.3 word-pieces per English word, so ~390 words.
TRUNCATION_WORD_ESTIMATE = 390


def audit_source(path: Path) -> dict:
    stats = Counter()
    tag_examples: list[str] = []
    total_tags = 0

    for line in path.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        text = json.loads(line).get("text", "") or ""
        stats["units"] += 1

        tags = _TAG_RE.findall(text)
        if tags:
            stats["html_tags"] += 1
            total_tags += len(tags)
            if len(tag_examples) < 3:
                tag_examples.append(text[:150])
        if _ENT_RE.search(text):
            stats["html_entities"] += 1
        if _URL_RE.search(text):
            stats["urls"] += 1
        if _MENTION_RE.search(text):
            stats["mentions"] += 1
        if _INVIS_RE.search(text):
            stats["invisible_chars"] += 1
        if emoji_count(text):
            stats["has_emoji"] += 1
        if is_emoji_only(text):
            stats["no_analysable_words"] += 1
        if not script_is_latin(text):
            stats["non_latin_script"] += 1
        elif not looks_english(text):
            stats["not_english"] += 1
        if len(text.split()) > TRUNCATION_WORD_ESTIMATE:
            stats["likely_truncated"] += 1

        # Split cosmetic from substantive, because reporting them together
        # overstates the finding. Amazon reviews are full of double spaces, so
        # "text changes on clean" is ~99.9% -- almost all of it whitespace
        # collapsing, which no tokenizer cares about. The number that matters is
        # the one where MARKUP was removed.
        cleaned = clean_for_sentiment(text)
        if cleaned != text:
            if _WS_RE_AUDIT.sub(" ", text).strip() == cleaned:
                stats["whitespace_only"] += 1
            else:
                stats["substantive_change"] += 1

    return {
        "units": stats["units"],
        "counts": {k: v for k, v in stats.items() if k != "units"},
        "total_html_tags": total_tags,
        "tag_examples": tag_examples,
    }


def measure_sentiment_impact(path: Path, sample: int = 400) -> dict | None:
    """
    Does cleaning actually change what the model outputs?

    Prevalence alone does not establish harm. This draws units that cleaning
    would alter, runs the model on both forms, and reports label flips and
    mean probability shift. Requires `transformers`; returns None without it.
    """
    try:
        from src.intelligence.sentiment import analyze_sentiment_batch
    except ImportError:
        return None

    raw_texts: list[str] = []
    for line in path.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        t = json.loads(line).get("text", "") or ""
        if needs_cleaning(t):
            raw_texts.append(t)
        if len(raw_texts) >= sample:
            break
    if not raw_texts:
        return {"n": 0}

    cleaned = [clean_for_sentiment(t) for t in raw_texts]
    before = analyze_sentiment_batch(raw_texts)
    after = analyze_sentiment_batch(cleaned)

    flips = sum(1 for a, b in zip(before, after) if a["label"] != b["label"])
    shifts = [
        abs(a["scores"].get(k, 0.0) - b["scores"].get(k, 0.0))
        for a, b in zip(before, after)
        for k in ("positive", "neutral", "negative")
    ]
    flipped_examples = [
        {"raw": r[:110], "before": a["label"], "after": b["label"]}
        for r, a, b in zip(raw_texts, before, after)
        if a["label"] != b["label"]
    ][:5]

    return {
        "n": len(raw_texts),
        "label_flips": flips,
        "flip_rate": flips / len(raw_texts),
        "mean_prob_shift": sum(shifts) / len(shifts),
        "max_prob_shift": max(shifts),
        "examples": flipped_examples,
    }


def report(results: dict, impact: dict | None) -> None:
    print("=" * 72)
    print("INPUT VALIDATION AUDIT -- what reaches the sentiment model")
    print("=" * 72)

    print("""
Pipeline stages that inspect input:
  1. collector is_noise()      length, bot text, affiliate spam, language
  2. preprocess/language.py    Latin script + English function-word density
  3. preprocess/clean.py       HTML, entities, invisibles, URL/@ convention
  4. sentiment.py              512-token truncation

GIFs / images / stickers: no ingestion path exists. Both collectors read text
fields only, so binary media cannot enter the corpus.
""")

    labels = [
        ("html_tags", "HTML tags", "stripped by clean.py"),
        ("html_entities", "HTML entities", "decoded by clean.py"),
        ("urls", "URLs", "-> `http` (model card)"),
        ("mentions", "@mentions", "-> `@user` (model card)"),
        ("invisible_chars", "invisible chars", "removed by clean.py"),
        ("has_emoji", "contains emoji", "KEPT -- see below"),
        ("no_analysable_words", "no words (emoji/punct only)", "is_noise rejects"),
        ("non_latin_script", "non-Latin script", "is_noise rejects"),
        ("not_english", "Latin but not English", "is_noise rejects"),
        ("likely_truncated", "may exceed 512 tokens", "truncated silently"),
        ("whitespace_only", "changes: whitespace only", "cosmetic"),
        ("substantive_change", "CHANGES: MARKUP REMOVED", "the real number"),
    ]

    for source, r in results.items():
        n = r["units"]
        print(f"\n--- {source}  (n = {n:,})")
        print(f"    {'hazard':<30}{'count':>9}{'pct':>8}   handled by")
        for key, label, handler in labels:
            v = r["counts"].get(key, 0)
            if v == 0 and key != "substantive_change":
                continue
            mark = "**" if key == "substantive_change" else "  "
            print(f"  {mark}{label:<30}{v:>9,}{100 * v / n:>7.1f}%   {handler}")
        if r["total_html_tags"]:
            per = r["total_html_tags"] / max(1, r["counts"].get("html_tags", 1))
            print(f"    ({r['total_html_tags']:,} tags total, {per:.1f} per affected unit)")

    for source, r in results.items():
        if r["tag_examples"]:
            print(f"\n  Example raw {source} text carrying markup:")
            for ex in r["tag_examples"][:2]:
                print(f"    > {ex.replace(chr(10), ' ')}")
            break

    print("\n" + "-" * 72)
    print("WHY EMOJI ARE KEPT RATHER THAN STRIPPED")
    print("-" * 72)
    print("""
  The sentiment checkpoint is `twitter-roberta-base-sentiment-latest`, trained
  on ~124M tweets. Emoji are not out-of-distribution for it -- they are among
  the most sentiment-bearing tokens it ever saw. Stripping them would destroy
  signal while looking like cleaning.

  The rule is therefore not "remove non-text" but:
      keep what the model was trained on    emoji, caps, casual punctuation
      remove what it never saw              HTML markup, control characters
      normalise what it saw in one form     URLs -> `http`, @x -> `@user`
""")

    if impact is None:
        print("-" * 72)
        print("SENTIMENT IMPACT: not measured (transformers unavailable here).")
        print("Run `python -m src.eval.diagnose_inputs --sentiment` in the venv.")
        print("Prevalence alone does not establish harm -- that run is what")
        print("turns this from a code-quality point into a measured finding.")
        print("-" * 72)
        return

    print("-" * 72)
    print("SENTIMENT IMPACT -- does cleaning change the model's output?")
    print("-" * 72)
    if not impact.get("n"):
        print("  No units needed cleaning.")
        return
    print(f"\n  sampled units needing clean   {impact['n']:,}")
    print(f"  label flips                   {impact['label_flips']:,} "
          f"({100 * impact['flip_rate']:.1f}%)")
    print(f"  mean probability shift        {impact['mean_prob_shift']:.4f}")
    print(f"  max probability shift         {impact['max_prob_shift']:.4f}")
    for ex in impact.get("examples", []):
        print(f"    {ex['before']:>8} -> {ex['after']:<8} | {ex['raw']}")

    print()
    if impact["flip_rate"] > 0.01 or impact["mean_prob_shift"] > 0.01:
        print("  VERDICT: markup materially changes model output. The corpus")
        print("  should be re-inferred through clean_for_sentiment(). Note this")
        print("  invalidates data/sentiment_cache.jsonl (keyed on text hash),")
        print("  so budget a full re-run (~40 min).")
    else:
        print("  VERDICT: markup is present but the model is robust to it.")
        print("  Adopt cleaning for correctness, but this is not a live defect")
        print("  and does not invalidate existing sentiment results.")
    print("-" * 72)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentiment", action="store_true",
                    help="also run the model on raw vs cleaned text")
    ap.add_argument("--sample", type=int, default=400)
    args = ap.parse_args()

    results, impact, first_path = {}, None, None
    for source, filename in SOURCE_CACHES.items():
        path = DATA_DIR / filename
        if not path.exists():
            continue
        results[source] = audit_source(path)
        if first_path is None:
            first_path = path

    if not results:
        print("No source caches found. Run the collectors first.")
        sys.exit(0)

    if args.sentiment and first_path is not None:
        impact = measure_sentiment_impact(first_path, args.sample)

    report(results, impact)

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(
        json.dumps({"sources": results, "sentiment_impact": impact}, indent=2),
        encoding="utf-8",
    )
    print(f"\nWritten to {OUT_PATH.relative_to(DATA_DIR.parent)}")


if __name__ == "__main__":
    main()
