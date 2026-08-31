"""
Project status audit.

Answers, from the actual filesystem rather than memory:
  - which datasets are present and which are missing
  - what each missing one blocks
  - what the corpus can currently support
  - which models have MEASURED accuracy and which are merely assumed

Run:  python -m src.data.audit
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

from src.data.registry import ALL, ANNOTATION_PLAN, DATA_ROOT, REQUIRED
from src.trust.constants import N_MIN, N_SRC

ROOT = Path(__file__).resolve().parents[2]

# Every collector writes its own cache. The audit reads all of them, because
# "how many sources does this corpus have" is the question f4 turns on, and
# reading only the Amazon cache answers it wrongly the moment a second
# collector runs.
SOURCE_CACHES = {
    "amazon": "raw_cache.jsonl",
    "flipkart": "flipkart_cache.jsonl",
    "youtube": "youtube_cache.jsonl",
    # reddit_cache.jsonl HAS NEVER EXISTED. The Reddit collector writes
    # reddit_opencli_cache.jsonl (src/collect/reddit_opencli.py), so every
    # corpus read since Reddit was added has silently seen zero Reddit units --
    # the same filename drift this module's own load_corpus() docstring
    # records for flipkart_cache.jsonl in 2026-07-30, repeated for a second
    # source. Found 2026-08-29 when not one of the 60 E5 annotation products
    # showed a reddit unit despite Reddit being a documented fourth source.
    #
    # The blast radius is small only because the cache itself is small (146
    # units, 2 products): live Reddit collection writes to the DATABASE, not
    # here. It was still wrong, and it was invisible.
    "reddit": "reddit_opencli_cache.jsonl",
    # The creator's own spoken review, one unit per video, built by
    # src/intelligence/transcript_evidence.py from the raw transcripts
    # src/collect/youtube_transcript.py fetches. Registered here so it reaches
    # score_corpus and the eval tools the same way every other source does --
    # this dict is the single place a source is declared (see load_corpus()'s
    # own docstring on what a second copy cost the last time one existed).
    "youtube_transcript": "youtube_transcript_cache.jsonl",
}


def _rule(title: str) -> None:
    print()
    print("=" * 74)
    print(title)
    print("=" * 74)


def audit_datasets() -> list:
    _rule("1. DATASETS")
    missing = []
    for d in ALL:
        if d.verdict == "NOT_NEEDED":
            mark, status = "  --", "not needed"
        elif d.exists():
            mark, status = "  OK", "present"
        else:
            mark = "  !!" if d.verdict == "REQUIRED" else "  ??"
            status = "MISSING"
            if d.verdict == "REQUIRED":
                missing.append(d)
        print(f"{mark}  {d.verdict:<11} {d.name[:44]:<44} {status}")
    if missing:
        print()
        print(f"  {len(missing)} required dataset(s) missing. Each blocks:")
        for d in missing:
            print(f"    - {d.name[:50]}")
            print(f"        blocks: {', '.join(d.blocks)}")
            print(f"        get it: {d.url}")
    return missing


def _load_corpus() -> tuple[list[dict], dict[str, int]]:
    """All cached units across every collector, plus a per-source unit count."""
    rows: list[dict] = []
    present: dict[str, int] = {}
    for source, filename in SOURCE_CACHES.items():
        cache = DATA_ROOT / filename
        if not cache.exists():
            continue
        found = [json.loads(l) for l in cache.open(encoding="utf-8") if l.strip()]
        for r in found:
            r.setdefault("source", source)
        rows.extend(found)
        present[source] = len(found)
    return rows, present


def f4_eligible_products(rows: list[dict]) -> list[str]:
    """
    Products f4 can actually be computed for: at least N_SRC units in at least
    two distinct sources.

    Total unit count is not a proxy for this and reading it as one is the
    mistake this function exists to prevent -- 52,000 Amazon reviews across 300
    products yield exactly zero eligible products, because a divergence needs
    two distributions to compare.
    """
    by_product: dict[str, collections.Counter] = collections.defaultdict(
        collections.Counter)
    for r in rows:
        by_product[r["product_id"]][r.get("source", "amazon")] += 1
    return sorted(p for p, c in by_product.items()
                  if sum(1 for n in c.values() if n >= N_SRC) >= 2)


def audit_corpus() -> dict:
    _rule("2. CORPUS")
    rows, present = _load_corpus()
    if not rows:
        print("  No corpus cached. Run: python -m src.collect.amazon_loader")
        return {}

    per_product = collections.Counter(r["product_id"] for r in rows)
    per_source = collections.Counter(r.get("source", "amazon") for r in rows)
    scorable = sum(1 for c in per_product.values() if c >= N_MIN)

    f4_eligible = f4_eligible_products(rows)

    print(f"  units                {len(rows):,}")
    print(f"  products             {len(per_product):,}")
    print(f"  units/product        {min(per_product.values())}-{max(per_product.values())}")
    print(f"  sources              {dict(per_source)}")
    print(f"  scorable products    {scorable}/{len(per_product)}  (need >= {N_MIN} units)")
    print(f"  f4-eligible products {len(f4_eligible)}/{len(per_product)}  "
          f"(need >= {N_SRC} units in 2+ sources)")

    ratings = collections.Counter(r["rating"] for r in rows if r.get("rating"))
    if ratings:
        total = sum(ratings.values())
        print(f"  rating distribution  " + "  ".join(
            f"{int(k)}*:{v} ({v/total*100:.0f}%)" for k, v in sorted(ratings.items())))
        weak = sum(v for k, v in ratings.items() if k != 3.0)
        print(f"  usable weak labels   {weak}/{total} (3-star discarded as ambiguous)")

    print()
    if scorable == 0:
        print(f"  [BLOCKER] No product reaches {N_MIN} units, so every product")
        print("            returns INSUFFICIENT EVIDENCE. The corpus must be")
        print("            rebuilt: python -m src.collect.amazon_loader")
    if len(per_source) < 2:
        print("  [BLOCKER] Single source only. f4 (Cross-Platform Agreement) --")
        print("            the project's headline factor -- cannot be computed")
        print("            at all until a second source is collected.")
    elif not f4_eligible:
        print(f"  [BLOCKER] {len(per_source)} sources present, but no product clears")
        print(f"            {N_SRC} units in two of them, so f4 still cannot be")
        print("            computed for any product. Collect more of the thinner source.")
    else:
        print(f"  f4 computes on {len(f4_eligible)} product(s). Every other product")
        print("  falls back to the renormalised weight scheme with f4 absent.")

    return {"units": len(rows), "products": len(per_product), "scorable": scorable,
            "sources": dict(per_source), "f4_eligible": len(f4_eligible),
            "per_source_files": present}


def _measured_sentiment() -> dict | None:
    """
    The result E3a actually produced, or None if it has never been run. Read
    from disk rather than hardcoded: 'measured' has to mean a script produced
    it, otherwise this section is just another stale doc.
    """
    path = DATA_ROOT / "eval" / "sentiment_eval.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def audit_components() -> None:
    _rule("3. COMPONENTS AND MEASURED ACCURACY")
    print("  Accuracy is only 'measured' if an evaluation script produced it.")
    print("  Nothing below is taken on faith from a model card.")
    print()
    e3a = _measured_sentiment()
    if e3a is None:
        sentiment_acc = "UNMEASURED"
    else:
        sentiment_acc = f"acc {e3a['accuracy']:.4f} ECE {e3a['ece']:.4f}"

    rows = [
        # "NOT BUILT" was stale twice over: the detector was built and switched
        # on 2026-08-03, then E9b measured its transfer to this corpus at
        # ROC-AUC 0.550 [0.419, 0.681] and it was switched off again. Built,
        # measured, and deliberately disabled is a different state from absent,
        # and an audit that prints "NOT BUILT" hides the measurement.
        ("f1 Authenticity", "src/intelligence/fake_detect.py", "XGBoost",
         "CLOSED (E2/E9b/E14)", "ours 0.550-0.613, chance", "3 negatives; needs human labels"),
        ("f2 Credibility", "src/intelligence/credibility.py", "rubric",
         "BUILT", "n/a - deterministic", "-"),
        # Built 2026-08-04 on the YouTube creator-declared paid-promotion flag,
        # NOT on the "regex+LLM" this row used to name -- E11 killed the lexicon
        # basis and the description regex was measured and rejected separately
        # (47% affiliate boilerplate; disclosure hits are negations). Ground
        # truth, so there is no accuracy to report and nothing to fit; what
        # limits it is coverage, since the flag is self-declared.
        ("f3 Sponsorship", "src/intelligence/sponsorship.py", "declared flag",
         "BUILT (youtube only)", "ground truth - self-declared", "coverage, not accuracy"),
        ("f4 Agreement", "src/trust/factors.py", "JSD",
         "BUILT", "n/a - deterministic", "needs 2 sources"),
        ("f5 Temporal", "src/trust/factors.py", "burstiness",
         "BUILT", "n/a - deterministic", "-"),
        ("f6 Sufficiency", "src/trust/factors.py", "Kish N_eff",
         "BUILT", "n/a - deterministic", "-"),
        ("Sentiment", "src/intelligence/sentiment.py", "twitter-roberta",
         "BUILT", sentiment_acc, "E3"),
        ("ABSA", "src/intelligence/absa.py", "DeBERTa",
         "NOT BUILT", "none", "E3"),
        ("Resolution", "src/resolve/", "embeddings",
         "NOT BUILT", "none", "E4"),
    ]
    # Widths are derived, not hand-set: f1's "BUILT, DISABLED (E9b)" overran the
    # old <11 status column and ran three fields together into an unreadable
    # line. A table whose columns are constants silently breaks the first time a
    # status gets more honest than it used to be.
    w_name = max(len("component"), *(len(r[0]) for r in rows)) + 2
    w_stat = max(len("status"), *(len(r[3]) for r in rows), len("MISSING FILE")) + 2
    w_acc = max(len("accuracy"), *(len(r[4]) for r in rows)) + 2
    print(f"  {'component':<{w_name}}{'status':<{w_stat}}"
          f"{'accuracy':<{w_acc}}{'evaluation'}")
    print("  " + "-" * (w_name + w_stat + w_acc + len("evaluation")))
    for name, path, kind, status, acc, ev in rows:
        exists = (ROOT / path).exists()
        shown = status if exists or status == "NOT BUILT" else "MISSING FILE"
        print(f"  {name:<{w_name}}{shown:<{w_stat}}{acc:<{w_acc}}{ev}")

    print()
    if e3a is None:
        print("  The one that matters: SENTIMENT IS UNMEASURED.")
        print("  cardiffnlp/twitter-roberta-base-sentiment-latest is trained on")
        print("  ~124M tweets. It is being applied to product reviews, which are")
        print("  longer, and routinely mixed ('great sound, terrible app') -- a")
        print("  pattern that barely exists on Twitter. The 0.92 target in the")
        print("  synopsis is an aspiration, not a result.")
        print()
        print("  Measure it before trusting it:")
        print("      python -m src.eval.eval_sentiment")
    else:
        verdict = "PASSED" if e3a.get("passed") else "FAILED"
        print(f"  E3a sentiment: {verdict} on {e3a['n_units']:,} units, "
              f"labels = {e3a['label_source']}")
        print(f"    accuracy {e3a['accuracy']:.4f} vs {e3a['majority_baseline']:.2f} "
              f"majority baseline, macro-F1 {e3a['macro_f1']:.4f}")
        print(f"    ECE {e3a['ece']:.4f}  ({e3a.get('ece_confidence_basis', 'basis not recorded')})")
        for p in e3a.get("problems", []):
            print(f"    [!] {p}")
        print()
        print("  These are WEAK labels -- star ratings, not human judgement. They")
        print("  measure agreement with the rating, and a review whose text")
        print("  contradicts its own stars counts as a model error here even when")
        print("  the model read the text correctly. The ~100-unit hand-check in")
        print("  the annotation plan exists to size that gap.")


def _youtube_remaining() -> tuple[int, int]:
    """(attempted, total) products for the YouTube collector, from its checkpoint."""
    progress = DATA_ROOT / "youtube_progress.json"
    meta = DATA_ROOT / "meta_cache.jsonl"
    if not progress.exists():
        return 0, 0
    try:
        attempted = len(json.loads(progress.read_text(encoding="utf-8"))["attempted"])
    except (json.JSONDecodeError, KeyError, OSError):
        return 0, 0
    total = sum(1 for l in meta.open(encoding="utf-8") if l.strip()) if meta.exists() else 0
    return attempted, total


def audit_next_steps(missing, corpus) -> None:
    _rule("4. NEXT STEPS, IN DEPENDENCY ORDER")
    steps = []
    if corpus.get("scorable", 0) == 0:
        steps.append(("Rebuild the corpus at the raised caps",
                      "python -m src.collect.amazon_loader", "30-60 min", "unblocks everything"))

    e3a = _measured_sentiment()
    if e3a is None:
        steps.append(("Measure sentiment on rating-derived weak labels",
                      "python -m src.eval.eval_sentiment", "20 min",
                      "decides whether the model needs replacing -- do this FIRST, "
                      "it is cheap and may invalidate later work"))
    elif not e3a.get("passed"):
        steps.append(("Fix sentiment: " + "; ".join(e3a.get("problems", ["see report"])),
                      "python -m src.eval.eval_sentiment --model <alternative>", "1-3 h",
                      "f1 and f4 consume probabilities, not labels, so a "
                      "miscalibrated model corrupts both"))

    if any(d.key == "amazon_meta" for d in missing):
        steps.append(("Collect product metadata (titles, brand, avg rating)",
                      "python -m src.collect.amazon_meta", "30 min",
                      "required for identity resolution and the E6 baseline"))

    # A low usable rate makes collecting MORE of the same source the wrong next
    # move, so this has to come before the resume step rather than after it.
    diag_path = DATA_ROOT / "eval" / "f4_diagnosis.json"
    diag = None
    if diag_path.exists():
        try:
            diag = json.loads(diag_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            diag = None
    if diag and diag.get("usable_rate", 1.0) < 0.5:
        pct = diag["usable_rate"] * 100
        comp = diag.get("youtube_composition", {})
        yt_total = diag.get("youtube_units", 0) or 1
        no_mention_pct = 100 * comp.get("no_product_mention", 0) / yt_total
        # relevanceLanguage=en + video_is_relevant() (commit b635a17, 2026-07-28)
        # already ship in src/collect/youtube_loader.py -- confirmed 2026-08-01,
        # both not_english and non_latin_script read 0.0% after
        # `python -m src.collect.clean_youtube_cache` purged the 633 legacy
        # records collected before that commit. The language/video-relevance
        # gate is DONE; what is left is `no_product_mention`, the largest
        # single category.
        #
        # THIS STEP USED TO RECOMMEND WIRING UP src/resolve/ ON THAT NUMBER, AND
        # THE NUMBER DOES NOT SUPPORT IT (E4b, 2026-08-02). The recommendation
        # contradicted the sentence above it: resolution replaces the WRONG
        # VIDEO, and this category is dominated by comments on the RIGHT one.
        # `mentions_product()` is a per-COMMENT test, so a perfectly good
        # "battery lasts two days" on exactly the right video counts as
        # no_product_mention. Grouping the same units by their video --
        # src/eval/diagnose_video_relevance.py, offline, zero quota -- splits
        # the category:
        #
        #     2,291 (93.4%)  on a video other comments vouch for -- terse, fine
        #       162  (6.6%)  on a video nothing vouches for
        #
        # and after correcting for video size (a 2-comment video shows zero
        # mentions 31% of the time by chance at p=0.445), only 5 videos / 127
        # units are real evidence of contamination. So the CEILING on product
        # resolution here is ~2% of the YouTube corpus, not ~41%. Still worth
        # doing -- under two-bin f4 an off-topic comment inflates false
        # AGREEMENT, the dangerous direction -- but it is a bounded win, not the
        # project's biggest lever, and it should be scheduled as one.
        steps.append((f"Improve YouTube usable rate ({pct:.0f}% of units usable)",
                      f"language + video-relevance gate already shipped and the cache "
                      f"is clean (0% non-English); the remaining "
                      f"{no_mention_pct:.0f}% 'no_product_mention' is 93% terse comments "
                      "on the RIGHT video -- real contamination is ~2% (5 videos, 127 "
                      "units). Run src/eval/diagnose_video_relevance.py before "
                      "spending days on src/resolve/",
                      "small -- the ceiling is ~2%, not 41%",
                      "off-topic comments inflate false AGREEMENT under two-bin f4, "
                      "which is the dangerous direction -- but 127 units is the "
                      "whole prize, so size the work to match"))

    attempted, total = _youtube_remaining()
    if total and attempted < total:
        days = -(-(total - attempted) // 90)  # ~90 products/day at 10k quota
        steps.append((f"Resume YouTube collection ({attempted}/{total} products done)",
                      "python -m src.collect.youtube_loader",
                      f"~{days} day(s), quota-bound",
                      f"raises the {corpus.get('f4_eligible', 0)} f4-eligible products; "
                      "Reddit is deferred (external policy change, see NEXT_STEPS.md)"))

    steps.append(("Download Salminen + Ott",
                  "see registry URLs", "20 min", "unblocks the fake detector"))
    steps.append(("Train the fake detector",
                  "src/intelligence/fake_detect.py", "8-12 h",
                  "replaces the placeholder phi"))
    steps.append(("Annotate 60 products for E5",
                  "manual, 3 annotators", "25-30 h",
                  "the irreducible one -- start early, it is the long pole"))

    for i, (what, how, cost, why) in enumerate(steps, 1):
        print(f"  {i}. {what}")
        print(f"       run   {how}")
        print(f"       cost  {cost}")
        print(f"       why   {why}")
        print()


def main() -> None:
    print()
    print("TRUTHIFIED AI - PROJECT AUDIT")
    missing = audit_datasets()
    corpus = audit_corpus()
    audit_components()
    audit_next_steps(missing, corpus)
    _rule("5. ANNOTATION: WHAT IS ACTUALLY NEEDED")
    print(ANNOTATION_PLAN)


if __name__ == "__main__":
    main()
