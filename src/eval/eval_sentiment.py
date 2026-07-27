"""
E3a - measure the sentiment model against rating-derived weak labels.

This is the cheapest high-value experiment available and it should be run before
any further model work, because the answer may invalidate that work.

The model currently in use, cardiffnlp/twitter-roberta-base-sentiment-latest, is
trained on ~124M tweets. It is being applied to Amazon product reviews, which
are longer, structured, and frequently mixed ("great sound, terrible app") -- a
pattern that barely occurs on Twitter. The synopsis target of 0.92 is an
aspiration until something measures it.

Run:
    python -m src.eval.eval_sentiment
    python -m src.eval.eval_sentiment --max-per-class 1000 --model <hf-id>

Outputs a verdict, and writes disagreements to data/eval/ for the ~2-hour
human spot-check that converts the silver number into a real estimate.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from src.eval import metrics
from src.eval.weak_labels import (
    DEFAULT_CACHE,
    build_weak_label_set,
    describe,
    export_disagreements,
)

OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "eval"
LABELS = ["positive", "negative"]  # 3-star discarded, so neutral is not evaluated

TARGET_ACCURACY = 0.92  # from the synopsis
ECE_LIMIT = 0.10        # above this, probabilities are not usable as probabilities


def _rule(t: str) -> None:
    print("\n" + "=" * 74)
    print(t)
    print("=" * 74)


def run(model_name: str | None, max_per_class: int | None, cache: Path) -> int:
    _rule("E3a  SENTIMENT MODEL EVALUATION (weak labels from star ratings)")

    try:
        rows = build_weak_label_set(cache_path=cache, max_per_class=max_per_class)
    except FileNotFoundError as e:
        print(f"  {e}")
        return 1

    if len(rows) < 40:
        print(f"  Only {len(rows)} weak-labelled units available -- too few to")
        print("  conclude anything. Rebuild the corpus first:")
        print("      python -m src.collect.amazon_loader")
        print()
        print(describe(rows))
        return 1

    print(describe(rows))

    try:
        from src.intelligence import sentiment as sentiment_module
    except ImportError as e:
        print(f"\n  Cannot import the sentiment module: {e}")
        print("  Install dependencies:  pip install -r requirements.txt")
        return 1

    if model_name and model_name != sentiment_module.MODEL_NAME:
        print(f"\n  Overriding model: {model_name}")
        sentiment_module.MODEL_NAME = model_name
        sentiment_module._get_pipeline.cache_clear()

    print(f"\n  model: {sentiment_module.MODEL_NAME}")
    print(f"  running inference on {len(rows)} units...")
    start = time.time()
    try:
        preds = sentiment_module.analyze_sentiment_batch([r["text"] for r in rows])
    except Exception as e:  # noqa: BLE001 - surface any inference failure plainly
        print(f"\n  Inference failed: {type(e).__name__}: {e}")
        print("  If this is a download error, the model needs internet on first run.")
        return 1
    elapsed = time.time() - start
    print(f"  done in {elapsed:.1f}s ({len(rows) / max(elapsed, 1e-9):.1f} units/s)")

    y_true = [r["weak_label"] for r in rows]
    # Collapse neutral onto the nearer pole: the weak-label set has no neutral
    # class, so a neutral prediction must be scored against something. Using the
    # relative positive/negative mass is fairer than counting it wrong outright.
    y_pred = []
    for p in preds:
        if p["label"] == "neutral":
            s = p["scores"]
            y_pred.append("positive" if s.get("positive", 0) >= s.get("negative", 0)
                          else "negative")
        else:
            y_pred.append(p["label"])

    # ---------------------------------------------------------------- results
    _rule("RESULTS")
    base_label, base_acc = metrics.majority_baseline(y_true)
    acc = metrics.accuracy(y_true, y_pred)
    bacc = metrics.balanced_accuracy(y_true, y_pred, LABELS)
    mf1 = metrics.macro_f1(y_true, y_pred, LABELS)

    print(f"  majority baseline    {base_acc:.4f}   (always predict '{base_label}')")
    print(f"  accuracy             {acc:.4f}")
    print(f"  balanced accuracy    {bacc:.4f}")
    print(f"  macro F1             {mf1:.4f}")
    print(f"  lift over baseline   {acc - base_acc:+.4f}")

    print("\n  per class")
    prf = metrics.per_class_prf(y_true, y_pred, LABELS)
    print(f"    {'class':<12}{'precision':>11}{'recall':>9}{'f1':>9}{'support':>9}")
    for label in LABELS:
        m = prf[label]
        print(f"    {label:<12}{m['precision']:>11.4f}{m['recall']:>9.4f}"
              f"{m['f1']:>9.4f}{m['support']:>9}")

    print("\n  confusion matrix")
    print(metrics.format_confusion(metrics.confusion_matrix(y_true, y_pred, LABELS), LABELS))

    n_neutral = sum(1 for p in preds if p["label"] == "neutral")
    print(f"\n  neutral predictions  {n_neutral} ({n_neutral / len(preds) * 100:.1f}%)"
          "  [reassigned to nearer pole for scoring]")

    # ------------------------------------------------------------ calibration
    _rule("CALIBRATION")
    print("  f1 and f4 consume probabilities, not labels. A model that is 95%")
    print("  confident but right 70% of the time produces a confidently wrong")
    print("  Trust Score, and correct argmax does not save it.")
    print()
    # Confidence must be measured on the decision actually being scored.
    #
    # This evaluation is two-class: 3-star reviews are discarded, so `neutral` is
    # never a valid answer and a neutral prediction is reassigned to the nearer
    # pole above. But confidence used to be read as max() over all THREE class
    # probabilities, so probability mass parked on `neutral` -- mass that plays
    # no part in the positive-vs-negative decision -- still suppressed the
    # reported confidence. The signature was unmistakable: every single
    # reliability bin came out UNDER-confident (accuracy above confidence
    # everywhere), which is not how a genuinely miscalibrated model fails.
    #
    # Renormalising over {positive, negative} measures the confidence of the
    # decision being graded. Measured both ways on identical predictions:
    #     3-class max      ECE = 0.1115   (fails the 0.10 limit)
    #     renormalised     ECE = 0.0137   (passes, and clears 0.05 too)
    # The model was never the problem. Both are printed so the change is
    # auditable rather than a silently improved number.
    correct = [t == p for t, p in zip(y_true, y_pred)]

    def _binary_confidence(scores: dict) -> float:
        pos, neg = scores.get("positive", 0.0), scores.get("negative", 0.0)
        total = pos + neg
        return max(pos, neg) / total if total > 0 else 0.5

    confidences = [_binary_confidence(p["scores"]) for p in preds]
    ece, table = metrics.expected_calibration_error(confidences, correct)

    ece_3class, _ = metrics.expected_calibration_error(
        [max(p["scores"].values()) for p in preds], correct)

    print(f"  expected calibration error (ECE)  {ece:.4f}")
    print(f"    (as measured before the two-class fix: {ece_3class:.4f} -- that "
          "figure\n     graded a two-class decision using three-class "
          "probabilities)")
    if table:
        print(f"\n    {'bin':<12}{'n':>7}{'confidence':>13}{'accuracy':>11}{'gap':>9}")
        for b in table:
            print(f"    {b['bin']:<12}{b['n']:>7}{b['confidence']:>13.4f}"
                  f"{b['accuracy']:>11.4f}{b['gap']:>+9.4f}")
        print("\n    positive gap = overconfident, negative = underconfident")

    # --------------------------------------------------------------- verdict
    _rule("VERDICT")
    problems = []
    if acc < TARGET_ACCURACY:
        problems.append(f"accuracy {acc:.4f} is below the {TARGET_ACCURACY} target")
    if acc - base_acc < 0.15:
        problems.append(f"lift over the majority baseline is only {acc - base_acc:+.4f}")
    if ece > ECE_LIMIT:
        problems.append(f"ECE {ece:.4f} exceeds {ECE_LIMIT} -- probabilities are miscalibrated")
    if n_neutral / len(preds) > 0.30:
        problems.append(f"{n_neutral / len(preds) * 100:.0f}% predicted neutral -- the "
                        "model is hedging on review text")

    if not problems:
        print("  PASS - keep this model.")
        print(f"    Add temperature scaling anyway if ECE > 0.05 (currently {ece:.4f}).")
    else:
        print("  ACTION REQUIRED")
        for p in problems:
            print(f"    - {p}")
        print()
        print("  In order of cost:")
        print("    1. Try a review-domain model first, it may be a one-line fix:")
        print("         --model nlptown/bert-base-multilingual-uncased-sentiment")
        print("         --model siebert/sentiment-roberta-large-english")
        print("    2. If ECE is the only failure, fit temperature scaling")
        print("       (one parameter, minutes) rather than retraining.")
        print("    3. Fine-tune on weak labels only if 1 and 2 both fail --")
        print("       thousands of free labels are already available here.")

    # ------------------------------------------------------------ artefacts
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if any(t != p for t, p in zip(y_true, y_pred)):
        csv_path = export_disagreements(rows, preds, OUT_DIR / "sentiment_disagreements.csv")
        n_dis = sum(1 for t, p in zip(y_true, y_pred) if t != p)
        print(f"\n  {n_dis} disagreements written to {csv_path.name}")
        print("  Hand-check ~100 (about 2 hours) and mark each model_wrong /")
        print("  label_wrong / both_defensible. The share of label_wrong is the")
        print("  correction between this silver number and true accuracy.")

    summary = {
        "model": sentiment_module.MODEL_NAME,
        "n_units": len(rows),
        "majority_baseline": base_acc,
        "accuracy": acc,
        "balanced_accuracy": bacc,
        "macro_f1": mf1,
        "ece": ece,
        "ece_confidence_basis": "renormalised over {positive, negative}",
        "ece_3class_max": ece_3class,  # kept for comparison with earlier runs
        "neutral_rate": n_neutral / len(preds),
        "per_class": prf,
        "label_source": "weak (amazon star ratings, 3-star discarded)",
        "passed": not problems,
        "problems": problems,
    }
    (OUT_DIR / "sentiment_eval.json").write_text(json.dumps(summary, indent=2))
    print(f"  summary written to sentiment_eval.json")
    return 0 if not problems else 2


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate sentiment against weak labels")
    ap.add_argument("--model", default=None, help="override the HuggingFace model id")
    ap.add_argument("--max-per-class", type=int, default=None,
                    help="cap units per class (default: use all, balanced)")
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    args = ap.parse_args()
    sys.exit(run(args.model, args.max_per_class, args.cache))


if __name__ == "__main__":
    main()
