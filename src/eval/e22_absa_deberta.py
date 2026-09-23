"""
E22 -- does a dedicated aspect-conditioned ABSA model (DeBERTa-v3, yangheng
absa-v1.1) beat the clause-level baseline on the OFFICIAL SemEval-2014 test set?

WHY THE OFFICIAL TEST SET, NOT absa_model.py's HELD-OUT SPLIT
    absa_model.py's 435-clause held-out split is carved from SemEval-2014
    TRAIN. The DeBERTa model's card says it was trained on SemEval-2014 (test
    sets excluded), so it has seen those sentences -- scoring it there would be
    leakage. That number is still computed below, but labelled contaminated and
    never used for the verdict.

    The official laptop test gold (Laptops_Test_Gold.xml.seg, PyABSA's
    ABSADatasets v2.0, conflict already removed) is clean
    for all three models: none of them trained on it. It is also the set
    published SemEval results are reported on, so these numbers ARE comparable
    to the literature, unlike absa.py's earlier ones.

MODELS (same examples, same 3 classes, same order)
    baseline   -- document-sentiment RoBERTa on absa.clause_for's regex clause
    finetuned  -- absa_model.py's RoBERTa continued on laptop train clauses
    deberta    -- (sentence, aspect) pair, no clause cutting

VERDICT RULE (the project's E6 rule, stated before running)
    "deberta beats baseline" only if deberta's accuracy is higher on laptop
    test AND the paired exact sign test over disagreements gives p < 0.05.
    Headline metric: accuracy + macro-F1 overall; mixed-polarity reported as
    the hard case.

RUN
    python -m src.eval.e22_absa_deberta
Writes data/eval/e22_absa_deberta.json.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from sklearn.metrics import f1_score

from src.intelligence.absa import SCORABLE, SEMEVAL_DIR, clause_for
from src.intelligence.absa_model import paired_significance

OUT = Path(__file__).resolve().parents[2] / "data" / "eval" / "e22_absa_deberta.json"
TEST_FILES = {
    "laptops": SEMEVAL_DIR / "Laptops_Test_Gold.xml.seg",
}
PHASE_B = {
    "laptops": SEMEVAL_DIR / "Laptops_Test_Data_phaseB.xml",
}


def load_seg(path: Path) -> list[dict]:
    """APC .seg format: line triples (sentence with $T$, aspect, polarity)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    out = []
    for i in range(0, len(lines) - 2, 3):
        masked, term, pol = lines[i].strip(), lines[i + 1].strip(), lines[i + 2].strip().lower()
        if "$T$" not in masked or pol not in SCORABLE:
            continue
        start = masked.index("$T$")
        text = masked.replace("$T$", term, 1)
        out.append({"text": text, "term": term, "polarity": pol,
                    "start": start, "end": start + len(term)})
    return out


def provenance_overlap(examples: list[dict], phase_b: Path) -> float | None:
    """Share of gold sentences found in the official (unlabelled) Phase B test
    inputs we already had -- evidence the downloaded gold IS the official test
    set, not a re-split of train."""
    if not phase_b.exists():
        return None
    import xml.etree.ElementTree as ET

    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())  # noqa: E731
    official = {norm(s.findtext("text") or "") for s in ET.parse(phase_b).getroot().iter("sentence")}
    sents = {norm(e["text"]) for e in examples}
    return sum(s in official for s in sents) / len(sents)


def mixed_mask(examples: list[dict]) -> list[bool]:
    """Same definition as absa_model.split_mixed_polarity: a sentence with 2+
    aspect terms whose polarities are not all the same."""
    by_sent: dict[str, set] = {}
    count: dict[str, int] = {}
    for e in examples:
        by_sent.setdefault(e["text"], set()).add(e["polarity"])
        count[e["text"]] = count.get(e["text"], 0) + 1
    return [count[e["text"]] >= 2 and len(by_sent[e["text"]]) >= 2 for e in examples]


def predict(model_name: str, examples: list[dict], analysers: dict) -> list[str]:
    analyse = analysers[model_name]
    if getattr(analyse, "pairwise", False):
        results = analyse([(e["text"], e["term"]) for e in examples])
    else:
        results = analyse([clause_for(e["text"], e["start"], e["end"]) for e in examples])
    return [max(SCORABLE, key=lambda k: (r.get("scores") or r).get(k, 0.0)) for r in results]


def score(preds: list[str], examples: list[dict], mask: list[bool] | None = None) -> dict:
    idx = [i for i in range(len(examples)) if mask is None or mask[i]]
    true = [examples[i]["polarity"] for i in idx]
    pred = [preds[i] for i in idx]
    is_correct = [p == t for p, t in zip(pred, true)]
    return {
        "n": len(idx),
        "correct": sum(is_correct),
        "accuracy": sum(is_correct) / len(idx) if idx else None,
        "macro_f1": float(f1_score(true, pred, labels=list(SCORABLE), average="macro",
                                   zero_division=0)) if idx else None,
        "is_correct": is_correct,
    }


def build_analysers() -> dict:
    from src.intelligence.absa_deberta import load_deberta, make_pair_analyse
    from src.intelligence.absa_model import _baseline_analyse, load_finetuned, make_analyse

    analysers = {"baseline": _baseline_analyse()}
    ft = load_finetuned()
    if ft is not None:
        analysers["finetuned"] = make_analyse(*ft)
    db = load_deberta()
    if db is None:
        raise SystemExit("DeBERTa weights missing at data/models/deberta_absa -- download first.")
    analysers["deberta"] = make_pair_analyse(*db)
    return analysers


def _strip(r: dict) -> dict:
    return {k: v for k, v in r.items() if k != "is_correct"}


def main() -> int:
    analysers = build_analysers()
    report: dict = {"model": "yangheng/deberta-v3-base-absa-v1.1", "domains": {}}

    for domain, path in TEST_FILES.items():
        examples = load_seg(path)
        mixed = mixed_mask(examples)
        rest = [not m for m in mixed]
        dom = {"n": len(examples), "n_mixed": sum(mixed),
               "provenance_overlap_with_phaseB": provenance_overlap(examples, PHASE_B[domain]),
               "models": {}, "significance": {}}
        results = {}
        for name in analysers:
            preds = predict(name, examples, analysers)
            results[name] = {"overall": score(preds, examples),
                             "mixed": score(preds, examples, mixed),
                             "rest": score(preds, examples, rest)}
            dom["models"][name] = {k: _strip(v) for k, v in results[name].items()}
            r = results[name]
            print(f"[{domain}] {name:9s} overall {r['overall']['accuracy']:.4f} "
                  f"(F1 {r['overall']['macro_f1']:.4f}, {r['overall']['correct']}/{r['overall']['n']})  "
                  f"mixed {r['mixed']['accuracy']:.4f} ({r['mixed']['correct']}/{r['mixed']['n']})  "
                  f"rest {r['rest']['accuracy']:.4f}")
        for other in [m for m in analysers if m != "deberta"]:
            for part in ("overall", "mixed"):
                sig = paired_significance(results[other][part], results["deberta"][part])
                dom["significance"][f"deberta_vs_{other}_{part}"] = sig
                print(f"[{domain}] deberta vs {other} ({part}): deberta won {sig['b_wins']}, "
                      f"{other} won {sig['a_wins']}, p = {sig['p_value']:.2e}")
        report["domains"][domain] = dom

    # Contaminated reference only: absa_model.py's held-out split of TRAIN.
    from src.intelligence.absa import load_semeval
    from src.intelligence.absa_model import _clauses_by_sentence, train_test_split_by_sentence

    _, _, held_sents = train_test_split_by_sentence(_clauses_by_sentence(domains=("laptops",)))
    held = [{"text": e.text, "term": e.term, "polarity": e.polarity, "start": e.start, "end": e.end}
            for e in load_semeval(domains=("laptops",))
            if e.polarity in SCORABLE and e.text in held_sents]
    hm = mixed_mask(held)
    hp = predict("deberta", held, analysers)
    report["contaminated_train_heldout_deberta"] = {
        "note": "SemEval-2014 laptop TRAIN held-out split; the DeBERTa model trained on "
                "SemEval-2014 train, so this is leakage and NOT a result.",
        "overall": _strip(score(hp, held)), "mixed": _strip(score(hp, held, hm))}

    lap = report["domains"]["laptops"]
    sig = lap["significance"]["deberta_vs_baseline_overall"]
    wins = (lap["models"]["deberta"]["overall"]["accuracy"]
            > lap["models"]["baseline"]["overall"]["accuracy"]) and sig["p_value"] < 0.05
    report["verdict"] = {
        "deberta_beats_baseline_on_official_laptop_test": bool(wins),
        "rule": "higher accuracy AND paired exact sign test p < 0.05 (E6 rule)",
    }
    print("VERDICT:", report["verdict"])
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
