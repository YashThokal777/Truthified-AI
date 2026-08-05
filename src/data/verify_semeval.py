"""
Is the SemEval-2014 Task 4 data we obtained actually the SemEval-2014 data?

WHY THIS EXISTS
    The official splits sit on META-SHARE behind a registration gate, so the
    tempting shortcut is a re-host (Kaggle, GitHub). The project's standing rule
    is not "never use a mirror" -- it is that a mirror must be CHECKED, because a
    re-host can be wrong in ways that look completely fine:

      1. TRIAL SETS SOLD AS TRAINING DATA. Only laptops-trial.xml and
         restaurants-trial.xml were ever freely downloadable, and they are ~100
         sentences against the train set's ~3,000 per domain. They are therefore
         exactly what gets mirrored. Training on them silently produces a model
         that looks trained.
      2. LOST CHARACTER OFFSETS. Aspect terms carry `from`/`to` positions.
         Conversions to CSV routinely drop them, which removes aspect-TERM
         extraction while leaving aspect-CATEGORY polarity working -- so the
         damage is invisible until late.
      3. TEST WITHOUT GOLD. The competition released the test set unlabelled
         first and gold annotations later. Some mirrors carry the earlier file.

    Verification is also the stronger claim for the report. "We verified the
    files against the published corpus statistics" beats "we downloaded them
    from the official host", because the first is checkable by a reader and the
    second is a request for trust.

WHAT THIS DOES NOT DO
    It does not authenticate the licence. SemEval-2014 Task 4 is CC BY-NC-SA
    3.0 whatever a mirror's page claims, and the citation is Pontiki et al.
    (2014) regardless of where the bytes came from. A mirror asserting CC0 is
    evidence about the uploader's care, not a licence you may rely on.

Run:  python -m src.data.verify_semeval
      python -m src.data.verify_semeval --dir path/to/files
"""

from __future__ import annotations

import argparse
import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
SEMEVAL_DIR = DATA_DIR / "semeval2014"

VALID_POLARITIES = {"positive", "negative", "neutral", "conflict"}

# Published scale of the task, per Pontiki et al. (2014). Deliberately stored as
# RANGES rather than exact counts: the point is to separate a ~3,000-sentence
# training file from a ~100-sentence trial file, which is a 30x difference, not
# to fail the check over an off-by-a-few in one distribution of the XML.
EXPECTED = {
    "train": (2_500, 3_500),   # per domain
    "test": (600, 1_000),      # per domain
}
TRIAL_CEILING = 500            # anything at or below this is a trial set


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_xml(path: Path) -> dict:
    """Structural summary of one SemEval ABSA XML file."""
    root = ET.parse(path).getroot()
    sentences = root.findall(".//sentence")
    terms = with_offsets = 0
    categories = 0
    polarities: dict[str, int] = {}
    unlabelled = 0

    for s in sentences:
        for at in s.findall(".//aspectTerm"):
            terms += 1
            if at.get("from") is not None and at.get("to") is not None:
                with_offsets += 1
            p = at.get("polarity")
            if p is None:
                unlabelled += 1
            else:
                polarities[p] = polarities.get(p, 0) + 1
        for ac in s.findall(".//aspectCategory"):
            categories += 1
            p = ac.get("polarity")
            if p is None:
                unlabelled += 1
            else:
                polarities[p] = polarities.get(p, 0) + 1

    return {
        "file": path.name,
        "sentences": len(sentences),
        "aspect_terms": terms,
        "terms_with_offsets": with_offsets,
        "aspect_categories": categories,
        "polarities": polarities,
        "unlabelled_annotations": unlabelled,
        "sha256": sha256(path)[:16],
    }


def classify(summary: dict) -> tuple[str, list[str]]:
    """
    (verdict, problems) for one parsed file.

    GRADED, NOT BINARY. The first version of this returned one pass/fail for the
    whole directory, and on the real Kaggle mirror that was actively misleading:
    it printed DO NOT USE over a training set that is genuine and complete,
    because the *test* files lacked gold labels. Those are different facts with
    different consequences -- one blocks training, the other blocks only
    comparison against published baselines -- and collapsing them is the same
    error as pooling two populations under one label.

    SemEval-2014's competition release is structured in two phases, and both
    look "wrong" to a naive check while being exactly correct:
        Phase A  aspect-term EXTRACTION -- input has sentences and NO terms,
                 because finding them is the task.
        Phase B  polarity CLASSIFICATION -- input has terms WITHOUT polarity,
                 because predicting it is the task.
    So an unannotated PhaseA file is not damaged; it is the input. Only the
    separately released gold annotations carry the labels.
    """
    problems: list[str] = []
    n = summary["sentences"]
    name = summary["file"].lower()

    if n == 0:
        return "EMPTY", ["no <sentence> elements -- not a SemEval ABSA XML"]

    is_phase_a = "phasea" in name.replace("_", "").replace("-", "")
    is_phase_b = "phaseb" in name.replace("_", "").replace("-", "")

    if n <= TRIAL_CEILING:
        problems.append(
            f"only {n} sentences -- TRIAL set, not train or test. Harmless to "
            f"have; do not train on it.")
        verdict = "TRIAL"
    elif EXPECTED["train"][0] <= n <= EXPECTED["train"][1]:
        verdict = "TRAIN"
    elif EXPECTED["test"][0] <= n <= EXPECTED["test"][1]:
        verdict = "TEST-PHASE-A" if is_phase_a else (
            "TEST-PHASE-B" if is_phase_b else "TEST")
    else:
        verdict = "UNEXPECTED-SIZE"
        problems.append(f"{n} sentences matches neither the train (~3,000/domain) "
                        f"nor test (~800/domain) scale")

    if summary["aspect_terms"] and summary["terms_with_offsets"] == 0:
        problems.append(
            "aspect terms carry NO from/to offsets -- aspect-TERM extraction is "
            "impossible with this file, though category polarity would still "
            "appear to work. This is the failure that stays invisible longest.")
    elif summary["aspect_terms"]:
        missing = summary["aspect_terms"] - summary["terms_with_offsets"]
        if missing:
            problems.append(f"{missing} of {summary['aspect_terms']} aspect terms "
                            f"are missing from/to offsets")

    if summary["unlabelled_annotations"]:
        if is_phase_b:
            problems.append(
                f"{summary['unlabelled_annotations']} annotations without polarity "
                f"-- EXPECTED for a Phase B input file (predicting polarity is the "
                f"task). This is NOT the gold release, so it cannot be used to "
                f"score anything.")
        elif verdict == "TRAIN":
            problems.append(
                f"{summary['unlabelled_annotations']} TRAINING annotations have no "
                f"polarity -- training data must be labelled. This file is not "
                f"usable.")
        else:
            problems.append(
                f"{summary['unlabelled_annotations']} annotations have no polarity "
                f"-- unlabelled release, not the gold one.")

    if is_phase_a and summary["aspect_terms"] == 0:
        problems.append(
            "no annotations -- EXPECTED for a Phase A input file (extracting the "
            "terms is the task). Useful only as model input, never as an answer key.")
    elif summary["aspect_terms"] == 0 and summary["aspect_categories"] == 0:
        problems.append("no aspectTerm and no aspectCategory annotations at all")

    bad = set(summary["polarities"]) - VALID_POLARITIES
    if bad:
        problems.append(f"unexpected polarity labels: {sorted(bad)}")

    return verdict, problems


def verify(directory: Optional[Path] = None) -> dict:
    directory = directory or SEMEVAL_DIR
    if not directory.exists():
        return {"ok": False, "reason": f"{directory} does not exist", "files": []}

    xmls = sorted(p for p in directory.rglob("*.xml"))
    if not xmls:
        others = sorted(p.name for p in directory.rglob("*") if p.is_file())[:10]
        return {"ok": False,
                "reason": f"no .xml files under {directory}. Found: {others}",
                "files": []}

    results = []
    for p in xmls:
        try:
            s = parse_xml(p)
        except ET.ParseError as e:
            results.append({"file": p.name, "verdict": "UNPARSEABLE",
                            "problems": [f"XML parse error: {e}"]})
            continue
        v, probs = classify(s)
        results.append({**s, "verdict": v, "problems": probs})

    # A usable TRAIN file is labelled, offset-bearing, and train-sized. That is
    # the question "can we build ABSA at all"; whether the official test gold is
    # present is the separate question "can we quote a comparable benchmark".
    trains = [r for r in results if r["verdict"] == "TRAIN"
              and not r.get("unlabelled_annotations")
              and r.get("aspect_terms", 0) > 0
              and r.get("terms_with_offsets", 0) == r.get("aspect_terms", 0)]
    domains = {("laptop" if "laptop" in r["file"].lower() else "restaurant")
               for r in trains}
    gold_test = [r for r in results
                 if r["verdict"].startswith("TEST")
                 and r.get("aspect_terms", 0) > 0
                 and not r.get("unlabelled_annotations")]

    # Two releases of the restaurant training set exist (v1 and v2, three
    # sentences apart). Training on both would double-count almost everything.
    dupes = []
    for dom in ("laptop", "restaurant"):
        same = [r["file"] for r in trains if dom in r["file"].lower()]
        if len(same) > 1:
            dupes.append((dom, same))

    return {"trainable": bool(trains) and len(domains) > 0,
            "usable_train_files": [r["file"] for r in trains],
            "train_domains": sorted(domains),
            "has_gold_test": bool(gold_test),
            "gold_test_files": [r["file"] for r in gold_test],
            "duplicate_train_releases": dupes,
            "files": results, "dir": str(directory)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=None,
                    help="where the unpacked files are (default data/semeval2014)")
    args = ap.parse_args()

    r = verify(args.dir)
    print("=" * 70)
    print("SemEval-2014 Task 4 -- verification")
    print("=" * 70)
    if not r["files"]:
        print(f"\n  FAIL: {r['reason']}")
        print("\n  Expected .xml files unpacked into data/semeval2014/.")
        print("  A CSV-only mirror is a red flag on its own: the conversion is")
        print("  where from/to offsets get dropped.")
        return 1

    for f in r["files"]:
        print(f"\n  {f['file']}   [{f['verdict']}]   sha256:{f.get('sha256','?')}")
        if "sentences" in f:
            print(f"    sentences {f['sentences']:,}   aspect terms "
                  f"{f['aspect_terms']:,} ({f['terms_with_offsets']:,} with offsets)"
                  f"   categories {f['aspect_categories']:,}")
            if f["polarities"]:
                print(f"    polarities {f['polarities']}")
        for p in f["problems"]:
            print(f"    !! {p}")

    print("\n" + "-" * 70)
    print(f"  TRAINABLE: {r['trainable']}   domains {r['train_domains']}")
    for f in r["usable_train_files"]:
        print(f"    usable train file  {f}")
    print(f"  OFFICIAL TEST GOLD: {r['has_gold_test']}")

    for dom, files in r["duplicate_train_releases"]:
        print(f"\n  !! TWO {dom} training releases present: {files}")
        print("     Pick ONE. v2 is the corrected release; they differ by a")
        print("     handful of sentences, so using both silently double-counts")
        print("     nearly the whole corpus.")

    if r["trainable"] and not r["has_gold_test"]:
        print("\n  VERDICT: TRAIN ON IT, DO NOT BENCHMARK ON IT.")
        print("    The training data is genuine, complete and offset-bearing.")
        print("    What is missing is the official TEST GOLD -- the Phase A/B")
        print("    files here are the competition INPUTS, unlabelled by design.")
        print("    So: hold out a split from train for an honest internal")
        print("    accuracy, and do not quote a number as comparable to the")
        print("    published SemEval baselines, because it is not the same test")
        print("    set. For that, fetch only the 'Test Data - Gold Annotations'")
        print("    record from META-SHARE -- one record, not two.")
    elif r["trainable"]:
        print("\n  VERDICT: USABLE, including official benchmarking.")
    else:
        print("\n  VERDICT: NOT TRAINABLE.")
        print("    Trial sets and CSV conversions are the usual causes. Do not")
        print("    train on it: the resulting model looks trained either way.")

    print("\n  Licence is CC BY-NC-SA 3.0 and the citation is Pontiki et al.")
    print("  (2014) regardless of where the bytes came from.")
    return 0 if r["trainable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
