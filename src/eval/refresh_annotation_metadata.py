"""
Refresh n_units/sources on the EXISTING 60-product E5 sheets after new
evidence is collected -- without re-running selection.

WHY THIS IS A SEPARATE SCRIPT FROM build_annotation_set.py
    That script's select() re-picks 60 products from CURRENT corpus profiles.
    Re-running it after collecting Reddit for these exact 60 products would be
    wrong here: several of them just moved n_sources 1 -> 2/3, which changes
    assign_stratum()'s bucket for them (a product that gained a second real
    source can flip from "thin" to "contradictory"), so a re-select could swap
    in a DIFFERENT 60 products entirely -- discarding the calibration example
    already written against product 15's specific identity
    (CALIBRATION_EXAMPLES.md) and the handout materials already prepared.

    Nobody has rated anything yet (every rating cell is still blank), so the
    PRODUCT LIST is not sacred for that reason -- but reshuffling it now would
    silently invalidate work already done to prepare THIS set for handoff, for
    no benefit: the fix needed is "show annotators the sources that actually
    exist", not "pick different products".

    So: same 60 IDs, same stratum labels (they describe why each product was
    ORIGINALLY chosen, which re-fetching evidence does not change), only the
    n_units/sources display columns are recomputed from the current corpus.

Run:
    python -m src.eval.refresh_annotation_metadata
"""

from __future__ import annotations

import csv
import shutil
from pathlib import Path
from typing import Optional

from src.eval.build_annotation_set import load_corpus, load_titles, profile

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
ANNOTATION_DIR = DATA_DIR / "annotation"
SEND_DIR = ANNOTATION_DIR / "_SEND_TO_ANNOTATORS"
SHEETS = ("annotation_a.csv", "annotation_b.csv", "annotation_c.csv")


def refresh(sheets: tuple = SHEETS) -> list[dict]:
    corpus = load_corpus()
    titles = load_titles()
    updated_rows: list[dict] = []

    for name in sheets:
        path = ANNOTATION_DIR / name
        if not path.exists():
            print(f"  [!] {name} not found, skipping")
            continue
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        out_rows = []
        for r in rows:
            pid = r["product_id"]
            units = corpus.get(pid, [])
            p = profile(pid, units)
            before = r["sources"]
            r["n_units"] = str(p["n_units"])
            r["sources"] = ",".join(f"{k}:{v}" for k, v in sorted(p["sources"].items()))
            r["title"] = (titles.get(pid, "") or r.get("title", ""))[:90]
            if r["sources"] != before:
                updated_rows.append({"product_id": pid, "before": before,
                                     "after": r["sources"]})
            out_rows.append(r)

        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["product_id", "title", "n_units",
                                              "sources", "trust_rating_1_7",
                                              "justification", "notes"])
            w.writeheader()
            w.writerows(out_rows)
        print(f"  refreshed {name}")

    return updated_rows


def rebuild_packets() -> None:
    """
    Calls build_annotation_packets.main() itself rather than reimplementing
    its body -- main() takes no argv parameter, so it is invoked through a
    controlled sys.argv instead of copy-pasting the packet-building logic,
    which already drifted once (missed the MIN_WORDS filter on the first
    draft of this function) and would drift again silently on any future
    change to that module.
    """
    import sys

    from src.eval.build_annotation_packets import main as build_packets

    old_argv = sys.argv
    sys.argv = ["build_annotation_packets"]
    try:
        build_packets()
    finally:
        sys.argv = old_argv


def sync_send_folder() -> None:
    """Overwrite the copies annotators receive, so the folder handed out
    matches what was just refreshed -- a stale copy sitting there is worse
    than no copy, since it looks current."""
    if not SEND_DIR.exists():
        print(f"  [!] {SEND_DIR} not found -- run the original copy step first")
        return
    mapping = {
        "annotation_a.csv": "person1_ONLY_annotation_a.csv",
        "annotation_b.csv": "person2_ONLY_annotation_b.csv",
        "annotation_c.csv": "person3_ONLY_annotation_c.csv",
    }
    for src_name, dst_name in mapping.items():
        src = ANNOTATION_DIR / src_name
        if src.exists():
            shutil.copy2(src, SEND_DIR / dst_name)
    give_all = SEND_DIR / "give_to_everyone"
    give_all.mkdir(exist_ok=True)
    packets = ANNOTATION_DIR / "evidence_packets.html"
    if packets.exists():
        shutil.copy2(packets, give_all / "evidence_packets.html")
    print(f"  synced {SEND_DIR}")


def main(argv: Optional[list[str]] = None) -> int:
    print("=" * 66)
    print("REFRESHING E5 SHEETS FOR THE EXISTING 60-PRODUCT SET")
    print("=" * 66)
    changed = refresh()
    print(f"\n  {len(changed)} product(s) gained/lost a source since the sheets "
          f"were last built:")
    for c in changed[:20]:
        print(f"    {c['product_id']:<24} {c['before']:<28} -> {c['after']}")
    if len(changed) > 20:
        print(f"    ... and {len(changed) - 20} more")

    print("\n  rebuilding evidence_packets.html from the (unchanged) product list...")
    rebuild_packets()

    print("\n  syncing _SEND_TO_ANNOTATORS/...")
    sync_send_folder()

    print("\nDone. Product list unchanged; sources/evidence now current.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
