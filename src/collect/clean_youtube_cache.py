"""
Retroactively purge YouTube cache records that predate the language gate.

WHY THIS EXISTS
    Commit b635a17 ("YouTube collection quality: language gate and video
    relevance check", 2026-07-28) added `looks_english()` to `is_noise()` in
    `youtube_loader.py`, so every comment collected SINCE that commit is
    already language-filtered at collection time.

    But `youtube_cache.jsonl` had already been accumulating for days before
    that commit landed, and fixing the collector does not retroactively
    re-filter records it already wrote. Measured 2026-08-01: 9.7% of the
    6,545 cached records (633 units) fail TODAY's `is_noise()` check --
    almost exactly the 9.1% "not_english" + 0.5% "non_latin_script" that
    `src/eval/diagnose_f4.py` independently found via its own classifier.
    Same contamination, two different measurements agreeing with each other.

    These are not borderline: `cardiffnlp/twitter-roberta-base-sentiment-latest`
    is an English model, and a Hinglish or French comment fed to it returns a
    confident-looking `neutral` rather than an error. Nothing downstream can
    tell that apart from a genuine "no strong opinion" -- see the `is_noise`
    docstring in `youtube_loader.py`. That is worse than dropping the record.

WHAT THIS SCRIPT DOES NOT DO
    It does not apply the `about_the_video` / `question_only` /
    `no_product_mention` heuristics from `diagnose_f4.py` -- those are
    explicitly framed there as a measurement, not a production filter (they
    need product metadata per-record, which the cache does not carry, and the
    real fix for `no_product_mention` is product resolution, not built yet).
    This script only applies the language gate, which is already production
    logic, already applied to every record written after 2026-07-28, and
    therefore uncontroversial to apply to the records written before it.

RUN
    python -m src.collect.clean_youtube_cache            # apply, in place
    python -m src.collect.clean_youtube_cache --dry-run   # count only
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from src.collect.youtube_loader import YOUTUBE_CACHE, is_noise


def clean(path: Path = YOUTUBE_CACHE, dry_run: bool = False) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist -- nothing to clean.")

    kept: list[str] = []
    dropped = 0
    total = 0
    bad_json = 0

    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            total += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                bad_json += 1
                continue
            if is_noise(rec.get("text", "")):
                dropped += 1
                continue
            kept.append(line)

    if not dry_run:
        path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")

    return {
        "total": total,
        "kept": len(kept),
        "dropped": dropped,
        "bad_json": bad_json,
        "dropped_pct": round(100 * dropped / total, 1) if total else 0.0,
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    ap.add_argument("--dry-run", action="store_true",
                     help="report counts, do not rewrite the cache")
    ap.add_argument("--path", type=Path, default=YOUTUBE_CACHE)
    args = ap.parse_args(argv)

    result = clean(path=args.path, dry_run=args.dry_run)
    verb = "would drop" if args.dry_run else "dropped"
    print(f"{result['total']} records read from {args.path.name}")
    print(f"{verb} {result['dropped']} ({result['dropped_pct']}%) failing today's is_noise() check")
    print(f"{result['kept']} records kept")
    if result["bad_json"]:
        print(f"{result['bad_json']} lines were not valid JSON and were dropped as well")
    if not args.dry_run:
        print(f"\n{args.path} rewritten in place.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
