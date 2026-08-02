"""
Import an already-fetched Apify dataset dump into the normalised cache.

WHY THIS EXISTS
    `reddit_apify.py` starts runs and downloads results itself, which needs
    outbound network access to api.apify.com. Where that is unavailable (a
    sandbox with an allowlist, an air-gapped grader's machine, a run driven
    from an MCP client that hands you the JSON rather than a token), this
    module takes the dataset JSON you already have and puts it through exactly
    the same `normalise()` path -- so a dump imported this way is byte-identical
    in schema to one collected directly, and the analyser cannot tell them apart.

    It is also how the committed pilot sample was produced, which matters: the
    sample is real scraped data, not a fixture someone typed.

USAGE
    python -m src.collect.reddit_apify_import dump.json --term "Nothing Phone"
    python -m src.collect.reddit_apify_import dump.json --auto   # infer per record

`--auto` uses `term_for()` against the full term list. That is a heuristic and
it will misfile records whose text does not name the product -- acceptable for a
mixed dump, but pass `--term` whenever the dump came from a single search.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from src.collect.reddit_apify import RAW_CACHE, normalise, term_for, write_provenance
from src.collect.reddit_terms import PRODUCT_TERMS


def load_dump(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        # Apify sometimes wraps items; accept either shape.
        data = data.get("items", [])
    if not isinstance(data, list):
        raise ValueError(f"{path} is not a JSON array of dataset items")
    return data


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Import an Apify dataset dump")
    ap.add_argument("dump", type=Path)
    ap.add_argument("--term", help="search term all records belong to")
    ap.add_argument("--auto", action="store_true",
                    help="infer the term per record from the full term list")
    ap.add_argument("--out", type=Path, default=RAW_CACHE)
    ap.add_argument("--truncate", action="store_true",
                    help="overwrite the cache instead of appending")
    args = ap.parse_args(argv)

    if not args.term and not args.auto:
        print("Pass --term or --auto.", file=sys.stderr)
        return 2

    try:
        items = load_dump(args.dump)
    except (OSError, ValueError, json.JSONDecodeError) as e:
        print(f"Could not read dump: {e}", file=sys.stderr)
        return 1

    all_terms = [t for t, _, _ in PRODUCT_TERMS]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_provenance()

    kept = skipped = unattributed = 0
    mode = "w" if args.truncate else "a"
    with args.out.open(mode, encoding="utf-8") as sink:
        for raw in items:
            term = args.term or term_for(raw, all_terms)
            if term is None:
                # No term's words appear anywhere in the record. Guessing here
                # is how Roborock comments ended up filed under AirPods Max;
                # dropping is the honest outcome and the count is reported.
                unattributed += 1
                continue
            rec = normalise(raw, term)
            if rec is None:
                skipped += 1
                continue
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1

    print(f"Imported {kept} records -> {args.out}")
    print(f"  {skipped} filtered (noise, deleted, or unusable)")
    if unattributed:
        print(f"  {unattributed} dropped: no search term matched their text.")
        print("  Re-run with --term if you know which search produced this dump.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
