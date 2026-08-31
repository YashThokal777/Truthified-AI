"""
Duplicate and near-duplicate review clusters -- an unsupervised, label-free
signal for coordinated/fabricated review activity.

WHY THIS EXISTS, AND WHY IT DOES NOT NEED LABELS
    fake_detect.py's phi is a SUPERVISED classifier, and its own docstring
    names the actual blocker: there is no deception-labelled training set for
    THIS corpus, so it had to borrow one (Salminen's GPT-2-generated text,
    Ott's paid human liars on hotel reviews) and the label transfer failed --
    0.93 AUC on the borrowed task, 0.508 (chance) on real human deception.

    This module asks a narrower, label-free question instead: not "does this
    text READ as fake" (which needs a model of what fake reads like, i.e.
    labels), but "did this text, or something almost identical to it, appear
    somewhere else it shouldn't have" -- under a different account, or
    repeated by the same one. That is directly observable in the corpus
    itself. No ground truth to defend, no domain to transfer across -- the
    same reason f3 (Sponsorship Independence) became defensible once it
    stopped guessing at promotional intent and started reading a platform's
    own declared flag instead of inferring one.

WHAT IT DELIBERATELY DOES NOT DO
    It does not run a second "is this AI-written" classifier on an account's
    OTHER reviews. That is the same unlabelled-model blind spot that sank
    phi, imported a second time under a different name -- an off-the-shelf
    AI-text detector has no measured error rate on this corpus either.
    "Does this account write formulaically" is answered by feeding its own
    reviews through the SAME clustering machinery used for everything else,
    not by trusting an unaudited second model.

TWO SIGNALS, ONE PIPELINE
    Exact duplicates (same text_hash) are Jaccard=1.0 near-duplicates, so
    they are not a separate code path -- they fall out of the same
    clustering as a special case, cheaply, because a text_hash group is
    deduplicated to ONE representative before the expensive step runs.

    Near-duplicates are found via MinHash + LSH banding over character
    8-shingles, which is what makes this tractable at corpus scale: comparing
    every pair directly is O(n^2) (~3 billion pairs at 78k units); LSH only
    ever compares units that already share a hashed band, then verifies each
    candidate pair's estimated Jaccard similarity before accepting it. No
    external dependency (datasketch etc. is not installed here) -- this is
    ~150 lines of numpy over the standard universal-hashing construction.

WHY A CLUSTER'S SEVERITY DEPENDS ON HOW MANY ACCOUNTS IT SPANS
    Two or more DISTINCT accounts posting near-identical text is close to
    unambiguous evidence of a coordinated campaign -- a real, independent
    customer does not happen to write someone else's sentences. That is
    scored high. One account repeating itself is scored lower on purpose: a
    real person can have a habitual writing style, and this signal alone
    cannot tell habit from template.

WHAT THIS IS NOT
    Not a replacement for f1, not wired into compute_trust_score, not a
    claim the trust score depends on. It is a standalone corpus-level report:
    evidence that can be shown ("N accounts posted the same review across M
    unrelated products"), not a number folded into the score machinery
    without the same measurement discipline every other factor here got.

RUN IT
    python -m src.intelligence.duplicate_signal --self-test   # synthetic check
    python -m src.intelligence.duplicate_signal               # full corpus
    python -m src.intelligence.duplicate_signal --limit 5000  # a fast subset
"""

from __future__ import annotations

import argparse
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

SHINGLE_K = 8           # character shingle length
NUM_PERM = 64           # MinHash permutations (signature length)
NUM_BANDS = 16          # LSH bands; ROWS_PER_BAND = NUM_PERM // NUM_BANDS = 4
JACCARD_MIN = 0.6       # minimum estimated similarity to confirm a near-dup pair
MIN_TEXT_CHARS = 40     # shorter text ("Good product", "Nice!") clusters by
                         # coincidence, not by copying -- excluded outright
# Below this, a cross-account match is reported as LOW-CONFIDENCE rather than
# hidden. Found on the real corpus, not hypothesised: "Five Stars / Great
# product, fast shipping" genuinely gets typed by unrelated real people --
# MIN_TEXT_CHARS alone does not separate a template from common boilerplate,
# and building a second "is this text generic" classifier would just reopen
# the unlabelled-model problem this whole module exists to avoid. The
# distinction is left visible in the report instead of guessed away.
LOW_CONFIDENCE_CHARS = 70

# Exact markers for known non-review bot text (Reddit AutoModerator-style
# signature blocks, the Fakespot review-analysis bot) found live while
# reviewing this module's own first real run -- these are a genuine corpus
# EVIDENCE that they wrote it, but they are not evidence of FABRICATED
# PRODUCT REVIEWS, and conflating "duplicate text" with "fake review" would
# misreport a data-quality finding as a fraud finding.
BOT_MARKERS = ("AutoModerator", "I am a bot", "Fakespot", "^^This ^^")

SEED = 20260726         # matches this project's fixed-seed convention elsewhere

# Largest prime below 2**32: shingle hashes (crc32) are 32-bit, and keeping
# the (a, b) multipliers below 2**31 keeps every `a * h` product under 2**63,
# safely inside uint64 with no silent wraparound before the modulo below.
_PRIME = 4294967291
_rng = np.random.default_rng(SEED)
_A = _rng.integers(1, 1 << 31, size=NUM_PERM, dtype=np.int64).astype(np.uint64)
_B = _rng.integers(0, 1 << 31, size=NUM_PERM, dtype=np.int64).astype(np.uint64)


@dataclass
class Cluster:
    unit_ids: list[str]
    author_hashes: set[str]
    product_ids: set[str]
    representative_text: str
    max_jaccard: float

    @property
    def n_units(self) -> int:
        return len(self.unit_ids)

    @property
    def n_authors(self) -> int:
        return len(self.author_hashes)

    @property
    def cross_account(self) -> bool:
        return self.n_authors >= 2

    @property
    def low_confidence(self) -> bool:
        """Short common phrasing where independent, honest duplication is
        plausible -- see LOW_CONFIDENCE_CHARS. Reported, not hidden: this
        cluster's text similarity is still real, it just does not clear the
        bar for "near-unambiguous coordination" on its own."""
        return len(_normalise(self.representative_text)) < LOW_CONFIDENCE_CHARS

    @property
    def severity(self) -> float:
        """
        A documented rule, not a trained model -- consistent with the rest of
        this project's refusal to report a number it cannot explain.
        Cross-account near-duplicates are the strong, near-unambiguous
        signal; single-account repetition is capped lower because a habitual
        writer is a real, honest possibility this signal cannot rule out.
        """
        if self.cross_account:
            return round(min(0.98, 0.75 + 0.25 * self.max_jaccard), 3)
        return round(min(0.65, 0.35 + 0.30 * self.max_jaccard), 3)


# --------------------------------------------------------------------- hashing

def _normalise(text: str) -> str:
    return " ".join((text or "").lower().split())


def _shingle_hashes(text: str, k: int = SHINGLE_K) -> np.ndarray:
    norm = _normalise(text)
    if not norm:
        return np.array([], dtype=np.uint64)
    if len(norm) < k:
        shingles = {norm}
    else:
        shingles = {norm[i:i + k] for i in range(len(norm) - k + 1)}
    # crc32 is fast (C-implemented) and 32-bit output is what _PRIME and the
    # (a, b) bound above are sized for. A ~0.01 collision probability across
    # a few hundred thousand distinct shingles is acceptable for an
    # exploratory, evidence-producing signal, not a claim of exactness.
    return np.array([zlib.crc32(s.encode("utf-8")) for s in shingles], dtype=np.uint64)


def _signature(shingle_hashes: np.ndarray) -> np.ndarray:
    if shingle_hashes.size == 0:
        return np.full(NUM_PERM, _PRIME, dtype=np.uint64)
    vals = (_A[:, None] * shingle_hashes[None, :] + _B[:, None]) % _PRIME
    return vals.min(axis=1)


def _estimated_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    return float((sig_a == sig_b).mean())


# ------------------------------------------------------------------------ LSH

def _lsh_candidate_pairs(signatures: dict[str, np.ndarray]) -> set[tuple[str, str]]:
    rows_per_band = NUM_PERM // NUM_BANDS
    buckets: dict[tuple, list[str]] = defaultdict(list)
    for key, sig in signatures.items():
        for band in range(NUM_BANDS):
            segment = sig[band * rows_per_band:(band + 1) * rows_per_band]
            buckets[(band, tuple(segment.tolist()))].append(key)

    pairs: set[tuple[str, str]] = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        members = sorted(set(members))
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                pairs.add((members[i], members[j]))
    return pairs


class _UnionFind:
    def __init__(self, keys):
        self.parent = {k: k for k in keys}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


# --------------------------------------------------------------------- corpus

def _load_corpus(session) -> list[dict]:
    from src.db.models import OpinionUnitRecord as R

    rows = session.query(R.id, R.text, R.author_hash, R.product_id, R.text_hash).all()
    return [
        {"id": uid, "text": text, "author_hash": author_hash,
         "product_id": product_id, "text_hash": text_hash}
        for uid, text, author_hash, product_id, text_hash in rows
    ]


# ------------------------------------------------------------------- pipeline

def find_clusters(units: list[dict], limit: Optional[int] = None) -> list[Cluster]:
    """
    units: [{"id", "text", "author_hash", "product_id", "text_hash"}, ...]

    Stage 1 -- group by text_hash (exact duplicates are free: no shingling,
    no hashing, just a dict). Stage 2 runs MinHash+LSH only on ONE
    representative per exact-duplicate group, so repeated boilerplate never
    gets hashed twice. Stage 3 expands representative-level clusters back out
    to every unit that shares a text_hash with a clustered representative.
    """
    if limit is not None:
        units = units[:limit]

    eligible = [u for u in units if len(_normalise(u["text"])) >= MIN_TEXT_CHARS
                and not any(marker in u["text"] for marker in BOT_MARKERS)]

    # ---- stage 1: exact-duplicate groups, keyed on text_hash (or a
    # normalised-text fallback for rows written before text_hash existed).
    groups: dict[str, list[dict]] = defaultdict(list)
    for u in eligible:
        key = u["text_hash"] or _normalise(u["text"])
        groups[key].append(u)

    reps = {key: members[0] for key, members in groups.items()}

    # ---- stage 2: MinHash signatures + LSH candidates over representatives
    signatures = {key: _signature(_shingle_hashes(rep["text"]))
                  for key, rep in reps.items()}
    candidate_pairs = _lsh_candidate_pairs(signatures)

    uf = _UnionFind(reps.keys())
    pair_jaccard: dict[tuple[str, str], float] = {}
    for a, b in candidate_pairs:
        j = _estimated_jaccard(signatures[a], signatures[b])
        if j >= JACCARD_MIN:
            uf.union(a, b)
            pair_jaccard[(a, b)] = j

    # A same-text_hash group is a Jaccard=1.0 cluster of its own even if LSH
    # never proposed it as a "candidate pair" against anything else -- it IS
    # the exact-duplicate signal, not something LSH needs to rediscover.
    root_members: dict[str, list[str]] = defaultdict(list)
    for key in reps:
        root_members[uf.find(key)].append(key)

    # ---- stage 3: expand representative clusters back to every real unit
    clusters: list[Cluster] = []
    for root, keys in root_members.items():
        multi_rep = len(keys) > 1
        any_group_dup = any(len(groups[k]) > 1 for k in keys)
        if not multi_rep and not any_group_dup:
            continue  # singleton: nothing duplicated it, exactly or nearly

        unit_ids, authors, products = [], set(), set()
        for k in keys:
            for u in groups[k]:
                unit_ids.append(u["id"])
                authors.add(u["author_hash"])
                products.add(u["product_id"])

        max_j = 1.0 if any_group_dup else 0.0
        for k in keys:
            for k2 in keys:
                if k != k2:
                    max_j = max(max_j, pair_jaccard.get((k, k2), pair_jaccard.get((k2, k), 0.0)))
        if not multi_rep:
            max_j = 1.0  # a pure exact-duplicate group, no LSH pairing involved

        clusters.append(Cluster(
            unit_ids=unit_ids, author_hashes=authors, product_ids=products,
            representative_text=reps[keys[0]]["text"], max_jaccard=max_j,
        ))

    clusters.sort(key=lambda c: (c.cross_account, not c.low_confidence, c.n_authors, c.n_units),
                  reverse=True)
    return clusters


def describe_top_clusters(clusters: list[Cluster], top: int = 15) -> str:
    lines = []
    n_cross = sum(1 for c in clusters if c.cross_account)
    n_cross_strong = sum(1 for c in clusters if c.cross_account and not c.low_confidence)
    lines.append(
        f"{len(clusters)} cluster(s) found: {n_cross} cross-account "
        f"({n_cross_strong} high-confidence, {n_cross - n_cross_strong} short/"
        f"common phrasing), {len(clusters) - n_cross} single-account.\n"
    )
    for i, c in enumerate(clusters[:top], 1):
        kind = "CROSS-ACCOUNT" if c.cross_account else "single-account"
        conf = "  [short phrase -- lower confidence]" if c.low_confidence else ""
        lines.append(
            f"#{i}  [{kind}]{conf}  severity {c.severity}  "
            f"{c.n_units} units · {c.n_authors} account(s) · "
            f"{len(c.product_ids)} product(s)  (jaccard~{c.max_jaccard:.2f})"
        )
        snippet = c.representative_text.strip().replace("\n", " ")
        lines.append(f"     \"{snippet[:160]}{'...' if len(snippet) > 160 else ''}\"")
    return "\n".join(lines)


# ------------------------------------------------------------------- self-test

def _self_test() -> None:
    """Synthetic corpus with a known-answer cluster planted in it, so this
    module's own correctness is checked before it is pointed at the real
    database -- the same discipline fake_detect.py's E1/E2/E3 apply, just
    against ground truth this module can actually construct honestly."""
    template = ("This phone exceeded my expectations in every way, the "
                "camera and battery life are both outstanding for the price")
    edited = template.replace("outstanding", "excellent", 1)

    units = []
    # Real, independent reviews -- must NOT cluster with each other or the
    # template, including two that share only generic phrasing.
    genuine = [
        "Battery died after 14 months, support replaced it under warranty. "
        "Camera is fine in daylight, grainy indoors.",
        "Screen cracked on day two after a small drop, very disappointed "
        "in the build quality for this price point.",
        "Great value for the price, fast shipping, works exactly as "
        "described, would recommend to a friend.",
        "Good value overall, arrived quickly, does what it says on the box, "
        "happy with the purchase.",
    ]
    for i, text in enumerate(genuine):
        units.append({"id": f"g{i}", "text": text, "author_hash": f"authG{i}",
                       "product_id": f"P{i}", "text_hash": None})

    # Cross-account near-duplicate campaign: 3 accounts, 3 products, one
    # word edited on one copy to look less templated.
    for i, text in enumerate([template, template, edited]):
        units.append({"id": f"c{i}", "text": text, "author_hash": f"authC{i}",
                       "product_id": f"PC{i}", "text_hash": None})

    # One account repeating itself across two products.
    self_text = ("Absolutely fantastic purchase, works perfectly and the "
                  "build quality feels premium for the price point")
    for i in range(2):
        units.append({"id": f"s{i}", "text": self_text, "author_hash": "authS",
                       "product_id": f"PS{i}", "text_hash": None})

    clusters = find_clusters(units)
    by_ids = {frozenset(c.unit_ids): c for c in clusters}

    campaign = next((c for c in clusters if c.cross_account), None)
    selfrep = next((c for c in clusters if not c.cross_account), None)

    ok = True
    if campaign is None or campaign.n_units != 3 or campaign.n_authors != 3:
        print("FAIL: cross-account campaign cluster not found correctly:", campaign)
        ok = False
    elif campaign.severity < 0.85:
        print(f"FAIL: campaign severity too low: {campaign.severity}")
        ok = False
    else:
        print(f"OK: cross-account cluster found -- {campaign.n_units} units, "
              f"{campaign.n_authors} accounts, severity {campaign.severity}")

    if selfrep is None or selfrep.n_units != 2 or selfrep.n_authors != 1:
        print("FAIL: single-account repetition cluster not found correctly:", selfrep)
        ok = False
    else:
        print(f"OK: single-account cluster found -- severity {selfrep.severity}")

    n_genuine_flagged = sum(1 for c in clusters for uid in c.unit_ids if uid.startswith("g"))
    if n_genuine_flagged:
        print(f"FAIL: {n_genuine_flagged} genuine review(s) were incorrectly clustered")
        ok = False
    else:
        print("OK: zero false positives among genuine reviews")

    print("\nSELF-TEST", "PASSED" if ok else "FAILED")
    if not ok:
        raise SystemExit(1)


# ---------------------------------------------------------------------- CLI

def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true",
                     help="run the synthetic known-answer check, no database")
    ap.add_argument("--limit", type=int, help="analyse at most N units")
    ap.add_argument("--top", type=int, default=15, help="clusters to print")
    ap.add_argument("--out", default=None,
                     help="write the report here (UTF-8) instead of just "
                          "stdout -- review text routinely contains "
                          "characters Windows' console codepage cannot "
                          "print, which crashes a bare print() mid-run")
    args = ap.parse_args(argv)

    if args.self_test:
        _self_test()
        return 0

    from src.db.models import SessionLocal

    session = SessionLocal()
    try:
        units = _load_corpus(session)
    finally:
        session.close()

    clusters = find_clusters(units, limit=args.limit)
    report = f"{len(units)} opinion units loaded.\n\n" + describe_top_clusters(clusters, top=args.top)

    if args.out:
        from pathlib import Path
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"{len(units)} opinion units loaded.")
        print(f"{len(clusters)} cluster(s) found -- report written to {args.out}")
    else:
        import sys
        sys.stdout.buffer.write(report.encode("utf-8", errors="replace"))
        sys.stdout.buffer.write(b"\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
