"""
Evaluation of the retrieval-augmented evidence assistant (FR29-FR32).

WHY THIS EXISTS
    The assistant was claimed in the paper's abstract and contribution list
    with no measurement behind it. Two of the three claims made about it are
    mechanically checkable and are checked here; the third is not, and this
    script establishes which is which rather than reporting around it.

    The claims, as the paper states them:

      C1  the authenticity metadata acts as a HARD pre-filter, so excluded
          evidence is "structurally unable to enter the generation context"
      C2  the assistant abstains when too little qualifying evidence supports
          an answer, and abstention fires most often on specification and
          compatibility questions that no review happens to discuss
      C3  generation is grounded in the retrieved passages

    C3 is not evaluated. Generation runs only with a GEMINI_API_KEY configured
    and would measure a third-party model, not this system; the template path
    is grounded by construction because it quotes the passages verbatim. What
    is measurable, and what the paper's actual claim rests on, is C1 and C2.

WHAT EACH EXPERIMENT ESTABLISHES

  RAG-1  ENFORCEMENT. Across every product-question pair, does any returned
         passage belong to a unit `is_retrievable` rejected? The claim is a
         structural one, so a single leak falsifies it and the expected result
         is exactly zero.

  RAG-2  BITE. An airtight filter over an empty exclusion set guarantees
         nothing. This re-runs retrieval with the filter disabled and counts
         how often an excluded unit would otherwise have been cited, which is
         the number that says whether C1 is load-bearing or vacuous.

  RAG-3  ABSTENTION. Two question sets over the same products: one built from
         aspect terms the product's own credible units actually discuss, one
         of specification and compatibility questions of the kind the paper
         says drive abstention. Reports the abstention rate on each. This is
         the selective-prediction framing the refusal gate already uses, and
         the two rates are what C2 predicts.

  RAG-4  RETRIEVAL PRECISION. For the answerable questions, what share of the
         returned passages actually contain the queried term? The retriever is
         hashed TF-IDF over short review text, so lexical overlap is the
         property it is built to have, and this measures whether it has it.

  RAG-5  THRESHOLD SWEEP. MIN_SIMILARITY is the only knob on abstention and
         ships at 0.05, a value chosen before any of this was measured. This
         records the top-1 similarity of every question of both kinds and
         reads off what each candidate threshold would have done, giving the
         false-abstention against correct-abstention trade-off directly.

WHAT THIS FOUND BESIDES ITS OWN RESULTS
    EvidenceIndex built a fresh chromadb.EphemeralClient per instance and
    retrieve() builds an EvidenceIndex per question, so the process passed
    2.4 GB over a full run and slowed as it went. src/api/main.py reaches the
    same path once per question asked of the deployed assistant. Fixed in
    src/rag/retrieve.py (shared client, collection dropped in close()).

Run:  python -m src.eval.eval_rag           (all products with enough evidence)
      python -m src.eval.eval_rag --limit 40
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path
from typing import Optional, Sequence

from src.collect.amazon_loader import opinion_unit_from_cache_dict
from src.data.audit import _load_corpus
# NOT `import src.rag.retrieve as R`: src/rag/__init__.py rebinds the
# package attribute `retrieve` to the function, so that form hands back
# the function rather than the module.
from src.rag.retrieve import (MIN_PASSAGES as R_MIN_PASSAGES,
                              _NEGATIVE_INTENT_WORDS as R_NEG_WORDS,
                              _POSITIVE_INTENT_WORDS as R_POS_WORDS,
                              EvidenceIndex, retrieve as rag_retrieve,
                              tokenise)
from src.trust.constants import N_MIN, TAU_PROMO, TAU_RET

OUT = Path("data/eval/rag_eval.json")

# Specification and compatibility questions: the class the paper names as the
# one abstention fires on. Deliberately plausible things a shopper would ask
# and reviews systematically do not answer -- not nonsense, which would prove
# nothing about a retriever.
SPEC_QUESTIONS = [
    "what is the exact model number and firmware version",
    "is it compatible with the 2019 MacBook Pro USB-C port",
    "what is the warranty period and who honours it",
    "what are the physical dimensions in millimetres",
    "which countries does the manufacturer ship replacement parts to",
    "what is the operating temperature range in the specification sheet",
    "does it support Bluetooth LE Audio and the LC3 codec",
    "what is the RoHS and CE certification number",
]

# Aspect terms to build answerable questions from. A question is only asked of
# a product when the term genuinely appears in that product's own credible
# evidence, so an abstention here is a retrieval failure rather than a missing
# subject.
ASPECT_TERMS = [
    "battery", "sound", "quality", "price", "screen", "charging", "comfort",
    "bass", "durable", "delivery", "packaging", "design", "connection",
    "volume", "microphone", "fit", "weight", "warranty", "app", "noise",
]

QUESTION_TEMPLATE = "what do reviewers say about the %s"


def _variants(term: str) -> tuple[str, ...]:
    """
    Surface forms a lexical retriever should count as the same term.

    Kept deliberately small. Stemming the whole vocabulary would measure the
    stemmer; this only admits the inflections of the queried word itself, so a
    passage saying "batteries" counts for "battery" and nothing else moves.
    """
    v = {term, term + "s", term + "es", term + "ing", term + "ed"}
    if term.endswith("y"):
        v.add(term[:-1] + "ies")
    if term.endswith("e"):
        v.add(term[:-1] + "ing")
    return tuple(v)


def _mentions(text: str, term: str) -> bool:
    toks = set(tokenise(text))
    return any(v in toks for v in _variants(term))


# --------------------------------------------------------------- unit loading
def load_units_by_product(limit: Optional[int] = None) -> dict[str, list]:
    """
    The evaluation set, enriched by the SAME pipeline steps score_corpus runs.

    Enrichment is not optional here. `is_retrievable` reads fabrication_prob
    and video_sponsored, and on raw cache rows both are None, which would make
    the filter trivially admit everything and RAG-2 report a bite of zero for
    the wrong reason.
    """
    rows, _ = _load_corpus()
    counts = collections.Counter(r["product_id"] for r in rows)
    keep = sorted(p for p, n in counts.items() if n >= N_MIN)
    if limit:
        keep = keep[:limit]
    wanted = set(keep)

    by_product: dict[str, list] = collections.defaultdict(list)
    for r in rows:
        if r["product_id"] in wanted:
            by_product[r["product_id"]].append(opinion_unit_from_cache_dict(r))

    from src.intelligence import heuristic_fabrication, sponsorship
    n_phi = n_spon = 0
    for us in by_product.values():
        if heuristic_fabrication.HEURISTIC_F1_ENABLED:
            n_phi += heuristic_fabrication.apply_heuristic_fabrication(us)
        n_spon += sponsorship.apply_sponsorship(us)
    print(f"  products {len(by_product)}  units "
          f"{sum(len(v) for v in by_product.values()):,}")
    print(f"  fabrication_prob set on {n_phi:,} units; "
          f"video_sponsored set on {n_spon:,}")
    return dict(by_product)


def exclusion_reason(unit) -> Optional[str]:
    """Which clause of is_retrievable rejected this unit, if any."""
    phi = getattr(unit, "fabrication_prob", None)
    if phi is not None and phi >= TAU_RET:
        return "fabrication"
    promo = getattr(unit, "promo_prob", None)
    if promo is not None and promo > TAU_PROMO:
        return "promotional"
    if getattr(unit, "video_sponsored", None) is True:
        if (getattr(unit, "source", None) == "youtube_transcript"
                and getattr(unit, "sponsorship_disclosure", None)):
            return None
        return "sponsored_video"
    return None


def retrieve_with(index, question: str, k: int = 5) -> dict:
    """
    retrieve(), but over an index the caller already built.

    WHY THIS EXISTS. `retrieve()` constructs an EvidenceIndex per call, which
    re-embeds every unit of the product each time. That is production's own
    cost and worth knowing, but paying it once per question over 340 products
    and ~6,500 questions takes the evaluation from minutes to most of an hour
    for a number that does not depend on it. Building one index per product
    and reusing it across that product's questions is the same computation
    with the redundancy removed.

    THIS MIRRORS retrieve() AND MUST KEEP MIRRORING IT. The logic below is
    copied deliberately rather than imported, because the point is to reuse
    the index, and `retrieve()` owns its own. `check_equivalence()` asserts
    the two agree on a real sample, and the evaluation calls it before
    reporting anything, so a change to one that is not made to the other is
    caught rather than quietly measured.
    """
    passages = index.query(question, k=k)
    if len(passages) < R_MIN_PASSAGES:
        words = set(tokenise(question))
        if words & R_NEG_WORDS:
            passages = index.query_by_sentiment(question, "negative", k=k)
        elif words & R_POS_WORDS:
            passages = index.query_by_sentiment(question, "positive", k=k)
    if len(passages) < R_MIN_PASSAGES:
        return {"abstained": True, "reason": "…", "passages": [],
                "n_searched": len(index.units),
                "n_excluded_by_filter": index.n_excluded}
    return {"abstained": False, "reason": None,
            "passages": [p.__dict__ for p in passages],
            "n_searched": len(index.units),
            "n_excluded_by_filter": index.n_excluded}


def check_equivalence(by_product: dict[str, list], n_products: int = 3) -> None:
    """
    Assert retrieve_with() returns what retrieve() returns, on real data.

    Compares the abstention decision and the returned passage text in order,
    over every question of both kinds for the first few products. Raises
    rather than warning: a silent divergence here would invalidate every
    number the evaluation reports.
    """
    checked = 0
    for pid, units in sorted(by_product.items())[:n_products]:
        questions = [q for q, _t in _questions_for(units)] + list(SPEC_QUESTIONS)

        # Every retrieve() first, so no index is open while these run.
        baseline = []
        for q in questions:
            a = rag_retrieve(units, q, k=5)
            baseline.append((a["abstained"], [p["text"] for p in a["passages"]]))

        # Then the reused index, with nothing else being created.
        with EvidenceIndex(units) as index:
            for q, (abst, texts) in zip(questions, baseline):
                b = retrieve_with(index, q, k=5)
                if abst != b["abstained"]:
                    raise AssertionError(
                        "retrieve/retrieve_with disagree on abstention: %s %r"
                        % (pid, q))
                if texts != [p["text"] for p in b["passages"]]:
                    raise AssertionError(
                        "retrieve/retrieve_with returned different passages: "
                        "%s %r" % (pid, q))
                checked += 1
    print(f"  retrieve_with matches retrieve on {checked} real questions "
          f"across {n_products} products")


def _unfiltered_view(units: Sequence) -> list:
    """
    The same units with every field `is_retrievable` reads cleared, so all of
    them pass. Copies rather than mutating: the caller reuses the originals for
    the filtered run, and a cleared field left behind would silently turn the
    real measurement into the counterfactual one.
    """
    import copy
    out = []
    for u in units:
        c = copy.copy(u)
        c.fabrication_prob = None
        c.promo_prob = None
        c.video_sponsored = None
        out.append(c)
    return out


def _questions_for(units: Sequence) -> list[tuple[str, str]]:
    """(question, term) for each aspect term this product's evidence discusses."""
    text = " ".join(getattr(u, "text", "") or "" for u in units).lower()
    toks = set(tokenise(text))
    out = []
    for term in ASPECT_TERMS:
        if any(v in toks for v in _variants(term)):
            out.append((QUESTION_TEMPLATE % term, term))
    return out


# ------------------------------------------------- RAG-5, the threshold sweep
def sweep(by_product: dict[str, list],
          thresholds: Sequence[float] = (0.05, 0.10, 0.15, 0.20, 0.25,
                                         0.30, 0.35, 0.40, 0.50)) -> dict:
    """
    Abstention is a selective-prediction decision, and MIN_SIMILARITY is the
    only knob on it. Record the top-1 similarity of every question of both
    kinds once, then read off what each threshold would have done.

    The two error rates move in opposite directions, which is the whole point:
    raising the floor abstains on more unanswerable questions (good) and on
    more answerable ones (bad). The shipped value is 0.05, chosen before any
    of this was measured.
    """
    top_answerable: list[float] = []
    top_spec: list[float] = []

    for pid, units in sorted(by_product.items()):
        index = EvidenceIndex(units)  # closed at the end of this iteration
        # k=5, NOT k=1, even though only the top result is used. query() pulls
        # k*3 candidates from the index and only then applies its lexical
        # corroboration filter, so a smaller k is a smaller candidate pool and
        # abstains more often. Sweeping at k=1 would measure that coupling
        # instead of the threshold. 5 is what retrieve() ships with.
        for question, _term in _questions_for(units):
            # min_similarity=0 so the raw top-1 is recorded rather than a
            # value already censored by the shipped threshold.
            got = index.query(question, k=5, min_similarity=0.0)
            top_answerable.append(got[0].similarity if got else 0.0)
        for question in SPEC_QUESTIONS:
            got = index.query(question, k=5, min_similarity=0.0)
            top_spec.append(got[0].similarity if got else 0.0)
        index.close()

    rows = []
    for t in thresholds:
        # A question abstains when its best passage falls below the floor.
        a_abst = sum(1 for s in top_answerable if s < t)
        s_abst = sum(1 for s in top_spec if s < t)
        rows.append({
            "threshold": t,
            "answerable_abstain_rate": a_abst / len(top_answerable) if top_answerable else None,
            "spec_abstain_rate": s_abst / len(top_spec) if top_spec else None,
        })
    return {"n_answerable": len(top_answerable), "n_spec": len(top_spec),
            "rows": rows,
            "top1_answerable": top_answerable, "top1_spec": top_spec}


def report_sweep(sw: dict) -> None:
    print()
    print("--- RAG-5  abstention threshold sweep (selective prediction) ---")
    print(f"  {sw['n_answerable']:,} answerable and {sw['n_spec']:,} "
          f"specification questions")
    print()
    print("   MIN_SIMILARITY   abstains on answerable   abstains on spec")
    print("                    (a false abstention)     (a correct one)")
    for r in sw["rows"]:
        mark = "  <- shipped" if abs(r["threshold"] - 0.05) < 1e-9 else ""
        print("       %.2f              %5.1f%%                  %5.1f%%%s"
              % (r["threshold"], 100 * r["answerable_abstain_rate"],
                 100 * r["spec_abstain_rate"], mark))
    print()


# ------------------------------------------------------------------ the runs
def run(by_product: dict[str, list]) -> dict:
    excl_counts: collections.Counter = collections.Counter()
    n_units = n_excluded = 0
    products_with_exclusions = 0

    # RAG-1 / RAG-2 / RAG-4
    leaks = []
    n_answerable = n_answerable_abstained = 0
    n_retrieved = n_on_term = 0
    n_on_term_at1 = n_on_term_at3 = n_rank1 = n_rank3 = 0
    n_q_any_on_term = 0
    sims: list[float] = []
    counterfactual_hits = 0        # excluded units that WOULD have been cited
    counterfactual_questions = 0   # questions where at least one would have been
    n_spec = n_spec_abstained = 0
    per_product = []

    for pid, units in sorted(by_product.items()):
        reasons = {id(u): exclusion_reason(u) for u in units}
        excluded = {i for i, r in reasons.items() if r}
        n_units += len(units)
        n_excluded += len(excluded)
        for r in reasons.values():
            if r:
                excl_counts[r] += 1
        if excluded:
            products_with_exclusions += 1

        # Text of excluded units, to detect a leak by content. Passages carry
        # text rather than the unit object, so identity is matched on text.
        excluded_text = {(getattr(u, "text", "") or "").strip()
                         for u in units if reasons[id(u)]}

        qs = _questions_for(units)
        p_answerable = p_abstained = 0

        # One index per product, not one per question (see retrieve_with()),
        # and only ONE INDEX LIVE AT A TIME (see this file's header on the
        # chromadb invalidation). The counterfactual gets its own pass below.
        index = EvidenceIndex(units)

        for question, term in qs:
            n_answerable += 1
            p_answerable += 1
            got = retrieve_with(index, question, k=5)
            if got["abstained"]:
                n_answerable_abstained += 1
                p_abstained += 1
            else:
                any_on_term = False
                for rank, p in enumerate(got["passages"], start=1):
                    n_retrieved += 1
                    txt = (p.get("text") or "").strip()
                    if txt in excluded_text:
                        leaks.append({"product_id": pid, "question": question,
                                      "text": txt[:120]})
                    sim = p.get("similarity")
                    if sim is not None:
                        sims.append(float(sim))
                    if _mentions(txt, term):
                        n_on_term += 1
                        any_on_term = True
                        if rank == 1:
                            n_on_term_at1 += 1
                        if rank <= 3:
                            n_on_term_at3 += 1
                    if rank == 1:
                        n_rank1 += 1
                    if rank <= 3:
                        n_rank3 += 1
                if any_on_term:
                    n_q_any_on_term += 1

        for question in SPEC_QUESTIONS:
            n_spec += 1
            got = retrieve_with(index, question, k=5)
            if got["abstained"]:
                n_spec_abstained += 1
            else:
                for p in got["passages"]:
                    if (p.get("text") or "").strip() in excluded_text:
                        leaks.append({"product_id": pid, "question": question,
                                      "text": (p.get("text") or "")[:120]})

        index.close()

        # RAG-2, as a second pass over the same questions with the filter's
        # inputs cleared so every unit is retrievable. Cleared rather than
        # bypassed by a flag on retrieve(): a production switch that turns the
        # filter off is the thing FR30 exists to make impossible, and it would
        # be reachable from anywhere once it existed.
        if excluded_text:
            counter_index = EvidenceIndex(_unfiltered_view(units))
            for question, _term in qs:
                unfiltered = retrieve_with(counter_index, question, k=5)
                if unfiltered["abstained"]:
                    continue
                hit = sum(1 for p in unfiltered["passages"]
                          if (p.get("text") or "").strip() in excluded_text)
                counterfactual_hits += hit
                if hit:
                    counterfactual_questions += 1
            counter_index.close()

        per_product.append({"product_id": pid, "n_units": len(units),
                            "n_excluded": len(excluded),
                            "n_questions": p_answerable,
                            "n_abstained": p_abstained})

    return {
        "n_products": len(by_product),
        "n_units": n_units,
        "n_excluded": n_excluded,
        "exclusion_reasons": dict(excl_counts),
        "products_with_exclusions": products_with_exclusions,
        "n_answerable_questions": n_answerable,
        "n_answerable_abstained": n_answerable_abstained,
        "n_spec_questions": n_spec,
        "n_spec_abstained": n_spec_abstained,
        "n_passages_returned": n_retrieved,
        "n_passages_on_term": n_on_term,
        "n_rank1": n_rank1,
        "n_on_term_at1": n_on_term_at1,
        "n_rank3": n_rank3,
        "n_on_term_at3": n_on_term_at3,
        "n_answered_questions": n_answerable - n_answerable_abstained,
        "n_questions_any_on_term": n_q_any_on_term,
        "mean_similarity": (sum(sims) / len(sims)) if sims else None,
        "median_similarity": (sorted(sims)[len(sims) // 2]) if sims else None,
        "counterfactual_cited_excluded": counterfactual_hits,
        "counterfactual_questions_affected": counterfactual_questions,
        "leaks": leaks,
        "per_product": per_product,
    }


def report(res: dict) -> None:
    def pct(a, b):
        return "n/a" if not b else "%.1f%%" % (100.0 * a / b)

    print()
    print("=" * 74)
    print("RAG EVALUATION")
    print("=" * 74)
    print(f"  products {res['n_products']}   units {res['n_units']:,}")

    print()
    print("--- the exclusion set (what the hard pre-filter removes) ---")
    print(f"  units excluded            {res['n_excluded']:,}  "
          f"({pct(res['n_excluded'], res['n_units'])} of all units)")
    for reason, n in sorted(res["exclusion_reasons"].items(),
                            key=lambda kv: -kv[1]):
        print(f"     {reason:<18} {n:,}")
    print(f"  products with >=1 exclusion  {res['products_with_exclusions']}"
          f" of {res['n_products']}")

    print()
    print("--- RAG-1  enforcement: can an excluded unit be cited? ---")
    total_q = res["n_answerable_questions"] + res["n_spec_questions"]
    print(f"  questions asked           {total_q:,}")
    print(f"  passages returned         {res['n_passages_returned']:,}")
    print(f"  excluded units cited      {len(res['leaks'])}")
    if res["leaks"]:
        print("  *** THE FILTER LEAKED -- FR30 does not hold ***")
        for leak in res["leaks"][:5]:
            print(f"     {leak['product_id']}  {leak['question']}")
    else:
        print("  no unit rejected by the pre-filter appeared in any answer")

    print()
    print("--- RAG-2  bite: does the guarantee do any work? ---")
    print("  with the filter disabled, the same questions re-run:")
    print(f"  excluded units that would have been cited  "
          f"{res['counterfactual_cited_excluded']:,}")
    print(f"  questions where at least one would have    "
          f"{res['counterfactual_questions_affected']:,}")

    print()
    print("--- RAG-3  abstention ---")
    print(f"  answerable questions (term is in the product's own evidence)")
    print(f"     asked {res['n_answerable_questions']:,}   "
          f"abstained {res['n_answerable_abstained']:,}   "
          f"({pct(res['n_answerable_abstained'], res['n_answerable_questions'])})")
    print(f"  specification / compatibility questions")
    print(f"     asked {res['n_spec_questions']:,}   "
          f"abstained {res['n_spec_abstained']:,}   "
          f"({pct(res['n_spec_abstained'], res['n_spec_questions'])})")

    print()
    print("--- RAG-4  retrieval precision (lexical overlap with the query term) ---")
    print(f"  precision@1   {pct(res['n_on_term_at1'], res['n_rank1'])}"
          f"   ({res['n_on_term_at1']:,} of {res['n_rank1']:,})")
    print(f"  precision@3   {pct(res['n_on_term_at3'], res['n_rank3'])}"
          f"   ({res['n_on_term_at3']:,} of {res['n_rank3']:,})")
    print(f"  precision@5   {pct(res['n_passages_on_term'], res['n_passages_returned'])}"
          f"   ({res['n_passages_on_term']:,} of {res['n_passages_returned']:,})")
    print(f"  questions with >=1 on-term passage  "
          f"{pct(res['n_questions_any_on_term'], res['n_answered_questions'])}"
          f"   ({res['n_questions_any_on_term']:,} of "
          f"{res['n_answered_questions']:,} answered)")
    if res.get("mean_similarity") is not None:
        print(f"  cosine similarity of returned passages: "
              f"mean {res['mean_similarity']:.3f}  "
              f"median {res['median_similarity']:.3f}")
    print()
    print("  NOTE: term containment is a lower bound on relevance, not")
    print("  relevance itself. A passage answering the battery question by")
    print("  saying \"lasts all day on one charge\" is counted as a miss here.")
    print()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="score only the first N products (by id)")
    args = ap.parse_args()

    print("loading the evaluation set and enriching it...")
    by_product = load_units_by_product(args.limit)
    check_equivalence(by_product)
    res = run(by_product)
    report(res)
    sw = sweep(by_product)
    report_sweep(sw)
    res["sweep"] = {k: v for k, v in sw.items()
                    if k not in ("top1_answerable", "top1_spec")}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.open("w", encoding="utf-8").write(json.dumps(res, indent=1))
    print(f"written to {OUT}")
    return 0 if not res["leaks"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
