# Objectives — Truthified AI

*2026-07-28. Sharpens the four bullets in synopsis §4.2 into six measurable objectives.
Nothing is dropped; the mapping is at the end.*

---

## Why the approved version needs sharpening

The synopsis states four objectives. They are correct in intent but not usable as
objectives, for three reasons:

1. **None is measurable.** "To analyze each review using AI techniques" has no
   success criterion — there is no state of the world in which it is unmet.
2. **The fourth bundles four things** — RAG, recommendation, human validation and
   metrics — which are separately achievable and separately assessable.
3. **They do not match the evaluation plan.** E1–E9 already map to **O1–O6**, so a
   six-objective structure is assumed everywhere but written down nowhere.

An examiner reads objectives to ask *"did you achieve this, and how do you know?"*
Each objective below therefore carries a success criterion and the evaluation that
tests it.

---

## O1 · Collect and reconcile cross-platform evidence

Collect publicly available reviews, comments and discussion for a given product from
structurally and commercially distinct sources, and resolve them to a common product
identity despite divergent naming conventions.

| | |
|---|---|
| **Success criterion** | Identity resolution **precision ≥ 0.85**, recall ≥ 0.75 on 200 hand-labelled candidate pairs. A corpus of ≥ 250 products carrying ≥ 20 credible units each. |
| **Validated by** | E4 |
| **Why precision over recall** | A wrong match injects another product's reviews into the evidence base and silently corrupts every factor. A missed match only loses evidence, which f6 and the confidence interval already account for. |
| **Status** | Corpus built: **56,689 units / 300 products / 254 scorable**. Identity resolution **not built** (`src/resolve/` empty). Reddit collector implemented and tested, pending platform data-access approval. |

---

## O2 · Analyse each opinion unit for five independent credibility signals

Produce, per unit: a sentiment distribution, an aspect→polarity mapping, a fabrication
probability, an undisclosed-promotion probability, and a bounded author credibility.

| | |
|---|---|
| **Success criterion** | Sentiment **accuracy ≥ 0.92** and **ECE ≤ 0.10**; fake-review detection **F1 ≥ 0.93** in-domain; aspect extraction **F1 ≥ 0.81**. Cross-domain degradation measured and reported, not concealed. |
| **Validated by** | E1, E2, E3 |
| **Why ECE is a first-class criterion** | f1 and f4 consume *probabilities*, not labels. A model that is 94% accurate but over-confident would manufacture apparent platform disagreement in f4. Accuracy alone would hide this. |
| **Status** | Sentiment **PASSED — 0.9402 accuracy, 0.0117 ECE** (n = 17,466). Credibility built. Fake detector, ABSA and sponsorship **not built**. |

---

## O3 · Construct an Explainable Trust Score with honest uncertainty

Fuse the six factors into a single 0–100 measure with objectively derived weights, a
confidence interval, and a per-factor contribution breakdown — and decline to issue a
score where evidence is insufficient rather than issue an unreliable one.

| | |
|---|---|
| **Success criterion** | Every constant **derived, not chosen** — each carries a recorded justification. Weights derived by a stated procedure rather than assigned. Intervals reflect model calibration error, not merely sampling noise. Refusal threshold **derived from interval width**, not picked. All arithmetic independently reproducible. |
| **Validated by** | `docs/verify_trust_math.py` — **82 checks, all passing** |
| **Note** | This is the only objective with no E-number, because it is a *construction* objective rather than an empirical one. Its evaluation is reproducibility: any reported number can be recomputed from the spec. |
| **Status** | **All six factors built.** Two-level stratified bootstrap, entropy weighting and FR23 renormalisation all exercised on real data. `SIGMA_CAL` and `DEFAULT_WEIGHTS` remain placeholders pending O2 completion. |

### Three formulation decisions this objective covers

These are the substance of O3, and each corrects a defect in the obvious approach:

- **f4 mapping.** `1 − JSD` is too flat to be usable — it returns **0.93** for two
  platforms reporting 58% and 10% positive. Replaced with `exp(−d̄/0.35)` on JS
  *distance*, which stays monotone and never saturates.
- **Weight derivation.** Unrestricted entropy weighting assigns **44%** of the score
  to f6 (Evidence Sufficiency), reducing the Trust Score to a review counter. Weighting
  is therefore restricted to f1–f5 with f6 fixed by rubric.
- **Interval construction.** Independent per-unit noise averages away across 140 units
  and understates uncertainty. A **shared logit-scale offset** models systematic
  calibration bias, widening the interval from 1.3 to 4.9 points — and making it honest.

---

## O4 · Validate the Trust Score against human judgement — the headline objective

Establish that the composite measure corresponds to what informed humans regard as a
trustworthy evidence base, and that it outperforms simpler alternatives.

| | |
|---|---|
| **Success criterion** | **Spearman ρ ≥ 0.60** against mean blind trustworthiness ratings from 3 annotators across 60 varied products. **Δρ > 0 against all five baselines**, especially the raw star rating. Ranking stability **Kendall τ ≥ 0.80** under ±20% weight perturbation. |
| **Validated by** | E5, E6, E7 |
| **Why this is the headline** | ρ = 0.65 is worthless if the raw star rating already achieves 0.63. **B5 (review-count-only)** is included specifically to answer the f6 objection — it proves the score is not a review counter. |
| **Status** | **Not started.** Annotation sheets generated in `data/annotation/`; requires ~6 h per annotator. |

> **A thoroughly diagnosed ρ = 0.45 is a better outcome than an unexamined ρ = 0.62.**
> If the target is missed, the commitment is to correlate each factor individually,
> inspect the largest disagreements by hand, and report honestly — including reverting
> to equal weights if entropy weighting does not earn its complexity.

---

## O5 · Answer natural-language queries from credible evidence only

Deliver a retrieval-augmented assistant and a recommendation component that operate
strictly over the filtered evidence subset.

| | |
|---|---|
| **Success criterion** | **≥ 90% of answers fully grounded** in retrieved passages; correct abstention on unanswerable questions; and **zero retrieved passages exceeding `τ_ret`** — asserted programmatically, not inspected. |
| **Validated by** | E8 |
| **The design commitment** | Exclusion is a **hard metadata pre-filter on the vector-store query**, not a prompt instruction. A model told "ignore fake reviews" will not reliably do so. The filter-integrity assertion runs in CI, and its passing *is* the deliverable. |
| **Status** | **Assistant built; not yet validated.** ChromaDB index, the hard pre-filter, abstention and citations ship in `src/rag/retrieve.py` behind `GET /api/product/{id}/ask`, and the filter-integrity assertion passes — `tests/test_rag_filter.py::TestTheFilterCannotBeBypassed::test_no_returned_passage_exceeds_tau_ret`, plus the abstention cases. **Outstanding:** E8 has not been run, so the ≥ 90%-grounded figure is unmeasured; answers are assembled from scorer numbers and quotations rather than generated, as no LLM key is configured; the recommendation component is not built. |

---

## O6 · Deliver a traceable, responsive interactive system

Present every result through a web dashboard in which each reported value links back
to the specific opinions supporting it, within interactive latency.

| | |
|---|---|
| **Success criterion** | **< 3 s** for a cached product (p50 and p95 over 50 requests); **< 45 s** cold path; every displayed value traceable to its supporting units. |
| **Validated by** | E9 |
| **Reporting commitment** | If the cold path exceeds 45 s, **report the honest figure with the stage breakdown.** An over-target latency with an identified cause is a better result than an unexplained fast one. |
| **Status** | **Dashboard built; latency unmeasured.** React frontend over the FastAPI service: score, interval, per-factor contribution breakdown, evidence drill-through on every factor, the refusal path, and the filtered assistant. **Outstanding:** E9 has not been run, so no p50/p95 figure is claimed for either the cached or the cold path. |

---

## Mapping to the approved synopsis

Nothing is dropped. The four approved bullets expand as follows:

| Synopsis §4.2 bullet | Becomes | Change |
|---|---|---|
| Collect from platforms and match to same product | **O1** | Added measurable criteria |
| Analyse using five AI techniques | **O2** | Added per-component targets; ECE promoted to a criterion |
| Design an Explainable Trust Score | **O3** | Split from validation, which is separately assessable |
| Build RAG chatbot + recommendation, validated against human judgement | **O4, O5, O6** | Unbundled: validation (O4), assistant (O5), delivery (O6) |

**The only structural change is splitting the fourth bullet.** Validating the Trust
Score against human judgement is the project's headline result and cannot sit as a
sub-clause of an objective about chatbots — it is the objective on which the
contribution stands or falls.

---

## Objective status at a glance

| | Objective | Validated by | Status |
|---|---|---|---|
| O1 | Collect & reconcile | E4 | Corpus done · resolution not built |
| O2 | Per-unit analysis | E1–E3 | **Sentiment PASSED** · 3 components outstanding |
| O3 | Trust Score construction | 82 math checks | **Built and verified** · 2 constants placeholder |
| O4 | **Validation vs human judgement** | E5–E7 | Not started — *highest priority* |
| O5 | Credibility-filtered RAG | E8 | **Built, filter asserted in CI** · E8 not run · retrieval-grounded, not generative · no recommender |
| O6 | Dashboard & performance | E9 | **Built**, incl. evidence drill-through · E9 latency not measured |

---

## One caveat to carry into the report

Three of the six factors are currently **not reportable**, for three distinct upstream
*data* reasons — f3 has almost nothing to measure (14/52,000 Amazon, 1/4,689 YouTube),
f4 is fed a source that is 74% unusable, and f5 pooled two non-overlapping time
windows. **The factor arithmetic has been correct throughout**; every problem lay in
the data reaching the formula, and none was visible until the pipeline ran on real
data.

This bears on O2 and O3 rather than invalidating them, and it is worth stating plainly:
a clean first run on this corpus would have meant the diagnostics were not looking
hard enough.
