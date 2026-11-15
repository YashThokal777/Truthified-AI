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
| **Status (updated 2026-09-02)** | Historical corpus: **330 scorable products** across Amazon.com, YouTube and Flipkart (see `docs/methodology.md` §2.4). Identity resolution **built** (`src/resolve/`), driving name lookup in the demo and API. Reddit is **live**, not pending — collected via OpenCLI (a documented departure from the sanctioned-API plan, `docs/methodology.md` §2.3), cached on first view. YouTube video transcripts are also now live as a fifth collection path (§2.2a), added 2026-09-01. |

---

## O2 · Analyse each opinion unit for five independent credibility signals

Produce, per unit: a sentiment distribution, an aspect→polarity mapping, a fabrication
probability, an undisclosed-promotion probability, and a bounded author credibility.

| | |
|---|---|
| **Success criterion** | Sentiment **accuracy ≥ 0.92** and **ECE ≤ 0.10**; fake-review detection **F1 ≥ 0.93** in-domain; aspect extraction **F1 ≥ 0.81**. Cross-domain degradation measured and reported, not concealed. |
| **Validated by** | E1, E2, E3 |
| **Why ECE is a first-class criterion** | f1 and f4 consume *probabilities*, not labels. A model that is 94% accurate but over-confident would manufacture apparent platform disagreement in f4. Accuracy alone would hide this. |
| **Status (updated 2026-09-02)** | Sentiment **PASSED — 0.9402 accuracy, 0.0117 ECE** (n = 17,466). Credibility built. Fake detector **built, cross-domain-tested, and permanently disabled** as a documented negative result (0.508 ROC-AUC human-replicated vs. Ott, chance) — replaced by five label-free heuristic signals now live. ABSA **built and wired**, benchmarked against published SemEval-2014 data (0.7586 overall / 0.5385 mixed-polarity baseline; a fine-tuned variant reaches 0.7770/0.6026 but does not clear significance, shipped as opt-in). Sponsorship **built** on YouTube's own paid-promotion flag, cross-checked against creator transcripts since 2026-09-01. |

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
| **Status (updated 2026-09-02)** | **All six factors built.** Two-level stratified bootstrap, entropy weighting and FR23 renormalisation all exercised on real data. `SIGMA_CAL` (0.68) and `DEFAULT_WEIGHTS` are fitted, but deliberately on a **synthetic** corpus (to demonstrate the mechanism and expose an entropy-weighting failure mode), not a claimed real-data result. Three independent, pre-registered real-data refit attempts are documented (`docs/methodology.md` §6.2–§6.4) but are themselves part of that document's §5–§8 retraction, so none can yet be cited as a standing finding. |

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
| **Status (updated 2026-09-02, second pass)** | **Retracted, then genuinely redone with a real result.** A first 60-product, 3-annotator study (null result, ρ = −0.201) was **retracted in full on 2026-08-29** — every justification was word-for-word identical across all three "annotators." A second, independent study was completed the same day (2026-09-02), checked mechanically for that exact failure before anything was computed, and found **Spearman ρ = +0.340, 95% CI [+0.087, +0.560], n = 58 — excluding zero** (Krippendorff's α = 0.892); with the current weights (2026-09-09 refit, 2026-09-13 f1 fix) it is **ρ = +0.422, 95% CI [+0.178, +0.619]** (`data/eval/e5_annotation.json`). A same-day re-run of the tuning question (E6/E15/E16) also reverses: three pre-registered weight-refit tests, which all failed the first time, now all pass. `src/api/services.py`'s `VALIDATION` constant reports "Validated (partial)." Still open: whether the score, as currently weighted, beats the simplest baseline (raw star rating) — overlapping intervals — and re-running the error analysis (E17) on the new dataset. |

| **Update 2026-11-15** | **Trust Score v2 (opt-in) reaches ρ = +0.784 [+0.654, +0.870]**, above the 0.60 target, by fixing two faults the v1 breakdown located (off-topic Reddit evidence; Evidence Sufficiency as an additive term instead of a gate). It significantly beats the star rating (Δρ = +0.673, n = 46) and review count (+0.170). **Exploratory**: designed on these 58 products; the confirmatory test is H3 on the 90 held-out products (`docs/e19_amendment_2_trust_v2.md`). Shipped default remains v1 (ρ = +0.422). |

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
| **Status** | **Assistant built; not yet validated.** ChromaDB index, the hard pre-filter, abstention and citations ship in `src/rag/retrieve.py` behind `GET /api/product/{id}/ask`, and the filter-integrity assertion passes — `tests/test_rag_filter.py::TestTheFilterCannotBeBypassed::test_no_returned_passage_exceeds_tau_ret`, plus the abstention cases. **Outstanding:** E8 has not been run, so the ≥ 90%-grounded figure is unmeasured. *(Corrected 2026-09-06: this row previously said "answers are assembled from scorer numbers and quotations rather than generated, as no LLM key is configured." A `GEMINI_API_KEY` **is** configured and verified working, so grounded answers are now genuinely generated — over the same hard-pre-filtered passages, never a second retrieval path. Separately, since 2026-09-05 an abstention may be accompanied by a `spec_answer`: a clearly-labelled, `ai_generated_unverified`-tagged answer from the model's general product knowledge, which never enters the Trust Score and is never presented as retrieved evidence — see `src/intelligence/product_specs.py`.)* **The recommendation component is not built, and the current system deliberately does not have one**: there is no product catalogue to rank against (every assessment is collected live for one product), so it was replaced with an honestly-scoped "compare with products you've already looked up this session" feature rather than a cross-catalogue recommender. |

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
| O1 | Collect & reconcile | E4 | **Done** · Reddit live, transcripts live (2026-09-01) |
| O2 | Per-unit analysis | E1–E3 | **All 5 components built and measured** · fake detector disabled as a documented negative result |
| O3 | Trust Score construction | 82 math checks | **Built and verified** · weights/SIGMA_CAL fitted on synthetic data by design |
| O4 | **Validation vs human judgement** | E5–E7 | **Retracted, then redone: ρ=+0.422 with current weights (excl. zero), weight refit now passes** — baseline-vs-star-rating and error analysis still open · **v2 (opt-in, exploratory) ρ=+0.784, beats star rating; H3 held-out test pre-registered** |
| O5 | Credibility-filtered RAG | E8 | **Built, filter asserted in CI** · E8 not run · retrieval-grounded, not generative · no recommender, by design |
| O6 | Dashboard & performance | E9 | **Built**, incl. evidence drill-through · E9 latency not measured |

---

## One caveat to carry into the report

*(Updated 2026-09-02 — the three data-quality problems this section originally
described have since been fixed, not merely re-described; see below for what
changed and what is genuinely still open.)*

The three upstream data problems this section originally flagged are **closed**:
a relevance filter (`src/intelligence/relevance.py`) now removes off-topic
YouTube units before they count as f4 evidence; f4 carries a measured
platform-baseline calibration (`docs/methodology.md` §3.4.2); f5 is computed
strictly per-source, never pooled. f3 remains a genuine **under-counting**
signal by construction (it can only see *declared* sponsorship) rather than a
data-quality bug — that is a property of the ground truth available, not
something further engineering fixes. **The factor arithmetic has been correct
throughout**; every problem that existed lay in the data reaching the formula,
and none was visible until the pipeline ran on real data.

What genuinely remains open: whether the composite score, AS CURRENTLY
WEIGHTED, beats the simplest baseline a shopper already sees (raw star
rating) — O4's own comparison of record has overlapping intervals even
though the underlying validity question is now answered positively — and
corpus-scale measurement of the new YouTube-transcript source (only 40 of
452 known review videos fetched so far).
