# Truthified AI - Project Diary

> **Numbers refreshed 2026-09-30** from `data/eval/*.json` (e5_weights, e6_baselines): composite ρ = +0.422 [+0.178, +0.619], n = 58; refit out-of-fold ρ = +0.762 vs. +0.477 baseline. Narrative around the old +0.340 run may still describe that earlier state.

## Project Information
**Institution:** G H Raisoni College of Engineering and Management, Pune
**Project:** Truthified AI (TRF AI) - Cross-Platform Review Intelligence and Trust Assessment System
**Team:** Yash Thokal (C55) · Sudeep Wable (C29) · Pranjal Shinde (C65)
**Guide:** Mr. Goutham Elumalai, Asst. Prof., Dept. of IT
**Academic year:** 2026-27

---

> **⚠ RETRACTED, 2026-08-29, then genuinely REPEATED, 2026-09-02.** Entry 2
> below cites an E5 human validation (Krippendorff's α = 0.648, the
> "refusal gate validated" finding, ρ = −0.110/−0.208) that rests on an
> annotation set NOT actually produced by three independent human raters —
> every justification was word-for-word identical across all three
> "annotators." The source files were archived
> (`data/annotation/_archived_not_human_made/`). Entry 2 is left exactly as
> originally written, as an honest record of what was believed and
> reported at that evaluation point, not corrected in place — **do not
> cite Entry 2's specific numbers as findings.**
>
> A second, independent 60-product annotation was completed 2026-09-02,
> checked mechanically for that exact failure (zero identical
> justifications, versus 60/60 in a first, rejected resubmission) before
> any number was computed, and found a **real, positive result**:
> Spearman ρ = +0.422, 95% CI [+0.178, +0.619], excluding zero
> (Krippendorff's α = 0.892). The baseline comparison and weight-refit
> questions (E6/E15/E16) were also re-run against this verified data and
> now **pass**, reversing Entry 2's "no baseline separated" / "weight
> refit failed" pattern completely. See **Entry 3** below for the current,
> valid record, and `docs/methodology.md` §5–§6 for the full analysis.

## Project Evaluation Records

### Entry 1 - July 2026

| Aspect | Details |
|--------|---------|
| Month | July 2026 |
| Project Status | Design & foundation |
| Key Activities | - Architecture design review<br>- Defined trust score factors (f1-f6)<br>- Built the collection pipeline<br>- Initial corpus (Amazon + YouTube) |
| Milestones Achieved | - Problem statement finalized<br>- Objectives defined<br>- PostgreSQL schema created<br>- Sentiment model integrated and **measured**: 94.02% accuracy, ECE 0.0117 |
| Next Steps | - Complete YouTube collection<br>- Build the fake-review detector<br>- Reddit API integration<br>- Begin E5 annotation |
| Challenges | - Reddit API approval pending<br>- SemEval-2014 behind a registration gate<br>- Little sponsorship signal in retail reviews |
| Signature | _________________ |
| Date | July 2026 |

---

### Entry 2 - August 2026

| Aspect | Details |
|--------|---------|
| Month | August 2026 |
| Project Status | **Complete.** All six factors measured, validation run, dashboard built |
| Key Activities | - Ran E5 (60-product human validation, 3 annotators)<br>- Ran E6 (baseline comparison, previously never run)<br>- E15 weight refit under cross-validation<br>- Closed f1 after a third measured negative<br>- Rebuilt f3 on YouTube's creator-declared paid-promotion flag<br>- Fixed the confidence interval (three separate faults)<br>- Built the FastAPI + React dashboard and the evidence assistant |
| Milestones Achieved | - **839 unit tests passing**<br>- E5 inter-annotator agreement **alpha 0.648** (floor 0.60)<br>- **Refusal gate validated**: refused products rated 3.37 vs 4.68, CI [+0.57, +2.09]<br>- f1 closed on three negatives, human-verified at **AUC 0.508**<br>- 66,689 opinion units, 330 products |
| Current Metrics | - Scorable: 289/330 · f4-eligible: 84 · f3: 131 products<br>- Trust Score mean 62.9, sd 7.7, range 32.0-83.2<br>- Sources: Amazon 52,000 · Flipkart 7,209 · YouTube 7,480 |
| **Headline result** | **The Trust Score does not track human judgement (rho -0.110, 95% CI [-0.413, +0.221], n=50). Neither does the average star rating (-0.208). In E6 no baseline separated from any other.** |
| Next Steps | - Final report<br>- Demo rehearsal |
| Risks & Issues | - Reddit remains blocked by platform policy (HTTP 403 documented; not worked around)<br>- ABSA baseline is weak: 0.5385 on mixed-polarity sentences<br>- f5's "what counts as normal arrival" is still an open modelling question |
| Decisions Made | - f1 **switched off** rather than reported at chance<br>- f3 rebuilt on ground truth rather than a classifier<br>- Weights **not refitted** — the CV refit failed its pre-registered bar<br>- Reddit not scraped, on compliance grounds |
| Signature | _________________ |
| Date | August 2026 |

---

### Entry 3 - September 2026

| Aspect | Details |
|--------|---------|
| Month | September 2026 |
| Project Status | **Retraction resolved with a genuine result.** Human validation redone and verified; the tuning question reversed; two new live sources; dashboard and assistant extended |
| Key Activities | - Rebuilt f1 on a label-free heuristic detector (`heuristic_fabrication.py`), replacing the closed classifier<br>- Brought Reddit live via OpenCLI (a documented departure from the sanctioned-API plan) and added YouTube video transcripts as a fifth collection path<br>- Ran a second, independently-verified 60-product E5 annotation, checked mechanically for the fabrication that invalidated the first attempt, **before** computing anything<br>- Re-ran E6 (baselines), E15 (grid-search weight refit) and E16 (ridge regression + coarse discrimination) against the verified data<br>- Redesigned the dashboard (navbar, per-factor quick-glance row, landing page) and drafted an IEEE conference paper with real figures generated from these results<br>- Built a persistent 24-hour cache for live collection (previously every view re-collected from scratch) with incremental merge of newly-found evidence<br>- Added a clearly-labelled, non-evidence-grounded fallback (Gemini) for spec/compatibility questions the review evidence doesn't cover, fired only when the assistant genuinely abstains<br>- Fixed the live YouTube collector's search query (was searching the bare product name; now biases toward "... review" and excludes Shorts at the search stage) |
| Milestones Achieved | - **1,164 unit tests passing**<br>- E5 (repeat) inter-annotator agreement **alpha 0.892** (floor 0.60)<br>- **A real, positive composite-validity result**: Trust Score vs. blind human judgement, Spearman ρ = **+0.422**, 95% CI [+0.178, +0.619], n=58 — reversing Entry 2's null finding<br>- **Weight refit now passes**: grid search out-of-fold ρ = +0.762 (vs. +0.477 baseline); ridge regression ρ = +0.726 (vs. +0.579 baseline); top/bottom-third separation p=0.0008 — all three tests Entry 2 reported as failed |
| Current Metrics | - Historical corpus unchanged: 330 products, 66,689 units (Amazon 52,000 · Flipkart 7,209 · YouTube 7,480)<br>- Live production path (separate from the historical corpus): Reddit and YouTube comments now genuinely live via the 24h cache; YouTube transcripts at 71/452 known review videos fetched, 37 usable (up from 40/23)<br>- f1 status: **live** (heuristic detector), not closed — see O1 below |
| **Headline result** | **The retraction was not the end of the story.** A repeat study, held to a stricter independence check than the original, found the Trust Score DOES correlate with blind human judgement, and that the shipped factor weights are demonstrably improvable on real data — the opposite conclusion from Entry 2, on a different, independently-verified annotation set, not a re-analysis of the same one. |
| Next Steps | - Re-run §6.5's error analysis against the verified E5 dataset (not yet done — the one statistical question from the original retraction still open)<br>- Decide whether to update production `DEFAULT_WEIGHTS` to the E15 refit allocation (a separate engineering decision from reporting that a better one exists)<br>- Corpus-scale rescore once transcript fetching completes (381 of 452 known videos remain)<br>- Final report and demo rehearsal |
| Risks & Issues | - The star-rating comparison (E6, the "comparison of record") still has fully overlapping intervals with the Trust Score — no difference demonstrated in either direction, reported honestly rather than as a win<br>- YouTube's public timedtext endpoint IP-rate-limits transcript fetching; one fetch attempt was stopped by a block and resumed later rather than forced through<br>- Annotators in the verified E5 repeat did not always see identical evidence packets (a packet-generation inconsistency, not an independence concern) |
| Decisions Made | - f1 **switched back on**, label-free, after the classifier's cross-domain failure was measured and disclosed (ROC-AUC 0.508, human-replicated, CI containing chance)<br>- Reddit and YouTube-transcript caching **added as a new persistent layer**, not folded into the historical corpus, to keep "what backs the offline validation" and "what the live dashboard just collected" from being conflated<br>- The AI-generated spec fallback is **never allowed to compete with real evidence** — it fires only on a genuine abstention, and is visually and structurally separated from the evidence-grounded answer |
| Signature | _________________ |
| Date | September 2026 |

---

## Technical Stack Summary

| Layer | Component | Status |
|-------|-----------|--------|
| Language | Python 3.13 | ✓ Active |
| Database | PostgreSQL + SQLAlchemy ORM | ✓ Active — now also backs a 24h live-collection cache (`src/db/collection_cache.py`), not just the historical corpus |
| ML - Sentiment | RoBERTa (twitter-roberta-base-sentiment) | ✓ Measured — 94.02% acc, ECE 0.0117 |
| ML - Fake Detection (original) | XGBoost on Ott | ⛔ **Built, then CLOSED** — 0.905 in-domain, 0.508 cross-domain (human-replicated, CI contains chance) |
| ML - Fake Detection (shipped) | Label-free heuristics (`heuristic_fabrication.py`) | ✓ **Live** — replaced the closed classifier, five signals combined by max() |
| ML - Identity Resolution | Character n-grams (`src/resolve/`) | ✓ Built — drives name resolution in the demo and API |
| ML - ABSA | Clause-level baseline over the sentiment model | ◑ Built + wired; 0.5385 on mixed-polarity sentences (fine-tuned variant reaches 0.6026 but ships as opt-in, not default) |
| YouTube Transcripts | `youtube-transcript-api` + passage extraction | ◑ Live; 71/452 known review videos fetched, 37 usable |
| AI Review Summary / Spec Fallback | Gemini (`gemini-3.5-flash-lite`) | ✓ Live — review summaries, and a labelled, non-evidence-grounded spec/compatibility fallback used only when the assistant abstains |
| Vector Store | ChromaDB (precomputed embeddings) | ✓ Active — `src/rag/` |
| API | FastAPI + Uvicorn | ✓ Active — `src/api/main.py` |
| Frontend | React + Vite | ✓ Active — `frontend/` |
| Testing | pytest | ✓ **1,164 tests** |

---

## Corpus Statistics

Two separate pools, reported separately rather than blended (see
`docs/methodology.md` §2.1/§2.4) — the historical corpus below has not
changed; it is what E5/E6/E15/E16 and every offline validation number in
this document is measured against.

**Static historical research corpus** (collected once, never re-fetched):
- **Total Units:** 66,689
- **Total Products:** 330
- **Scorable Products:** 289/330 (need ≥20 credible units)
- **f4-Eligible:** 84 (need ≥10 directional units in 2+ sources)
- **f3 computable:** 131 (need ≥10 YouTube units)
- **Sources:** Amazon 52,000 · Flipkart 7,209 · YouTube 7,480

**Live production path** (fetched on demand per product view, cached for
24h, no longer "Reddit 0 (blocked)" — resolved via OpenCLI, a documented
departure from the original sanctioned-API plan):
- Amazon.in, Reddit, YouTube comments, and YouTube transcripts all live
- YouTube transcripts specifically: 71 of 452 known review videos fetched,
  37 usable (up from an earlier 40/23 snapshot)

---

## Key Objectives Status

| Objective | Description | Status |
|-----------|-------------|--------|
| O1 | Authenticity: detect fake reviews | **Live**, not closed. The original supervised classifier failed cross-domain transfer (measured, disclosed, permanently disabled); replaced by five label-free heuristic signals (`heuristic_fabrication.py`), now scoring f1 in production |
| O2 | Credibility: assess reviewer reliability | Built. Computes for every product, but **structurally near-flat** — varies ~1.8 score points corpus-wide |
| O3 | Sponsorship: detect undisclosed promotion | **Built on ground truth** — YouTube's creator-declared paid-promotion flag, now cross-checked against creator transcripts' own spoken disclosure. Under-counts, because both signals are self-declared |
| O4 | Cross-platform agreement | Built. 84 products historically; the project's distinctive contribution. Per-factor validity against human judgement is the weakest of the six (ρ=+0.037, not significant) — see O4's validation status below |
| O4b | **Validation vs. human judgement** (added, not in the original six) | **Retracted, then genuinely redone.** Repeat study: ρ=+0.422, 95% CI [+0.087,+0.560], n=58, excluding zero — real signal, carried mainly by f5/f6. Weight refit (E15/E16) now passes; the star-rating comparison (E6) remains undecided (overlapping intervals) |
| O5 | Filtered assistant | Built. ChromaDB + hard metadata pre-filter + abstention + citations, still retrieval-grounded for the evidence-backed answer. Gemini is now configured and live for two adjacent features: an AI review summary, and a labelled, non-evidence-grounded spec/compatibility fallback used only on abstention |
| O6 | Explainable score + dashboard | Built and redesigned this term (navbar, per-factor quick-glance row, landing page). Score, CI, six contributions, evidence drill-through, refusal path |

---

### Entry 4 - November 2026

| Aspect | Details |
|--------|---------|
| Month | November 2026 |
| Project Status | **Revised Trust Score (v2) built as opt-in, pre-registered for a held-out test** |
| Key Activities | - Read the annotators' one-sentence reasons next to v1's per-factor breakdown and located two faults: off-topic Reddit threads counted as evidence, and Evidence Sufficiency was only an additive 12% term<br>- Built a topicality filter, calibrated without human labels on 173 products outside both annotation sets (E28)<br>- Turned sufficiency into a gate, `S = 100 · g · Σ w'f`, with no new fitted constant (E29)<br>- Ran label-free manipulation stress tests on 75 unrated products (E30)<br>- Registered H3 (amendment 2) before any held-out product was rated; 19 files hash-locked<br>- Revised the 6-page IEEE paper with the v2 results |
| Milestones Achieved | - v2 ρ = **+0.784** [+0.654, +0.870] vs v1 +0.422 (Δρ = +0.362, CI [+0.151, +0.591])<br>- v2 significantly beats the star rating (Δρ = +0.673) and review count (+0.170) |
| **Headline result** | Fixing what the explainable breakdown pointed to nearly doubled agreement with human ratings. **Exploratory**: v2 was designed on the same 58 products, so only H3 can confirm it. |
| Risks & Issues | - v2 does not beat its own gate alone (Δρ = −0.027, n.s.)<br>- A patient campaign of generic verified reviews raises v2 by +11.5 points (v1 +6.0)<br>- v2 refuses 11 of 58 products, including two YouTube-only phones |
| Decisions Made | - v2 ships **opt-in only** (`TRUTHIFIED_TRUST_MODEL=v2`); the default stays v1 because of the held-out freeze |
| Signature | _________________ |
| Date | November 2026 |

---

## What the validation found

*(Rewritten 2026-09-05. Entry 2 above reported a null result on an
annotation set later found to be fabricated — see the retraction notice at
the top of this document. This section now reports the verified 2026-09-02
repeat, which is what should be cited going forward.)*

The single most important outcome of the project, and it is now a
qualified positive:

| Measure | Result |
|---|---|
| Inter-annotator agreement (E5, repeat) | **alpha 0.892** — well clear of the 0.60 floor fixed in advance |
| Trust Score vs human judgement | **+0.422**, 95% CI [+0.178, +0.619] — excludes zero, n=58 |
| Average star rating vs human judgement | **+0.169**, 95% CI [-0.149, +0.478] — the comparison of record, fully overlapping with the Trust Score's interval: no difference demonstrated either way |
| E6 baselines | Three simpler alternatives (review count, f6 alone, equal weighting) post higher point estimates than the composite, but none statistically separates from it under the pre-registered overlap rule |
| Refusal gate | **Not testable on this sample** — only 2 of 60 products were refused (too few either way); a sample-composition fact, not a reversal of Entry 2's original refusal-gate finding |
| Weight refit (E15) | **Passes.** Out-of-fold ρ = +0.762, 95% CI [+0.635, +0.852], vs. a +0.477 baseline |
| Ridge regression (E16a) | **Passes.** Nested out-of-fold ρ = +0.726, 95% CI [+0.580, +0.830], vs. a +0.579 baseline |
| Top/bottom-third separation (E16b) | **Passes.** U=296.0, p=0.0008, median 43.3 vs. 57.5 |

Per-factor (n varies by factor): **f6 Evidence Sufficiency (+0.713) and f5
Temporal Consistency (+0.476)** both exclude zero and carry essentially all
of the composite result; f1–f4 do not individually clear significance, and
f1's point estimate is negative (counter-intuitive, flagged as worth a
dedicated follow-up rather than over-read at n=24). What remains
genuinely open: whether the score, as currently weighted and shipped,
beats the raw star rating (still undecided), and §6.5's per-product error
analysis, which has not yet been re-run against this verified dataset.

---

## Remaining Work

1. **Re-run §6.5's error analysis** against the verified E5 dataset — the
   one statistical question from the original retraction still open
2. **Decide on `DEFAULT_WEIGHTS`** — the E15 refit beats the shipped
   allocation on held-out data; adopting it in production is a separate
   engineering decision from reporting that a better one exists
3. **Corpus-scale transcript rescore** once fetching completes (381 of 452
   known videos remain, rate-limit-bounded)
4. **Final report** and **demo rehearsal**
5. **Run H3**: rate the 90 held-out products and test Trust Score v2 on them (pre-registered 2026-11-15)

Descoped, each with a stated reason: the recommendation engine (SRS cut
list; the live "compare with products you've looked up this session"
feature stands in its place), a generative chatbot beyond the two scoped
Gemini features above (RAG stays retrieval-grounded by design), and
scheduled refresh beyond the 24h cache (a "Could" requirement). Reddit is
**no longer descoped** — it went live via OpenCLI this term.

---

## Demo Readiness

- ✓ Sentiment analysis (measured)
- ✓ Trust Score with confidence interval and per-factor breakdown, **now with a real, verified human-validation result behind it**
- ✓ Refusal path for thin evidence — human agreement on it is currently untestable on the new sample (n=2 refused), not confirmed or disconfirmed
- ✓ React dashboard with evidence drill-through (redesigned this term)
- ✓ Evidence assistant with hard authenticity filter, plus a labelled AI spec/compatibility fallback on genuine abstention
- ✓ Live sources cached for 24h with incremental merge — a repeat product view is fast, not a full 30-90s re-collection
- ✓ CLI demo as an independent fallback path (`demo.py`)

Run: `python -m uvicorn src.api.main:app --port 8000` and `npm run dev` — see
`RUN_DASHBOARD.md`.

---

*Last Updated: 5 September 2026*
