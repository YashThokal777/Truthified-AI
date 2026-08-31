# Truthified AI - Project Diary

## Project Information
**Institution:** G H Raisoni College of Engineering and Management, Pune
**Project:** Truthified AI - Cross-Platform Review Intelligence and Trust Assessment System
**Team:** Yash Thokal (C55) · Sudeep Wable (C29) · Pranjal Shinde (C65)
**Guide:** Mr. Goutham Elumalai, Asst. Prof., Dept. of IT
**Academic year:** 2026-27

---

> **⚠ RETRACTED, 2026-08-29.** Every entry below that cites the E5 human
> validation (Krippendorff's α = 0.648, the "refusal gate validated"
> finding, ρ = −0.110/−0.208) rests on an annotation set that was not
> actually produced by three independent human raters. The source files
> have been archived (`data/annotation/_archived_not_human_made/`) and
> real annotation is being redone. Entries are left as originally written
> below, as an honest record of what was believed and reported at each
> evaluation point, not corrected in place — do not cite the specific
> numbers below until this notice is lifted.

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
| Risks & Issues | - Reddit remains blocked by platform policy (HTTP 403 documented; not worked around)<br>- ABSA baseline is weak: 0.506 on mixed-polarity sentences<br>- f5's "what counts as normal arrival" is still an open modelling question |
| Decisions Made | - f1 **switched off** rather than reported at chance<br>- f3 rebuilt on ground truth rather than a classifier<br>- Weights **not refitted** — the CV refit failed its pre-registered bar<br>- Reddit not scraped, on compliance grounds |
| Signature | _________________ |
| Date | August 2026 |

---

## Technical Stack Summary

| Layer | Component | Status |
|-------|-----------|--------|
| Language | Python 3.13 | ✓ Active |
| Database | PostgreSQL + SQLAlchemy ORM | ✓ Active |
| ML - Sentiment | RoBERTa (twitter-roberta-base-sentiment) | ✓ Measured — 94.02% acc, ECE 0.0117 |
| ML - Fake Detection | XGBoost on Ott | ⛔ **Built, then CLOSED** — 0.550 on our corpus, 0.508 on human labels |
| ML - Identity Resolution | Character n-grams (`src/resolve/`) | ✓ Built — drives name resolution in the demo and API |
| ML - ABSA | Clause-level baseline over the sentiment model | ◑ Built + wired; 0.506 on mixed-polarity sentences |
| Vector Store | ChromaDB (precomputed embeddings) | ✓ Active — `src/rag/` |
| API | FastAPI + Uvicorn | ✓ Active — `src/api/main.py` |
| Frontend | React + Vite | ✓ Active — `frontend/` |
| Testing | pytest | ✓ **839 tests** |

---

## Corpus Statistics

- **Total Units:** 66,689
- **Total Products:** 330
- **Scorable Products:** 289/330 (need ≥20 credible units)
- **f4-Eligible:** 84 (need ≥10 directional units in 2+ sources)
- **f3 computable:** 131 (need ≥10 YouTube units)
- **Sources:** Amazon 52,000 · Flipkart 7,209 · YouTube 7,480 · Reddit 0 (blocked)

---

## Key Objectives Status

| Objective | Description | Status |
|-----------|-------------|--------|
| O1 | Authenticity: detect fake reviews | **Closed with a measured negative.** Three detectors built (Salminen, Ott, verified-purchase); none detects fabrication in electronics reviews. Reported as a finding |
| O2 | Credibility: assess reviewer reliability | Built. Computes for every product, but **structurally near-flat** — varies ~1.8 score points corpus-wide |
| O3 | Sponsorship: detect undisclosed promotion | **Built on ground truth** — YouTube's creator-declared paid-promotion flag. Under-counts, because the flag is self-declared |
| O4 | Cross-platform agreement | Built. 84 products. The project's distinctive contribution |
| O5 | Filtered assistant | Built. ChromaDB + hard metadata pre-filter + abstention + citations. Retrieval-grounded, not generative (no LLM key) |
| O6 | Explainable score + dashboard | Built. Score, CI, six contributions, evidence drill-through, refusal path |

---

## What the validation found

The single most important outcome of the project, and it is a negative:

| Measure | Result |
|---|---|
| Inter-annotator agreement (E5) | **alpha 0.648** — clears the 0.60 floor fixed in advance |
| Trust Score vs human judgement | **-0.110**, 95% CI [-0.413, +0.221] |
| Average star rating vs human judgement | **-0.208** — the simple baseline fails too |
| E6 baselines | **No baseline separated from any other.** Every interval overlaps |
| Refusal gate | **Validated.** +1.31, CI [+0.57, +2.09], excludes zero |
| Weight refit (E15) | **Failed** its pre-registered out-of-fold bar; the synthetic weights stand |

The composite fails while f2+f5+f6 together reach +0.32 — f3 and f4 pull against
them. That is exploratory (four subsets compared after seeing the data) and is
reported as a hypothesis, not a result.

---

## Remaining Work

1. **Final report** — the outstanding deliverable
2. **Demo rehearsal**

Descoped, each with a stated reason: Reddit (platform policy), the
recommendation engine (SRS cut list), a generative chatbot (no LLM key), and
scheduled refresh (a "Could" requirement).

---

## Demo Readiness

- ✓ Sentiment analysis (measured)
- ✓ Trust Score with confidence interval and per-factor breakdown
- ✓ Refusal path for thin evidence — **validated against human judgement**
- ✓ React dashboard with evidence drill-through
- ✓ Evidence assistant with hard authenticity filter
- ✓ CLI demo as an independent fallback path (`demo.py`)

Run: `python -m uvicorn src.api.main:app --port 8000` and `npm run dev` — see
`RUN_DASHBOARD.md`.

---

*Last Updated: 9 August 2026*
