# Truthified AI — Design Documentation

Working design docs for the final-year project. The full prose version (problem
statement, concept explanations, evaluation protocol, SRS) lives in Notion:
**Truthified AI (TRF AI) — Technical Design & Requirements (v1.0)**.

These files are the working reference kept in the repo, version-controlled, so the
maths and the data contracts travel with the code.

| File | Contents |
|---|---|
| `trust_score_spec.md` | The complete Trust Score maths: all six factors, every constant with its derivation, worked examples, weight fitting, bootstrap CI. **The coding reference.** |
| `datasets.md` | Every dataset and API: row counts, column names, types, licences, download links, quota arithmetic, timestamp handling |
| `schema.sql` | PostgreSQL DDL for the 9-table normalised schema |
| `trust_v2_results.md` | Trust Score v2 (opt-in): what changed, ablation, comparisons, E30 manipulation tests, what is still weak. Exploratory; confirmatory test is H3 |
| `e19_amendment_2_trust_v2.md` | Pre-registration of H3 (v2 on the 90 held-out products) and the hash lock on 19 files |
| `verify_trust_math.py` | Runnable verification of every number quoted in `trust_score_spec.md`. Exits non-zero on any mismatch |
| `figures/` | Paper figures — concept, flow and architecture diagrams as `.svg`, `.pdf` and 300dpi `.png` |
| `reference/` | Source and submitted documents kept for the record, not for editing: `datasets.pdf`, `reddit_research_proposal.pdf` (the PDF of the root `reddit_research_proposal.md` sent to Reddit), `Truthified_AI_Copyright_Work.docx` |

## Verify the maths

```bash
python docs/verify_trust_math.py
```

Requires only numpy. Should print `All checks passed.` — 90+ assertions covering the
lambda rubric, JSD compression, f4 mapping, burstiness, f6 saturation, Kish N_eff,
credibility shrinkage, entropy weighting including the f6 trap, single-source
renormalisation, both worked examples, the two-level bootstrap, the band rule, and
the five behavioural sanity checks.

## Three things this design changes about the synopsis

1. **`f4 = 1 - JSD` is far too flat.** Amazon at 70% positive vs Reddit at 40% gives
   JSD = 0.075, so `1 - JSD = 0.925` — reading "almost perfect agreement" for an
   obvious contradiction. Use the JS *distance* (square root) with exponential
   decay: `f4 = exp(-d_bar / 0.35)`.

2. **Entropy weighting over all six factors makes the score a review counter.**
   `f6` (Evidence Sufficiency) has the widest spread across products, so it takes
   ~44% of the weight. Entropy-weight `f1..f5` only, fix `w6 = 0.12`, bound all
   weights to [0.10, 0.25].

3. **The confidence interval as currently coded is meaningless.** `src/trust/score.py`
   re-draws the random placeholder `phi` inside every bootstrap iteration, so the
   interval measures the RNG. And resampling units alone gives a 1.32-point interval
   on a 140-review product, which is not believable — independent per-unit error
   averages away. Use a two-level bootstrap with one shared logit offset per
   iteration.

## Priority fixes in the current code

| # | File | Fix |
|---|---|---|
| 1 | `trust/score.py` | Compute `phi` once, outside the bootstrap loop |
| 2 | `trust/score.py` | Seed with `np.random.default_rng(20260726)` |
| 3 | `trust/score.py` | Stratify bootstrap resampling by source |
| 4 | `trust/score.py` | Load weights from `weight_versions`; renormalise over available factors |
| 5 | `db/models.py` | `sentiment_scores` → JSONB; split analysis into `unit_analysis` |
| 6 | `intelligence/sentiment.py` | Tweet-domain model on product reviews — evaluate 3 candidates on the gold set |
| 7 | `collect/amazon_loader.py` | 50×20 caps are below `N_MIN`, so **every** cached product would be refused. Raise to 300 products × up to 300 reviews |

Items 1–4 are one afternoon and fix the most attackable part of the implementation.

## Reading order

1. Notion `01 · Problem Statement & Objectives` — what is being built and why
2. Notion `02 · Core Concepts in Easy English` — embeddings, JSD, bootstrap, entropy weighting
3. `trust_score_spec.md` — the maths
4. `datasets.md` — the data
5. Notion `05 · Training Plan` — what gets trained and how
6. Notion `06 · Evaluation Plan` — E1–E9 and the annotation rubric
7. Notion `07 · SRS` — requirements, schema, risks
