# E19 protocol amendment 1: f2 v2 as a pre-registered secondary hypothesis

- **Registered:** 2026-09-22T11:28:36Z. The git commit that adds this file is the canonical record.
- **Held-out ratings at registration:** 0 of 90 filled in each of `data/annotation_heldout/annotation_{a,b,c}.csv`. No held-out rating had been seen when anything below was decided.
- **Amends:** `data/annotation_heldout/PROTOCOL_frozen_before_annotation.json` (frozen 2026-09-17T09:33:30Z).

## What this amendment does not change

The frozen protocol stands exactly as written:
- Its analysis steps 1–3 (H1) run on the production system, with `credibility.CREDIBILITY_MODEL = "v1"`.
- Its rule 4 still applies: no weight, threshold or factor-definition change to production until step 3 is complete.
- f2 v2 is **opt-in code**. It is not a production change, and H2 is an additional analysis run alongside H1, not in place of it.

## H2

**Claim.** f2 computed with v2 ranks the held-out products closer to human trust judgement than production f2 (v1) does.

**Statistic.** Δρ = ρ(f2_v2, human) − ρ(f2_v1, human).
- ρ is Spearman's rank correlation.
- *human* is each product's mean 1–7 rating across the three annotators.
- Products are included only if all three annotators rated them and f2 is available under both models.

**Procedure.** `python -m src.eval.e21_f2_v2 --heldout`.
- It computes Δρ with a paired percentile bootstrap that resamples products: `e17_paired_bootstrap._delta_ci`, `N_BOOT = 2000`, `SEED` from `src/trust/constants.py`, two-sided 95% interval.
- The script refuses to run if any locked file below has changed.

**Decision rule.**
- **Supported** if the 95% CI lower bound is above 0.
- **Refuted in the opposite direction** if the upper bound is below 0.
- **Otherwise inconclusive.**
- A single hypothesis, so no multiple-comparison correction.

**Conditions.**
- H2 is run only after the frozen protocol's step 3 is complete.
- H2 is interpreted only if step 1 passes (Krippendorff's α ≥ 0.60).

**Reported descriptively, with no hypothesis attached:**
- ρ of f2_v2 alone, with its CI.
- The Trust Score's Δρ when v2 is substituted for v1. This is expected to be near zero, because f2 is a small share of the score; on E5 it was +0.002, CI [−0.027, +0.034]. No claim is made on it.

## What v2 is (locked)

Defined in `src/intelligence/credibility.py`, v2 section:

1. **No shrinkage.** c(u) is the plain weighted mean of the signals present, with weights renormalised over those present.
2. **Confidence scales the vote, not the value.** Each author's vote in f2 is scaled by k = n / (n + M), where n is the author's signal count. M_CONFIDENCE = 2, the 25th percentile of n across the 72,720-unit corpus.
3. **Platform-relative scaling.** Amazon helpful votes and YouTube comment likes go through that platform's own mid-rank empirical CDF, using the tables in `credibility_ecdf.json`. Account age and karma keep v1's log scaling.
4. **Review depth.** The informativeness tier is scored high 1.0, moderate 0.5, low 0.0.
5. **Weights:**
   - Amazon: verified 0.35, helpful 0.25, depth 0.15
   - YouTube: age 0.25, likes 0.25, depth 0.20
   - Reddit: age 0.35, karma 0.35, depth 0.30
   - Flipkart: depth 1.0
6. **No mean-centering.** Decided 2026-09-22, before registration. The old f2 mean (0.476) is an artifact of v1's shrinkage and ceiling, not a reference level, and a constant shift cannot change f2's ρ.

No human rating was used to set any of these. The weights are argued, not fitted.

## Exploratory basis (not evidence for H2)

E21 on the E5 set (58 products, the same set used to check every earlier change):
- f2 ρ went from −0.227 (v1) to +0.084 (v2).
- Δρ = +0.31, 95% CI [+0.08, +0.55].
- Product-level spread (sd) went from 0.021 to 0.064.

That result motivated this amendment. It is not the test.

## Locked files

SHA-256 hashes, with line endings normalised to LF:

| File | SHA-256 |
|---|---|
| `src/intelligence/credibility.py` | `a88939bf8f831563286993b19d98e7c0b825664899b1fc6423201371f5c14c36` |
| `src/intelligence/credibility_ecdf.json` | `79faa63eb905c08e40ee09edcae42b5bf9ad4e622f09b57f18308cb6c2024740` |
| `src/intelligence/informativeness.py` | `3f741e91d966536241b8ca6fa96575d028d0f8175946b6a0052a4a5fec051262` |
| `src/intelligence/heuristic_fabrication.py` | `ca32f9bde6a114ab4c631169772bd4ddafef2e1d2ddf3b75d4d0e3770e217f1b` |
| `src/trust/factors.py` | `e47bdc05045fcdbdcebef596f316a9ef130d8d5e27c052c5d832bd2b973822e2` |
| `src/preprocess/schema.py` | `ccc205067bae8e63b99c3a693b59b72e0ebf104e0e40a447227b167c29de953c` |
| `src/eval/e21_f2_v2.py` | `6253d808eee16570c37d0fc62c80def749a2a5b2cb889a3dafadcb5d94a78452` |
| `src/eval/e17_paired_bootstrap.py` | `7066a5ba0164b26736087b1e56d72e6bd66904d0b1c86fd4c6980fd7d5a8ee47` |
| `src/eval/score_annotation.py` | `d72c984bf7fedf1dec53ddcc68d8611213f9a2ae7270206c943af0d9252b6ac3` |

To verify the lock, run `python -m src.eval.e21_f2_v2 --verify-lock`.

`heuristic_fabrication.py` and `informativeness.py` are locked here because v2's depth signal reads them. The f1 threshold changes fitted in E20 (`data/eval/e20_f1_label_free.json`) therefore cannot be applied before H2 is run, as well as before H1.

## Deviations

- If any locked file changes before H2 is run, H2 is void as pre-registered. Any result computed after that must be reported as exploratory, with this note.
- Products dropped because f2 is unavailable under either model are counted and reported, not replaced.
