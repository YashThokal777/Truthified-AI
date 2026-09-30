# E24 — Product Score: pre-registration

**Registered:** 2026-09-25, before any Product Score has been compared with any expert rating.
**Status:** registered, not run. The Product Score ships labelled *Experimental* until this has run.
**Code under test:** `src/intelligence/product_score.py` (weights, `PRIOR_K = 10`, bands as committed with this document).
**Analysis script:** `src/eval/e24_product_score.py` — it refuses to run unless this file's SHA-256 matches the hash locked inside it.

## 1. Question

Does the Product Score's **review-only part** agree with what professional reviewers conclude about the same products?

The full Product Score is **not** tested against expert ratings, because expert ratings are one of its inputs (35% of the weight). Testing it against them would be circular. The review-only part uses trusted-review sentiment, feature scores and trusted star rating, renormalised exactly as the live code does when expert ratings are missing. It never sees an expert rating, so the expert ratings are an independent reference for it.

## 2. Hypotheses

- **H1 (primary):** the Spearman correlation between the review-only Product Score and the mean expert rating is positive. The 95% bootstrap CI (2,000 resamples, seed 20260726) must have its lower bound > 0.
- **H2 (secondary):** the review-only Product Score tracks expert ratings at least as well as the raw star rating a shopper already sees. The raw rating is the mean of all Amazon star ratings, including the reviews the filters set aside. Reported as the paired bootstrap CI of ρ(review-only) − ρ(raw stars). H2 is supported only if that CI excludes zero on the positive side; overlap is reported as "no difference demonstrated".

## 3. Data

- **Products:** the E5 development set (`data/annotation/annotation_a.csv`, 60 products). Their evidence comes from the stored corpus (`src.data.audit._load_corpus`), so no live collection is needed.
- **The E19 held-out set (`data/annotation_heldout/`) is not used**, so its frozen protocol is untouched.
- **Expert ratings:** schema.org `reviewRating` values read by `src.collect.expert_reviews` from editorial review pages on the allowlist. A rating counts only if the page passed the same about-this-product checks the Research tab applies.
- **Collecting them:** this needs about 2 Google searches per product through the project owner's Chrome (OpenCLI). The script uses only cached lookups unless run with `--collect-experts`, and that flag is used only with the owner's explicit go-ahead.

**Inclusion rule, fixed now.** A product enters the primary analysis if:
- it has **at least 2 expert ratings**;
- its Trust Score is not refused; and
- its review-only Product Score is available **and reliable** (Trust band not Low).

**Minimum sample:** **n ≥ 25** products. Below that, the result is reported as *underpowered*, with no conclusion drawn in either direction.

## 4. Analysis

1. Compute the review-only Product Score, the mean expert rating (value / best × 100) and the raw star mean for every included product.
2. **H1:** ρ with 95% bootstrap CI.
3. **H2:** ρ for raw stars with 95% CI, and the paired bootstrap CI of the difference.
4. **Sensitivity:** each of the three review-only weights is multiplied by 0.8 and by 1.2, one at a time, then renormalised. Report ρ and its CI for all six variants.
   - H1 is called *robust* only if every variant's lower bound is also > 0.
5. Report everything in `data/eval/e24_product_score.json`, whatever it shows, together with this document's hash.

## 5. What is not allowed

- No change to the Product Score's weights, `PRIOR_K`, bands or inclusion rule on the basis of this data before the primary analysis has been run and reported.
- Any change made afterwards needs a new pre-registration, and must be tested on products not used here.
- Nothing here touches the Trust Score (`src/trust/`). `tests/test_trust_golden.py` pins its values.

## 6. What the outcomes mean

| Outcome | What we say |
|---|---|
| H1 supported, robust | "The review-only Product Score agrees with independent expert ratings (ρ = …, n = …)." The *Experimental* label may be reconsidered. |
| H1 supported, not robust | Agreement depends on the weight choice; stays *Experimental*. |
| H1 not supported | No evidence the review-based part tracks expert judgement; stays *Experimental*, and the Methodology page says so. |
| n < 25 | Underpowered; no conclusion; stays *Experimental*. |

## 7. Known limitations, stated in advance

- The E5 set is mostly older amazon.com-era products. Many will have few or no editorial reviews with machine-readable ratings, so n may fall short of 25.
- Expert ratings are one reference, not ground truth. Outlets differ in scale use and generosity.
- Spearman ρ tests rank agreement only, not whether the scores are on the same scale.
