# Trust Score v2: what changed and what it measured

**Date:** 2026-11-15
**Status:** opt-in (`TRUTHIFIED_TRUST_MODEL=v2`). The default score is still v1, because the E19 held-out protocol freezes it. v2's result below is **exploratory**; its confirmatory test is H3 in `docs/e19_amendment_2_trust_v2.md`.

Raw numbers live in `data/eval/e28_topicality.json`, `data/eval/e29_trust_v2.json` and `data/eval/trust_v2_e5_scores.json`. If this file and those files disagree, the JSON files are right.

## Headline

On the 58 human-rated E5 products, agreement with the mean human rating (Spearman ρ):

| Score | ρ | 95% CI |
|---|---|---|
| v1 (shipped) | +0.422 | [+0.178, +0.619] |
| **v2** | **+0.784** | [+0.654, +0.870] |

Paired difference v2 − v1: Δρ = **+0.362**, CI [+0.151, +0.591].

## What was wrong with v1

Found by reading the E5 annotators' one-sentence reasons next to the per-factor breakdown.

1. **Off-topic evidence counted as evidence.** Reddit search pulled in whole threads about something else, and Reddit carries the highest source weight. Example: `B071CMGRLL` (silicone skins for a security camera) had 104 Reddit units, all from skincare and beauty subreddits; 62 of them were in the credible set.
2. **Evidence Sufficiency was an additive 12% term.** A product with three on-topic reviews could score 60+ because the other factors, computed on those three reviews, looked fine.
3. **Reviewer Credibility was flat by construction** (already known; fixed by credibility v2 in E21).

## What v2 does

| Change | Where | How its constants were set |
|---|---|---|
| Remove off-topic threads and videos; give Reddit and YouTube-comment units a relevance weight | `src/intelligence/topicality.py` | E28: 9,367 marketplace reviews of 173 products in neither annotation set, each paired with its own title (on-topic) and another product's title (off-topic). No human label. |
| Sufficiency as a gate: `S = 100 · g · Σ w'ᵢ fᵢ` | `src/trust/score_v2.py` | No new constant. `g` uses v1's `N_eff` and `KAPPA`; weights are v1's. |
| Reviewer credibility v2 | `src/intelligence/credibility.py` | Unchanged from E21 / amendment 1. |

No constant in v2 was fitted to a human rating. The breakdown stays exact (`g · w'ᵢ · fᵢ` sums to the score) and the score stays in [0, 100].

## Each change on its own

| Variant | ρ | Δρ vs v1 | 95% CI of Δρ |
|---|---|---|---|
| v1 + topic filter | +0.194 | −0.228 | [−0.468, +0.014] |
| v1 + gate | +0.710 | +0.288 | [+0.104, +0.492] |
| topic filter + gate | +0.762 | +0.340 | [+0.136, +0.562] |
| + soft relevance weight | +0.782 | +0.360 | [+0.150, +0.588] |
| v2 (+ credibility v2) | +0.784 | +0.362 | [+0.151, +0.591] |

- The gate supplies most of the gain.
- The topic filter **alone lowers** agreement. 28 products lose a factor (usually f4 or f5) once off-topic units go, and v1's additive rule moves that weight onto f1, which is near 1.0 for every product, so thin products score higher. The filter only helps together with the gate.

## v2 against the other comparisons

| Compared with | Δρ | 95% CI | Significant |
|---|---|---|---|
| Star rating (n = 46) | +0.673 | [+0.329, +1.013] | yes |
| Review count | +0.170 | [+0.019, +0.349] | yes |
| v1's f6 alone | +0.071 | [−0.038, +0.188] | no |
| v2's own gate alone (ρ = +0.811) | −0.027 | [−0.096, +0.033] | no |

## What is still weak

- **The gate carries the agreement.** v2 does not beat its own gate alone, so f1–f5 add no measurable agreement on this set. v2 is better at measuring how much usable evidence exists, not yet at judging its quality.
- **f1 Authenticity is still wrong-signed** (ρ = −0.42). v2 does not touch it.
- **v2 refuses more.** 11 of the 58 products fall below 20 on-topic credible units and are declined (mean human rating 3.06, against 4.60 for the 47 scored). On the 47 scored, v2 ρ = +0.696 and v1 ρ = +0.446 (Δρ = +0.251, CI [+0.044, +0.488]). Two YouTube-only phones lose every unit, because short comments under an on-topic video score low against the title.
- **More gameable by volume than v1.** v1 capped sufficiency at 12% so bought reviews could not move the score much. Under v2, bought reviews can lift a thin product up to whatever f1–f5 allow.
- **Exploratory.** v2 was designed on these 58 products, after about 81 scoring variants were looked at. Only H3 on the 90 held-out products can confirm it.

## Checks that do not depend on the E5 ratings

- **Threshold sensitivity:** ρ stays between +0.764 and +0.805 for every `tau_group` from 0.15 to 0.35 (the calibrated value is 0.245).
- **Relevance dev set** (96 units the developer labelled before topicality existed): flagging irrelevant units goes from precision 1.000 / recall 0.559 to precision 0.947 / recall 0.915.
- **v1 replication:** v1 recomputed inside E29 matches the stored E5 scores exactly (max difference 0.0).

## Manipulation stress tests (E30)

Agreement with 58 ratings cannot say whether a score can be pushed around. E30 tampers with the evidence of 75 products **nobody rated**, in four known ways, and measures the change in score. No human label is involved: the manipulation is the ground truth. All injected text is real text from other products. Results: `data/eval/e30_stress_tests.json`.

| Manipulation | A sound score should | v1 mean change [95% CI] | v2 mean change [95% CI] |
|---|---|---|---|
| A1 Off-topic thread added (half the product's size) | not rise | +0.7 [−0.6, +2.0] | **+0.3** [+0.1, +0.5] |
| A2 Burst of near-identical five-star reviews in 3 days | fall | **−3.8** [−4.8, −2.7] | −3.0 [−4.6, −1.3] |
| A3 Patient campaign: distinct generic verified five-star reviews spread over time | not rise | **+6.0** [+4.6, +7.5] | +11.5 [+9.3, +13.7] |
| A4 Three quarters of the evidence removed | fall | +0.6 [−0.8, +2.0] | **−21.9** [−23.9, −19.8] |

- **A1:** v1 rises by more than a point for 51% of products; v2 for 12%.
- **A4:** v1 does not register losing 75% of the evidence (it rises for 48% of products). v2 falls for every product.
- **A2:** both fall by a similar amount.
- **A3 is the open weakness, and v2 is worse.** Reviews spread evenly over the date range make arrivals look smoother, so f5 (Temporal Consistency) goes up by about 0.20, and nothing counters it. Weighting generic marketplace reviews down by their relevance (the `v2_all` diagnostic) only reduces the rise to +9.9.

## Content-quality signals that did not help (null result)

Three signals taken from the annotation rubric were tested as extra quality factors on the E5 set, on top of v2's gate (15 further variants; none adopted, v2 unchanged):

| Signal | What it measures | Partial ρ given the gate | Gate × signal vs gate alone |
|---|---|---|---|
| Specificity | how well a unit identifies its own product against 236 other titles | +0.32 | +0.022, CI [−0.046, +0.098] |
| Independence | 1 − mean nearest-neighbour similarity between units | −0.32 | −0.055, CI [−0.133, +0.035] |
| Balance | entropy of positive vs negative sentiment | −0.10 | −0.061, CI [−0.171, +0.064] |

None is significant. With 58 products a quality factor would need to add roughly 0.1 in ρ to be detectable, so this set cannot show whether v2's quality factors can be improved. That question needs the held-out ratings or a larger rated set.

## How to reproduce

```
python -m src.intelligence.local_models --download
python -m src.eval.e28_topicality --check
python -m src.eval.e29_trust_v2
python -m src.eval.e29_trust_v2 --verify-lock
python -m src.eval.e30_stress_tests
python -m pytest tests/test_trust_v2.py tests/test_e30_stress.py
```

`python -m src.eval.e28_topicality` without `--check` refits the calibration and rewrites `topicality_calibration.json`, which is a locked file: doing that voids H3.

To serve v2 in the dashboard, start the API with `TRUTHIFIED_TRUST_MODEL=v2`. Check the demo products first: v2 declines products whose evidence is mostly short YouTube comments.
