# E19 protocol amendment 2: Trust Score v2 as a pre-registered secondary hypothesis

- **Registered:** 2026-11-15T15:42:50Z. The git commit that adds this file is the canonical record.
- **Held-out ratings at registration:** 0 of 90 filled in each of `data/annotation_heldout/annotation_{a,b,c}.csv`. No held-out rating had been seen when anything below was decided.
- **Amends:** `data/annotation_heldout/PROTOCOL_frozen_before_annotation.json` (frozen 2026-09-17T09:33:30Z). Amendment 1 (`docs/e19_amendment_1_f2_v2.md`, H2) stands unchanged.

## What this amendment does not change

- The frozen protocol's steps 1–3 (H1) run on the production system: `src.trust.score.compute_trust_score`, `credibility.CREDIBILITY_MODEL = "v1"`, no topicality filter.
- Rule 4 still applies. v2 is **opt-in code** (`TRUTHIFIED_TRUST_MODEL=v2`); the default is v1 and nothing in the v1 path was edited. `python -m src.eval.e21_f2_v2 --verify-lock` still passes.
- H3 is an additional analysis run alongside H1 and H2, not in place of them.

## H3

**Claim.** Trust Score v2 ranks the held-out products closer to human trust judgement than the production Trust Score (v1) does.

**Statistic.** Δρ = ρ(v2 raw score, human) − ρ(v1 Trust Score, human).
- ρ is Spearman's rank correlation.
- *human* is each product's mean 1–7 rating across the three annotators.
- Products are included only if all three annotators rated them and v1 issues a score (the same products H1 uses).
- The v2 value is `raw_score`: the gated score before v2's own refusal gate, so that both scores are compared on the same products.

**Procedure.** `python -m src.eval.e29_trust_v2 --heldout`.
- Paired percentile bootstrap that resamples products: `e17_paired_bootstrap._delta_ci`, `N_BOOT = 2000`, `SEED` from `src/trust/constants.py`, two-sided 95% interval.
- The script refuses to run if any locked file below has changed.

**Decision rule.**
- **Supported** if the 95% CI lower bound is above 0.
- **Refuted in the opposite direction** if the upper bound is below 0.
- **Otherwise inconclusive.**
- One hypothesis, so no multiple-comparison correction.

**Conditions.**
- H3 is run only after the frozen protocol's step 3 is complete.
- H3 is interpreted only if step 1 passes (Krippendorff's α ≥ 0.60).

**Reported descriptively, with no hypothesis attached:**
- ρ of v2 and of v1, each with its CI.
- Δρ of v2 against the star rating, review count and v2's own gate alone.
- How many held-out products v2's refusal gate declines, and their mean human rating against the scored products.

## What v2 is (locked)

Defined in `src/trust/score_v2.py` and `src/intelligence/topicality.py`.

1. **Topicality.** Cosine similarity between each unit and the product title (multilingual MiniLM, `embeddings.embedder()`).
   - A Reddit thread or YouTube video with at least 5 units and mean similarity below `tau_group = 0.245` is removed (`irrelevance_prob = 1.0`, reason `off_topic_thread`).
   - Every other Reddit or YouTube-comment unit gets `relevance_weight = sigmoid(a + b·similarity)`, `a = −1.4994`, `b = 5.898`. Marketplace reviews and transcripts keep 1.0.
2. **Gate.** `g = 1 − exp(−N_eff · mean_relevance / KAPPA)`, with v1's `N_eff` and `KAPPA = 50`.
3. **Score.** `S = 100 · g · Σ w'_i f_i` over the available quality factors f1–f5, with `DEFAULT_WEIGHTS` renormalised over those available.
4. **Reviewer credibility v2**, exactly as locked in amendment 1.
5. **Refusal gate** unchanged (fewer than 20 credible units, or fewer than 3 computable factors), now counted after the topicality filter.

**No human rating was used to set any constant.**
- `tau_group`, `a` and `b` come from `src/eval/e28_topicality.py`: 9,367 marketplace reviews of 173 products that are in neither annotation set, each paired with its own listing title (on-topic) and another product's title (off-topic). Balanced error at `tau_group` is 0.144.
- The factor weights, `KAPPA` and the refusal thresholds are v1's.

## Exploratory basis (not evidence for H3)

v2 was designed after reading the E5 annotators' justifications, on the same 58 products it is scored on below. About 81 scoring variants were looked at during design. An improvement on this set is therefore expected and is not confirmation.

E29 on the E5 set (`data/eval/e29_trust_v2.json`):

| Variant | ρ | 95% CI | Δρ vs v1 | 95% CI |
|---|---|---|---|---|
| v1 (shipped) | +0.422 | [+0.178, +0.619] | | |
| v1 + topic filter | +0.194 | [−0.059, +0.434] | −0.228 | [−0.468, +0.014] |
| v1 + gate | +0.710 | [+0.560, +0.817] | +0.288 | [+0.104, +0.492] |
| topic filter + gate | +0.762 | [+0.618, +0.852] | +0.340 | [+0.136, +0.562] |
| + soft relevance weight | +0.782 | [+0.647, +0.870] | +0.360 | [+0.150, +0.588] |
| **v2 (+ credibility v2)** | **+0.784** | [+0.654, +0.870] | **+0.362** | [+0.151, +0.591] |

- v2 against the star rating: Δρ = +0.673, CI [+0.329, +1.013], n = 46.
- v2 against review count: Δρ = +0.170, CI [+0.019, +0.349].
- v2 against v1's f6 alone: Δρ = +0.071, CI [−0.038, +0.188]. Not significant.
- v2 against its own gate alone (ρ = +0.811): Δρ = −0.027, CI [−0.096, +0.033]. Not significant: the gate carries the agreement and the quality factors add nothing measurable on this set.
- ρ stays between +0.764 and +0.805 for every `tau_group` from 0.15 to 0.35.
- v2's refusal gate declines 11 of the 58 (mean human rating 3.06, against 4.60 for the 47 it scores). On those 47, v2 ρ = +0.696 and v1 ρ = +0.446; Δρ = +0.251, CI [+0.044, +0.488].
- Component check on labels that played no part in calibration (`relevance_dev_set.csv`, 96 developer-labelled units): flagging irrelevant units goes from precision 1.000 / recall 0.559 (heuristics only) to precision 0.947 / recall 0.915 (topicality + heuristics).

Those results motivated this amendment. They are not the test.

## Locked files

SHA-256 hashes, with line endings normalised to LF:

| File | SHA-256 |
|---|---|
| `src/intelligence/topicality.py` | `9473efe0d05e113323e01f4b8a3bd203e9be75de634b8a1d03671305d3e56869` |
| `src/intelligence/topicality_calibration.json` | `249f254cec7229621fdeecd2cd4a577fe93aeea30fb4b012af391bcb6b10bbbc` |
| `src/trust/score_v2.py` | `e637d1acffc26aa37bcb3dab44e9ff9bb091dcf8b7cfa1ca7b376dacd24306f5` |
| `src/trust/score.py` | `98e6fc8455255aaa91a620dca4795f502c0f53386b71ca5137250b9191c4b5d5` |
| `src/trust/factors.py` | `e47bdc05045fcdbdcebef596f316a9ef130d8d5e27c052c5d832bd2b973822e2` |
| `src/trust/weights.py` | `8eb3cba752d7b21cfc4bf69138d10247ada496ae9ee573187a201b0f8d11218a` |
| `src/trust/constants.py` | `704a9e9678e6670d2e9a05a88b7f1057c70869d98c52b612cc3f73aadaab47ff` |
| `src/trust/bootstrap.py` | `847eaa942cb71c3f04361311dcbf28a28b9264076b38cf641dbc925745b5f927` |
| `src/intelligence/credibility.py` | `a88939bf8f831563286993b19d98e7c0b825664899b1fc6423201371f5c14c36` |
| `src/intelligence/credibility_ecdf.json` | `79faa63eb905c08e40ee09edcae42b5bf9ad4e622f09b57f18308cb6c2024740` |
| `src/intelligence/relevance.py` | `1e8ad377a3e15f80f2c86769060e1e6b65a47b9033702ef6bfa2e9cda3ce0556` |
| `src/intelligence/heuristic_fabrication.py` | `ca32f9bde6a114ab4c631169772bd4ddafef2e1d2ddf3b75d4d0e3770e217f1b` |
| `src/intelligence/informativeness.py` | `3f741e91d966536241b8ca6fa96575d028d0f8175946b6a0052a4a5fec051262` |
| `src/intelligence/sponsorship.py` | `35eaed93ed63969a88914aa6f4f0bf20d4ccb7f6855c0456f47f7a2ea51a7766` |
| `src/intelligence/embeddings.py` | `f9c0cdac564f20b018e8021b14ed7b6f6669e87d7f5f358018026c7f8e2554ca` |
| `src/preprocess/schema.py` | `ccc205067bae8e63b99c3a693b59b72e0ebf104e0e40a447227b167c29de953c` |
| `src/eval/e29_trust_v2.py` | `bb6d193aadaf50aad5ccecb76547b220daaaf44cb2d0b2e443f1e11eb50caae9` |
| `src/eval/e17_paired_bootstrap.py` | `7066a5ba0164b26736087b1e56d72e6bd66904d0b1c86fd4c6980fd7d5a8ee47` |
| `src/eval/score_annotation.py` | `d72c984bf7fedf1dec53ddcc68d8611213f9a2ae7270206c943af0d9252b6ac3` |

To verify the lock, run `python -m src.eval.e29_trust_v2 --verify-lock`.

## Deviations

- If any locked file changes before H3 is run, H3 is void as pre-registered. Any result computed after that must be reported as exploratory, with this note.
- A held-out product whose title is missing from `data/meta_cache.jsonl` is scored with the topicality step skipped (every relevance weight 1.0, nothing filtered), and is counted and reported.
- H3 requires the local embedder (`python -m src.intelligence.local_models --download`). Without it the topicality step is silently skipped and v2 reduces to gating alone; a run in that state is not H3 and must not be reported as it. Check that `n_off_topic` is non-zero for at least one product before reading the result.
