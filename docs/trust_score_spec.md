# Trust Score — Implementation Spec (v1.0)

Coding reference for `src/trust/`. Prose explanations and worked reasoning live in
Notion → *Truthified AI — Technical Design & Requirements*. This file is the part you
keep open while writing code.

Every number here was computed and verified by `docs/verify_trust_math.py`.

---

## 1. Notation

Product `p`, opinion unit set `R(p)`. Per unit `u`:

| Symbol | Meaning | Range | Source |
|---|---|---|---|
| `s(u)` | source | amazon / reddit / youtube | collector |
| `P_u` | sentiment distribution (pos, neu, neg) | sums to 1 | RoBERTa + softmax |
| `phi(u)` | P(fabricated) | [0,1] | XGBoost, calibrated |
| `sigma(u)` | P(undisclosed promotion) | [0,1] | lexicon + Gemini, calibrated |
| `c(u)` | author credibility | [0,1] | rubric + shrinkage |

```
TS(p) = 100 * sum_i w_i * f_i(p)      sum w_i = 1,  f_i in [0,1]
```

---

## 2. Constants

```python
SEED = 20260726

LAMBDA = {"amazon": 0.500, "youtube": 0.563,
          "youtube_transcript": 0.906,   # 0.719 when the creator disclosed
          "reddit": 1.000}

TAU_FAB   = 0.50    # credible-subset fabrication cut  (F1-optimal on calib split)
TAU_RET   = 0.30    # RAG retrieval cut  (smallest tau with precision(genuine) >= 0.95)
TAU_PROMO = 0.50    # promotional cut
TAU_RELEVANCE = 0.50  # credible-subset relevance cut  (unfitted, see relevance.py)

N_MIN     = 20      # credible units required to issue any score
N_SRC     = 10      # units required for a source to form a distribution
D0        = 0.35    # JS-distance decay constant in f4
KAPPA     = 50.0    # evidence saturation in f6  (f6 = 0.5 at N_eff ~= 35)
K_SHRINK  = 5       # credibility shrinkage pseudo-counts
W_FLOOR   = 0.10
W_CEIL    = 0.25
W6_FIXED  = 0.12    # f6 deliberately excluded from entropy weighting
B_BOOT    = 2000
SIGMA_CAL = 0.68    # shared calibration bias, logit scale — FITTED 2026-08-03 (E10)
CI_MAX    = 25.0    # hide the number if the interval is wider than this
SIM_MATCH = 0.82    # cosine, product identity
SIM_DUP   = 0.95    # cosine, near-duplicate
```

### lambda_s derivation (M/V/T rubric)

```
raw_s  = [ (1 - M_s) + V_s + T_s ] / 3
lambda = 0.5 + 0.5 * (raw - min raw) / (max raw - min raw)
```

| Source | M | V | T | raw | lambda |
|---|---|---|---|---|---|
| amazon | 1.00 | 0.70 | 0.30 | 0.3333 | 0.500 |
| youtube (comments) | 0.70 | 0.40 | 0.50 | 0.4000 | 0.563 |
| youtube_transcript, disclosed | 1.00 | 0.80 | 0.90 | 0.5667 | 0.719 |
| youtube_transcript, clean | 0.40 | 0.80 | 0.90 | 0.7667 | 0.906 |
| reddit | 0.30 | 0.90 | 1.00 | 0.8667 | 1.000 |

M = monetary incentive to manipulate, V = verification signals available,
T = author-history traceability. One Reddit comment carries the weight of two
Amazon reviews inside factor means.

**YouTube is two sources, not one.** `youtube_transcript` is the creator's own
spoken review (primary product evidence); `youtube` is the audience commenting
underneath it (secondary community evidence, and only after the relevance
filter). A transcript scores high on V (on the record, on camera, under their
own name) and T (a channel is a full public review history), which is why it
outranks an anonymous marketplace account. M stays at 0.40 rather than lower
because affiliate income and future deals are still incentives; it rises to
1.00 once a commercial relationship is disclosed, discounting that evidence to
0.719 rather than discarding it.

These three M/V/T values are **judgement calls, like every other row here** —
argued and documented, but not measured, and the paper must say so.

**Cross-platform independence.** For f4 and for `single_source`,
`youtube_transcript` folds back into `youtube` (`factors.platform_of`). A video
and its own comment section are one platform and one self-selected audience;
counting them as two would manufacture corroboration out of a single source
talking to itself. The per-source counts shown in the UI keep them separate,
because there the distinction is the point.

### Two unit weights — do not confuse

```python
omega_lambda = LAMBDA[u.source]                          # f1 ONLY
omega        = LAMBDA[u.source] * (1 - u.fabrication_prob)  # f2,f3,f5,f6, distributions
```

`f1` measures the fabricated share, so weighting it by `(1-phi)` would use `phi` to
weight `phi`. Circular, and it biases `f1` upward.

---

## 3. Credible subset

```python
C = [u for u in R if u.fabrication_prob <= TAU_FAB
                  and u.promo_prob <= TAU_PROMO
                  and u.irrelevance_prob <= TAU_RELEVANCE]
```

`f1` is computed over **all** of `R`, not over `C`. Dropping the suspicious units
first and then measuring the fabricated share of the remainder gives a high `f1`
for every product.

`irrelevance_prob` (`src/intelligence/relevance.py`) flags units that are not
opinions about USING the product at all -- a YouTube comment thanking the
tutorial's creator, a bare "does this work with X?" question, an off-topic
remark that happens to sit under the same video. Motivated by E17's error
analysis (data/eval/e17_error_analysis.json), which found the Trust Score's
worst over-trusting failures were exactly this: non-opinions scored as if
they were reviews. Four heuristic signals (video/creator address, donation/
meta-commentary, bare question, no product vocabulary in a long non-Amazon
unit), combined by `max()` -- not Dawid-Skene, despite that combiner's use
for f1, because it measured WORSE on this module's own dev set (see its
docstring for the diagnosis: a real 44% no-signal-visibility gap misleads
EM's prior estimate). Like `fabrication_prob`/`promo_prob`, a unit no signal
could evaluate is kept (`irrelevance_prob = None`), never excluded on absence
of evidence.

---

## 4. The six factors

### f1 Authenticity

```
f1 = 1 - sum_R( lambda * phi ) / sum_R( lambda )
```

Hand check — 3 units:

| u | source | lambda | phi | lambda*phi |
|---|---|---|---|---|
| 1 | amazon | 0.50 | 0.10 | 0.050 |
| 2 | amazon | 0.50 | 0.80 | 0.400 |
| 3 | reddit | 1.00 | 0.12 | 0.120 |
| | | **2.00** | | **0.570** |

`weighted mean phi = 0.570/2.00 = 0.285` → `f1 = 0.715`
(unweighted would be 0.340 → 0.660)

### f2 Reviewer Credibility

Per-source raw credibility, `g(x, cap) = log(1+x)/log(1+cap)` clipped to 1:

```
reddit  : 0.35*g(age_days,1825) + 0.35*g(karma,10000)
        + 0.15*subreddit_diversity + 0.15*(1 - posting_rate_anomaly)
amazon  : 0.40*verified_purchase + 0.25*g(n_reviews,50)
        + 0.20*g(helpful_vote,100) + 0.15*(1 - rating_extremity)
youtube : 0.50*g(channel_age,1825) + 0.30*g(likes,50) + 0.20*has_custom_name
```

Shrinkage toward a neutral prior — this is the part that makes it defensible:

```
c = (n_signals * c_raw + K_SHRINK * 0.5) / (n_signals + K_SHRINK)
```

| n_signals | c_raw | c |
|---|---|---|
| 1 | 0.95 | **0.575** |
| 5 | 0.90 | 0.700 |
| 30 | 0.90 | 0.843 |
| 1 | 0.10 | 0.433 |
| 20 | 0.10 | 0.180 |

An author we know almost nothing about cannot look highly credible — and cannot be
condemned either.

Aggregate per author, then cap, so one prolific author does not get 30 votes:

```
omega_a = min( sum_{u: author(u)=a} omega(u),  5 * median(omega) )
f2      = sum_a omega_a * c_a / sum_a omega_a
```

### f3 Sponsorship Independence

```
sigma(u) = P(promotional | text) * (1 - disclosed(u))
f3       = 1 - sum_C( omega * sigma ) / sum_C( omega )
```

Separate rule: any unit with `P(promotional) > 0.5` is excluded from the source
sentiment distributions and from RAG retrieval **whether or not it disclosed**.
Disclosure fixes honesty, not commercial independence.

| Case | P(promo) | disclosed | sigma | hurts f3? | in distribution? |
|---|---|---|---|---|---|
| ordinary | 0.04 | 0 | 0.04 | negligibly | yes |
| disclosed sponsorship | 0.95 | 1 | 0.00 | **no** | **no** |
| undisclosed sponsorship | 0.88 | 0 | 0.88 | **yes** | **no** |

Gemini returns a 5-point ordinal, not a probability, mapped
`{0.05, 0.25, 0.50, 0.75, 0.95}` then corrected by isotonic regression fitted on
300 hand-labelled units.

### f4 Cross-Platform Agreement

```
Q_s = ( sum_u omega(u) P_u(pos), sum_u omega(u) P_u(neg) ), normalised
      (only sources with effective directional units >= N_SRC)

d_raw    = sqrt( JSD(Q_a, Q_b) )                     per source pair
d_excess = max(0, d_raw - baseline(a, b))            per source pair
d_bar    = mean over source pairs of d_excess
f4       = exp( -d_bar / D0 )
```

**TWO-BIN, NOT THREE-BIN.** `Q_s` is the direction distribution (positive vs.
negative only) computed over each unit's *expressed* sentiment mass — neutral
mass abstains rather than counting as a third position. Measured on 46
products (2026-07-28): the two platforms' neutral rates correlate -0.032 across
products (amazon mean 0.159, youtube mean 0.478) — a platform-level constant,
not a product property. Left as a three-bin distribution, JSD scores "one
source is just quieter" as disagreement it never expressed. `source_sentiment_
distributions` (three-bin) still exists for reporting; `f4` itself is computed
on `source_direction_distributions`.

**BASELINE-CALIBRATED, NOT RAW.** Even two sources that agree perfectly about a
product show nonzero `d_raw` from platform-level selection effects alone — a
purchase-gated marketplace reads structurally more positive than an open
comment section, independent of the product. Measured on the 84 f4-eligible
products (of 111) in the historical amazon/flipkart/youtube research corpus
(2026-08-27):

```
amazon   direction dist: pos=0.768 neg=0.232  (n=74 products)
flipkart direction dist: pos=0.775 neg=0.225  (n=10 products)
youtube  direction dist: pos=0.668 neg=0.332  (n=84 products)

baseline(amazon, youtube)   = JSD-distance(amazon, youtube)   = 0.0938
baseline(flipkart, youtube) = JSD-distance(flipkart, youtube) = 0.1014
```

Real product-level signal is not being erased here: positive-share correlates
across the 74 matched amazon/youtube products at Pearson 0.365 (Spearman
0.335, p=0.0035) — this is not the near-zero-correlation platform-constant
case the neutral rate was. What's subtracted is the ~0.10 mean gap riding on
top of that correlation. Confirmed live: this shifts every product's f4
(median 0.684 → 0.895 on that corpus) while preserving rank order almost
exactly (Spearman rho 0.98 against the uncalibrated values) — a ceiling-effect
correction, not a re-ranking, and (being a near-monotonic rescaling) not by
itself expected to move a Spearman-based validation figure much.

`baseline(a, b)` is looked up per unordered source pair
(`F4_BASELINE_PAIR_DISTANCE`, `src/trust/constants.py`) and defaults to 0.0 —
no correction — for any pair not yet measured. **Reddit is not yet measured**:
it postdates the corpus above, so any reddit-involving pair still uses the
uncalibrated `d_raw` directly.

**Do not use `1 - JSD`.** Verified comparison (on `d_raw`, before baseline
subtraction — the shape argument is unaffected by which distance the decay is
applied to):

| Case | d_JS | 1-JSD | linear clip | **exp(-d/0.35)** |
|---|---|---|---|---|
| identical | 0.000 | 1.000 | 1.000 | **1.000** |
| mild | 0.144 | 0.979 | 0.680 | **0.663** |
| moderate | 0.274 | 0.925 | 0.392 | **0.458** |
| strong | 0.506 | 0.744 | **0.000** | **0.236** |
| opposite | 0.817 | 0.333 | **0.000** | **0.097** |
| disjoint | 1.000 | 0.000 | 0.000 | **0.057** |

`1-JSD` sits above 0.92 for every realistic disagreement — useless, and entropy
weighting would strip its weight to nothing. Linear clipping saturates at 0.
Exponential decay stays monotone with gradient everywhere.

Worked, two sources, an amazon/youtube pair close enough that platform
baseline explains the entire raw gap:

```
Q_amazon  (direction) = (0.889, 0.111)
Q_youtube (direction) = (0.844, 0.156)

d_raw    = sqrt(JSD(Q_amazon, Q_youtube)) = 0.0563
baseline(amazon, youtube) = 0.0938
d_excess = max(0, 0.0563 - 0.0938) = 0.0        ->  f4 = exp(0) = 1.000
```

The uncalibrated formula would have scored this same evidence `exp(-0.0563/0.35)
= 0.851` — a real, if modest, penalty for evidence that is, once the platform's
own typical gap is accounted for, in full agreement.

Also compute per aspect for the dashboard (`per_aspect_divergence`) — **not yet
baseline-calibrated**; an aspect-specific baseline has not been measured, and
applying the overall pair baseline there would assume it transfers, which
hasn't been checked. Single source → drop `f4`, renormalise, flag it. Do
**not** impute 0.5 — that invents an observation.

### f5 Temporal Consistency

Finite-size corrected burstiness (Kim & Jo 2016) on inter-arrival gaps,
`r = sd/mean`, `n` = number of gaps:

```
B_n    = ( sqrt(n+1)*r - sqrt(n-1) ) / ( (sqrt(n+1) - 2)*r + sqrt(n-1) )

excess = (units in busiest 7-day window) / E[busiest 7-day window | uniform]
s      = clip( (excess - 1)/3, 0, 1 )
f5     = 1 - clip( 0.6*max(0, B_n) + 0.4*s, 0, 1 )
```

| Pattern | B_n | excess | f5 |
|---|---|---|---|
| every 2 days | -1.000 | 0.51 | **1.000** |
| Poisson | +0.014 | 0.86 | **0.992** |
| campaign (20 in 2 days) | +0.435 | 3.49 | **0.399** |

**The denominator is the expected MAXIMUM, not the mean (corrected 2026-08-02,
E7).** It used to be `N * 7 / T`, the average count per window — but the
numerator is a maximum over N overlapping windows, and a maximum exceeds a mean
by construction. Measured over 378 real product-sources against matched Poisson
nulls, the old ratio averaged **10.15** on a scale where 1.0 means "nothing
unusual", saturated the `clip(..., 0, 1)` for **98.7%** of sources, and so
applied a flat 0.4 penalty to almost everything — capping f5 at 0.6 and leaving
it unable to discriminate. It supplied **96.3%** of the gap between a Poisson
stream's f5 (0.594) and the ~1.0 it should score; burstiness over the same nulls
measured -0.0015, i.e. correct. With the corrected denominator a Poisson stream
scores **0.976**.

`E[busiest | uniform]` has no convenient closed form at these sample sizes and is
estimated by simulation, from a fixed seed and memoised on (N, T/7), so a score
is reproducible exactly. Cost: ~2.5 ms per source.

Compute on positive-sentiment credible units and on all credible units; report the
worse. A burst of praise is a campaign; a burst of complaints after a bad firmware
update is real signal. Needs >= 5 units (4 gaps), else drop and renormalise.

The 0.6/0.4 split is a rubric choice and is included in E7's +/-20% sweep. Note
it was NOT the problem the correction above fixed, and it is unchanged.

**Standing caveat.** Even corrected, real sources average f5 0.681 against a null
of 0.976, and 324 of 378 fall below the 5th percentile of their own matched null.
Real review arrival is genuinely more bursty than random — launches, sales and
solicitation emails are real and are not campaigns — so a low f5 is not by itself
evidence of manipulation. The null settles where zero is; nothing settles what
normal is.

### f6 Evidence Sufficiency

```
N_eff = ( sum_C omega )^2 / sum_C omega^2      # Kish effective sample size
f6    = 1 - exp( -N_eff / KAPPA )
```

| N_eff | 5 | 10 | 20 | 35 | 50 | 100 | 200 |
|---|---|---|---|---|---|---|---|
| f6 | 0.095 | 0.181 | 0.330 | **0.503** | 0.632 | 0.865 | 0.982 |

`KAPPA = 35/ln2 = 50.49`, rounded to 50.

---

## 5. The refusal gate — separate from f6

```python
if len(C) < N_MIN or max(per_source_counts) < N_SRC:
    return {"refused": True, "reason": ...}   # no number at all
```

`N_MIN = 20` derived from bootstrap CI width on `f1` alone:

| N | 5 | 10 | 15 | **20** | 30 | 50 | 100 |
|---|---|---|---|---|---|---|---|
| CI width (pts) | 19.1 | 21.0 | 13.8 | **11.0** | 9.4 | 8.3 | 5.0 |

Below N=20 a single factor's interval exceeds 11 points — wider than half a band.

---

## 6. Weights

Entropy weighting over **f1..f5 only**. `w6` fixed at 0.12. Bound all to [0.10, 0.25].

### Why f6 is excluded

Entropy weighting over all six, on a realistic corpus:

| Factor | sd | entropy E | d=1-E | raw w |
|---|---|---|---|---|
| f1 | 0.092 | 0.998783 | 0.001217 | 0.052 |
| f2 | 0.130 | 0.995921 | 0.004079 | 0.175 |
| f3 | 0.073 | 0.999387 | 0.000613 | 0.026 |
| f4 | 0.171 | 0.994551 | 0.005449 | 0.234 |
| f5 | 0.117 | 0.998331 | 0.001669 | 0.072 |
| f6 | 0.203 | 0.990564 | 0.009436 | **0.441** |

`f6` takes 44% and `f3` gets 2.6%. Review counts vary by orders of magnitude, so
Evidence Sufficiency has the widest spread and wins. **The score would then mostly
measure how many reviews exist.** A product with 400 fake reviews would outscore one
with 40 honest ones. `f6` is not a credibility factor — it measures how much we
know, not how believable it is.

```python
def factor_weights(X, w6=W6_FIXED, floor=W_FLOOR, ceil=W_CEIL):
    """X: (n_products, 6). Column 5 (f6) is ignored."""
    Xc = X[:, :5]
    Q  = Xc / Xc.sum(axis=0, keepdims=True)
    E  = -(Q * np.log(Q)).sum(axis=0) / np.log(Xc.shape[0])
    w  = (1 - E) / (1 - E).sum()
    budget = 1 - w6
    lo, hi = floor / budget, ceil / budget
    for _ in range(200):
        w = np.clip(w, lo, hi); w = w / w.sum()
    return np.concatenate([w * budget, [w6]])
```

### Shipped weights — fitted on the evaluation set

| Factor | f1 | f2 | f3 | f4 | f5 | f6 |
|---|---|---|---|---|---|---|
| w | 0.1267 | 0.1267 | 0.1267 | 0.2500 | 0.2500 | 0.1200 |

Fitted over the 72 evaluation-set products for which all six factors are
computable, entropy-weighting f1–f5 with w6 held at 0.12 by rubric and every
weight projected onto [0.10, 0.25].

This supersedes the v1.0 placeholders (f1 0.1215, f2 0.2500, f3 0.1215,
f4 0.2500, f5 0.1370, f6 0.1200), which were computed on a **synthetic**
300-product corpus to prove the mechanism and expose the f6 trap, and were
always marked as needing exactly this refit.

**What the refit did.** Reviewer credibility falls from 0.25 to the floor: its
spread across products is 0.021, the narrowest of the six, so it separates
almost nothing. Temporal consistency rises to the ceiling on a spread of
0.217. Human validation reached the same conclusion from the other direction,
f2 correlating negatively and f5 among the two positives. Store in `weight_versions` with the
corpus hash; every row in `trust_scores` records its `weight_version_id`.

Report three schemes: entropy (bounded), equal (1/6 — baseline for E6), expert/AHP.
If entropy does not beat equal weights on Spearman rho, say so and use equal weights.

### Missing factors

```
w6 is held at W6_FIXED; the entropy-weighted factors share the remaining budget

TS = 100 * [ w6*f6 + (1-w6) * sum_{i in avail, i != 6} w_i f_i / sum_{i in avail, i != 6} w_i ]
```

| | f1 | f2 | f3 | f4 | f5 | f6 |
|---|---|---|---|---|---|---|
| normal | 0.1267 | 0.1267 | 0.1267 | 0.2500 | 0.2500 | 0.1200 |
| single-source | 0.1769 | 0.1769 | 0.1769 | — | 0.3492 | **0.1200** |

**f6 does not grow when a factor drops out (corrected 2026-08-02).** Renormalising
it proportionally with the others treated w6 as though it had been derived like
them, and it is not: it is fixed at 0.12 by rubric precisely because entropy
weighting hands it 44% and the score then mostly measures *how many reviews
exist*. Proportional renormalisation reinstated that trap through the back door
every time a factor was missing — f6 reached 19.1% with f4 absent and 23.7% with
f1 and f4 both absent — and f4 is uncomputable for 199 of the 283 scorable
products, so roughly 70% of the corpus was affected. The old single-source row
gave f6 0.1600.

---

## 7. Confidence interval — two-level bootstrap

```python
def trust_score_ci(units, W, B=B_BOOT, sigma_cal=SIGMA_CAL, seed=SEED):
    rng = np.random.default_rng(seed)
    strata = defaultdict(list)
    for i, u in enumerate(units):
        strata[u.source].append(i)

    phi0 = np.array([u.fabrication_prob for u in units])   # ONCE, never redrawn
    sig0 = np.array([u.promo_prob for u in units])
    out = []
    for _ in range(B):
        idx   = np.concatenate([rng.choice(v, len(v), replace=True)
                                for v in strata.values()])
        delta = rng.normal(0, sigma_cal)        # ONE shared offset per iteration
        phi   = sigmoid(logit(phi0[idx]) + delta)
        sig   = sigmoid(logit(sig0[idx]) + delta)
        out.append(compute_trust_score([units[i] for i in idx], W, phi, sig))
    return np.percentile(out, [2.5, 97.5])
```

Four rules the current `src/trust/score.py` breaks:

1. `phi` computed **once**, outside the loop. The current code re-draws the random
   placeholder every iteration, so the interval measures the RNG, not the data.
2. **Stratify by source.** Unstratified resampling can yield zero Reddit units,
   leaving `f4` undefined.
3. **One shared logit offset per iteration.** Independent per-unit noise averages
   away across 140 units; systematic calibration bias does not.
4. Fixed seed.

Verified on the 140-unit product:

| Design | 95% CI | Width |
|---|---|---|
| units only | [73.2, 74.5] | 1.32 |

| + shared bias sd 0.25 | [72.4, 74.9] | 2.49 |
| + shared bias sd 0.50 | [70.8, 75.5] | **4.71** |

A 1.32-point interval on a model with F1 = 0.93 is not believable. Fit `sigma_cal` as
the sd of the logit-scale residual across reliability-diagram bins.

---

## 8. Worked example — realistic 140-unit product

90 amazon + 32 reddit + 18 youtube, 139/140 credible, `N_eff = 119.6`.

| Factor | w | f | w*f | share |
|---|---|---|---|---|
| f1 Authenticity | 0.1215 | 0.8433 | 0.1025 | 13.9% |
| f2 Reviewer credibility | 0.2500 | 0.6495 | 0.1624 | 22.0% |
| f3 Sponsorship independence | 0.1215 | 0.9425 | 0.1145 | 15.5% |
| f4 Cross-platform agreement | 0.2500 | 0.5142 | 0.1286 | 17.4% |
| f5 Temporal consistency | 0.1370 | 0.9918 | 0.1359 | 18.0% |
| f6 Evidence sufficiency | 0.1200 | 0.9087 | 0.1090 | 14.8% |
| | | | **0.7528** | |

```
TRUST SCORE = 75.3    Band: Reasonably trustworthy
95% CI      = [70.8, 75.5]
equal-weight baseline = 80.8
```

Read to a user: *"Reasonably trustworthy — the reviews look genuine and unpaid and
there is plenty of evidence. The main concern is that Amazon and Reddit tell
noticeably different stories."* The largest deduction is `f4`, which no existing
review platform reports at all.

### Small example — deliberately refused

10 units (5 amazon, 3 reddit, 2 youtube), 8 credible, `N_eff = 6.99`.
`f1=0.8023 f2=0.6907 f3=0.9606 f4=0.5142 f5=0.9918 f6=0.1305` → would be **66.7**,
but `|C| = 8 < 20` so the correct output is **INSUFFICIENT EVIDENCE**. The gate is
enforced before the score, not after.

---

## 9. Presentation

| Range | Band |
|---|---|
| 80–100 | Strong |
| 60–79 | Reasonably trustworthy |
| 40–59 | Mixed |
| 0–39 | Low — treat with caution |

If CI width > `CI_MAX` (25), show the **band only and hide the number**.

Always alongside: six contributions in descending order, credible count and `N_eff`
per source, exclusion counts with reasons, SHAP attributions for the units driving
`f1`, and any single-source or dropped-factor flags.

---

## 10. Sanity checks — put these in the test suite

| Scenario | TS | Expected |
|---|---|---|
| clean, 3 sources agree | 87.5 | high |
| clean, sources disagree | 72.5 | -15, isolated to f4 |
| low-credibility authors only | 76.3 | -11 via f2 |
| fake-heavy + bursty | 54.8 | -33 across f1,f3,f5 |
| amazon-only, clean | 79.7 | scored, f4 dropped, flagged |

Row 2 is the thesis: same reviews, same authenticity, only the cross-platform
picture changed, and the score drops 15 points.

---

## 11. Reference

```
omega_lambda(u) = lambda_s(u)
omega(u)        = lambda_s(u) * (1 - phi(u))
C(p)            = { u : phi(u) <= 0.50 and sigma(u) <= 0.50 }

f1 = 1 - sum_R(lambda*phi) / sum_R(lambda)                    ALL units
f2 = sum_a min(omega_a, cap)*c_a / sum_a min(omega_a, cap)    author-aggregated
f3 = 1 - sum_C(omega*sigma) / sum_C(omega)                    sigma = P(promo)*(1-d)
f4 = exp(-d_bar / 0.35),  d_bar = mean_pairs sqrt(JSD(Q_a,Q_b))
f5 = 1 - clip(0.6*max(0,B_n) + 0.4*clip((excess-1)/3,0,1))
f6 = 1 - exp(-N_eff / 50),  N_eff = (sum omega)^2 / sum omega^2

TS = 100 * sum_{i in avail} w_i f_i / sum_{i in avail} w_i

gate:    |C(p)| >= 20  and  max_s |C_s(p)| >= 10   else INSUFFICIENT EVIDENCE
display: hide the number if CI width > 25
```
