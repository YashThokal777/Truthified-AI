# E26: fake-review detection on electronics, pre-registration

**Registered:** 2026-09-28, before any E26 model was trained or scored.
**Status:** registered, not run.
**Why:** E25 compared DeBERTa-v3-small with XGBoost on Ott, which is 1,600 **hotel** reviews. Our corpus is electronics. E26 measures the same comparison without any hotel data.
**Script:** `src/eval/e26_electronics_f1.py`. It refuses to run unless this file's SHA-256 matches the hash locked inside it.
**Output:** `data/eval/e26_electronics_f1.json`, whatever it shows.

## 1. Question

On electronics reviews, does a fine-tuned DeBERTa-v3-small separate fabricated from genuine text better than the feature-based XGBoost detector, and does either one agree with human judgement on our own corpus?

## 2. Data

**Part A: Salminen et al. (Amazon product reviews, `data/fake_reviews_dataset.csv`).** Label CG (machine-generated) = 1, OR (original) = 0.
- **Test set:** every `Electronics_5` review (3,988: 1,994 CG, 1,994 OR). No model sees any Electronics review in training or calibration.
- **Training pool:** the other 9 categories. No hotel data is used anywhere.
- **Training set:** 4,000 reviews (2,000 CG, 2,000 OR), sampled with seed 20260726, stratified by category and label. The size is capped because DeBERTa is trained on CPU.
- **Calibration set:** 700 further reviews from the same pool, disjoint from training, same stratification.
- Both models get exactly the same training and calibration reviews.

**Part B: our own electronics corpus, human-labelled.** The 100 units in `data/annotation/f1_validation_{a,b,c}.csv` (Amazon and YouTube electronics reviews), labelled blind by three human raters on "reads like real use, yes/no". Positive = the human majority says **no**. These labels were collected before E26 was conceived and are not changed.

## 3. Models (fixed now, not tuned)

- **DeBERTa-v3-small:** the E25 settings unchanged: 256 tokens, 3 epochs, lr 3e-5, 10% warm-up, batch 16, weight decay 0.01, isotonic calibration on the calibration set.
- **XGBoost:** `fake_detect.train_on` (stylometric + word and character TF-IDF), same training and calibration sets, isotonic calibration.
- **Production heuristic (Part B only):** the five label-free signals with the shipped `max()` combiner, computed over each unit's whole product, as production does.

## 4. Hypotheses

- **H1 (primary):** on the Electronics test set, AUC(DeBERTa) − AUC(XGBoost) > 0. Paired bootstrap over reviews, 2,000 resamples, seed 20260726. Supported only if the 95% CI lower bound is > 0.
- **H2:** DeBERTa is usable on electronics: its Electronics AUC has a 95% bootstrap CI lower bound ≥ 0.80.
- **H3 (Part B):** DeBERTa's phi agrees with the human majority better than chance: AUC 95% bootstrap CI lower bound > 0.50. XGBoost and the production heuristic are reported with the same statistic, as comparisons, with no hypothesis attached.

Also reported: accuracy at 0.5, ECE, per-model AUC with CI, and pairwise human agreement on Part B.

## 5. Known limits, stated in advance

- Part A's fakes are **machine-generated**, not written by paid humans. It measures the electronics domain, not the Ott construct.
- Part B's label is "does not read like real use", a proxy for fabrication, and includes off-topic comments. The 100 units were over-sampled from the high-phi band, so AUC on it is a within-sample figure, not a corpus rate.
- n = 100 in Part B gives wide intervals.

## 6. What the result changes

Nothing in production before E19 is analysed: the E19 protocol freezes every factor definition. E26 informs the decision taken after E19. It is run once. Nothing is retuned after seeing results.
