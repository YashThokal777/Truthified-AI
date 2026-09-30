# E25: fine-tuned DeBERTa fake-review detector: pre-registration

**Registered:** 2026-09-26, before any DeBERTa model has been trained or scored on Ott.
**Status:** registered, not run.
**Code under test:** `src/intelligence/fake_detect_deberta.py` (hyperparameters as committed with this document).
**Analysis script:** the same module, `python -m src.intelligence.fake_detect_deberta --run`. It refuses to run unless this file's SHA-256 matches the hash locked inside it.

## 1. Question

Does a fine-tuned transformer detect human-written deceptive reviews better than the current f1 detector (XGBoost over stylometric + TF-IDF features, `fake_detect.cross_validate_ott`)?

## 2. Hypotheses

- **H1 (primary):** pooled out-of-fold ROC-AUC of DeBERTa is higher than XGBoost's. Supported only if the 95% paired bootstrap CI of AUC(DeBERTa) − AUC(XGBoost) (2,000 resamples over reviews, seed 20260726) has its lower bound > 0.
- **H2 (secondary):** DeBERTa's expected calibration error after isotonic calibration is no worse than XGBoost's by more than 0.02 (point estimates, both on out-of-fold predictions).

## 3. Data and protocol

- **Corpus:** Ott et al. (2011), `data/op_spam_v1.4`, 1,600 hotel reviews, 800 deceptive (paid MTurk writers) and 800 truthful.
- **Folds:** Ott's own 5 folds, exactly as `fake_detect.cross_validate_ott`: train on 4, test on the 5th, rotate. The calibration slice is 15% of the training folds, drawn with the same seeded generator, so both models see identical train, calibration and test reviews in every fold.
- **Salminen is not used.** E2 showed it teaches machine-text detection, which does not transfer to human deception.
- **XGBoost baseline:** recomputed by the script with `cross_validate_ott(lexical=True)`, not copied from an earlier file.

## 4. Model, fixed now

| Setting | Value |
|---|---|
| Base checkpoint | `microsoft/deberta-v3-small` |
| Max tokens | 256 |
| Epochs | 3 |
| Learning rate | 3e-5, linear decay, 10% warm-up |
| Batch size | 16 |
| Weight decay | 0.01 |
| Seed | 20260726 |
| Calibration | isotonic regression on the calibration slice |

No hyperparameter is tuned on Ott. If training fails outright (loss not decreasing), that is reported as a failed run, not fixed and rerun with new settings.

## 5. Analysis

1. Out-of-fold P(deceptive) for both models, in the same review order.
2. Per-fold and pooled accuracy, macro-F1, ROC-AUC and ECE, using `fake_detect.evaluate`'s definitions.
3. **H1:** paired bootstrap CI of the pooled AUC difference.
4. **H2:** ECE difference.
5. Everything goes to `data/eval/e25_deberta_f1.json` whatever it shows, with this document's hash and the training time.

## 6. What is not allowed

- Switching production f1 to DeBERTa on the basis of this result alone. Ott is hotels; our corpus is electronics. The transfer gap `build_f1_detector` describes applies to both models equally and is not measured here.
- Nothing here touches the Trust Score (`src/trust/`) or the E19 held-out set.

## 7. What the outcomes mean

| Outcome | What we say |
|---|---|
| H1 supported | "A fine-tuned DeBERTa separates human deception better than the feature-based model on Ott (ΔAUC = …, 95% CI …)." |
| H1 not supported | "No improvement demonstrated over the XGBoost detector on Ott." |

## 8. Known limitations, stated in advance

- 1,280 training reviews per fold is small for a transformer; DeBERTa may underperform a strong lexical baseline at this size.
- Training runs on CPU. It changes nothing in the result, only the run time.
