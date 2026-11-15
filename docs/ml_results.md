# ML additions: results

**Date:** 2026-09-26
**Scope:** the eight machine-learning additions made on this date, and what each one measured.
**Rule for all of them:** none changes the Trust Score or the Product Score. The E19 held-out protocol freezes every Trust Score input until that analysis is done, so each addition is either display-only (shown on `GET /api/product/{id}/insights`) or behind a switch that is off by default.

Raw numbers live in `data/eval/` (`e25_deberta_f1.json`, `e25_run.log`, `ml_smoke.json`). If this file and those files ever disagree, the JSON files are right.

---

## Summary

| # | Addition | Model / method | Headline result |
|---|---|---|---|
| 1 | Better fake-review detector (E25) | DeBERTa-v3-small, fine-tuned | **AUC 0.958 vs 0.905** for the current XGBoost; accuracy **90.6% vs 83.1%**. Pre-registered H1 and H2 both supported. |
| 2 | Hindi and Hinglish sentiment | Lingua + Hinglish word list; XLM-RoBERTa sentiment | Language correct on **12 of 12** samples. English model read **6 of 6** non-English reviews as "neutral"; XLM-R got **6 of 6** right. |
| 3 | Semantic search in chat | paraphrase-multilingual-MiniLM-L12-v2 | Held-out pairs: **4 of 4** matches correct, **4 of 8** paraphrases found. |
| 4 | Topic discovery | Sentence embeddings + HDBSCAN + class-based TF-IDF | On 300 real boAt Rockerz 510 reviews: 8 topics, including ones the feature list lacks ("ear pain", "wired / wireless"). |
| 5 | Sarcasm flags | cardiffnlp twitter-roberta-base-irony + an unhappy-signal rule, plus a praise + early-failure rule (2026-10-11) | **4 of 4** sarcastic samples caught, **0 of 4** sincere reviews wrongly flagged (was 1 of 2 before the rule). |
| 6 | Unusual reviewer behaviour | Isolation Forest, no labels | Runs on real data; flags only reviews with a reason a person can check. No labelled accuracy figure exists. |
| 7 | Similar products | k-nearest neighbours on per-feature scores | Working; needs several checked products per category before it shows anything. |
| 8 | Local summary fallback | Flan-T5-base | Grounded but short ("super sound quality"); pros and cons come from the feature analysis. |

Tests: the full suite passed **1516 of 1516** on 2026-09-26 (1478 before these changes). `tests/test_ml_additions.py` has since grown with later edits and passes **43 of 43** as of 2026-09-27.

---

## 1. E25: fine-tuned DeBERTa vs the current XGBoost fake-review detector

**Pre-registration:** `docs/e25_deberta_f1_prereg.md`, written and hash-locked before any training. The script (`src/intelligence/fake_detect_deberta.py`) refuses to run if that document has been edited.

**Data:** Ott et al. (2011), 1,600 hotel reviews: 800 written by paid MTurk workers to deceive, 800 truthful. Ott's own 5 folds; both models saw identical train, calibration and test reviews in every fold (a test checks this).

**Model settings, fixed in advance:** `microsoft/deberta-v3-small`, 256 tokens, 3 epochs, learning rate 3e-5 with 10% warm-up, batch 16, weight decay 0.01, seed 20260726, isotonic calibration on a 15% slice of the training folds. No setting was tuned on Ott.

### Pooled results (all 1,600 reviews, each scored by a model that never trained on it)

| Metric | DeBERTa-v3-small | XGBoost (current) |
|---|---|---|
| ROC-AUC | **0.958** | 0.905 |
| Accuracy | **90.6%** | 83.1% |
| Calibration error (ECE) | **0.029** | 0.033 |

### Per fold

| Fold | DeBERTa AUC | DeBERTa accuracy | XGBoost AUC | XGBoost accuracy |
|---|---|---|---|---|
| 1 | 0.950 | 89.1% | 0.898 | 84.1% |
| 2 | 0.954 | 88.4% | 0.930 | 83.4% |
| 3 | 0.966 | 90.6% | 0.914 | 84.1% |
| 4 | 0.950 | 90.9% | 0.880 | 79.7% |
| 5 | 0.977 | 93.8% | 0.911 | 84.1% |

DeBERTa is ahead on every fold.

### Hypotheses

- **H1, better AUC:** difference **+0.053**, 95% paired bootstrap CI **[+0.039, +0.067]** (2,000 resamples). The CI is above zero, so **supported**.
- **H2, calibration no worse by more than 0.02:** ECE difference **−0.004** (DeBERTa is better calibrated). **Supported.**

Training time: 130 minutes on CPU.

### What this does and does not show

- It shows a fine-tuned transformer separates **human-written** deceptive reviews better than the feature-based model, on Ott.
- It does **not** show the same on our electronics reviews. Ott is hotels. That transfer gap applies to both models and is unmeasured, so production f1 is unchanged (pre-registration, section 6). The next step is the ~100-review hand check already in the annotation plan.

**One line for the report:** "A fine-tuned DeBERTa-v3-small detected human-written fake reviews better than our XGBoost detector on Ott's 5 folds (AUC 0.958 vs 0.905; ΔAUC +0.053, 95% CI +0.039 to +0.067)."

---

## 2. Language identification and multilingual sentiment

**Why:** the English sentiment model (`twitter-roberta-base-sentiment-latest`) does not fail on Hindi or Hinglish; it returns a confident "neutral", which then counts as a real opinion.

**Method:**
- Language: Devanagari script check, then a romanised-Hindi word list for Hinglish, then Lingua (an n-gram language model) for everything else. fastText lid.176 was the plan, but it has no Python 3.13 wheel for Windows.
- Sentiment: non-English text goes to `cardiffnlp/twitter-xlm-roberta-base-sentiment`.
- **Switch:** `sentiment.MULTILINGUAL_SENTIMENT`, **off by default**, because sentiment feeds f4. The insights panel shows what XLM-R would change without changing the score.

**Results** (`src/eval/ml_smoke.py`; expected labels written before running):

| Text | Detected | English model | XLM-R | Expected |
|---|---|---|---|---|
| The battery lasts two full days and the sound is clear | en | positive | positive | positive |
| paisa vasool product, bass ekdum mast hai | hinglish | **neutral** | positive | positive |
| bakwas product hai, 2 din me kharab ho gaya | hinglish | **neutral** | negative | negative |
| आवाज़ बहुत अच्छी है और बैटरी भी ठीक है | hi | **neutral** | positive | positive |
| बेकार है, पैसे बर्बाद | hi | **neutral** | negative | negative |
| Muy buen sonido, la batería dura mucho | es | **neutral** | positive | positive |

- Language detection: **12 of 12** correct across the smoke set and a wider spot check (English, Hinglish, Hindi, Spanish, and "too short to tell").
- The English model's "neutral" on every non-English review is the failure this fixes.
- On 300 real Flipkart boAt reviews, all were detected as English. The cached Flipkart text appears to be English-filtered already, so the gain shows up mainly on YouTube comments.

---

## 3. Semantic search in chat

**Why:** chat retrieval matched words only, so "how long does the backup last" found nothing in "battery dies by evening".

**Method:** after the keyword search, a sentence-embedding search tops up the results with paraphrase matches above a fixed similarity bar. Keyword matches always come first; the authenticity filter (FR30) applies to both, because excluded reviews are never indexed.

**Model choice, measured on 18 hand-labelled question/review pairs:**

| Model | Related pairs | Unrelated pairs | Verdict |
|---|---|---|---|
| intfloat/multilingual-e5-small | 0.75 to 0.88 | 0.72 to 0.80 | Overlap; no cut-off separates them. Rejected. |
| mmarco mMiniLMv2 cross-encoder (reranker) | ranked 3 unrelated pairs above 6 related | | Rejected. |
| **paraphrase-multilingual-MiniLM-L12-v2** | 0.27 to 0.86 (7 of 9 above 0.25) | at most 0.22 | **Chosen.** Bar set at 0.25. |

**Held-out check** (14 new pairs written before running, bar not changed afterwards):

| | Found | Missed |
|---|---|---|
| Related (8) | 4 | 4 |
| Unrelated (6) | 0 wrongly matched | |

Precision 4/4, recall 4/8. The bar is deliberately strict: a missed paraphrase costs an honest "the evidence does not address that", while a false match would put an irrelevant quote into an answer.

---

## 4. Topic discovery

**Why:** the feature list (Sound, Battery, ANC, ...) is fixed regex patterns. It misses paraphrases and misses topics nobody listed.

**Method:** split trusted reviews into sentences and clauses, embed them, mean-centre the vectors, cluster with HDBSCAN (leaf selection), name each cluster by class-based TF-IDF, merge clusters that map to the same known feature, and mark the rest "Not in feature list".

**Tuning, on real data (300 boAt Rockerz 510 Flipkart reviews, 1,133 clauses):**

| Setting | Result |
|---|---|
| Whole reviews as clauses (no punctuation in Flipkart text) | 2 topics |
| Split into clauses, raw vectors | 1 cluster held 787 of 1,133 clauses |
| Mean-centred vectors, HDBSCAN "eom" | swung from 2 to 15 topics between cluster sizes 5 and 10 |
| **Mean-centred vectors, HDBSCAN "leaf"** | stable at both sizes; **chosen** |

**Topics found (top 8 per product):**

| boAt Rockerz 510 (headphones) | Mivi Roam 2 (speaker) | Google Nest Mini 2 |
|---|---|---|
| battery / backup (Battery Life) | bass / quality (Sound Quality) | bluetooth / connect (Connectivity) |
| bass / sound (Sound Quality) | backup / battery (Battery Life) | smart / speaker |
| love / design | bluetooth / speaker (Connectivity) | battery / backup ("must come with inbuilt battery") |
| ear / ears ("your ear might hurt after an hour") | made / india ("proudly made in India") | mic / working ("microphone can't hear properly") |
| mic / noise ("mic doesn't work with aux cable") | high / low ("low bass at high volume") | youtube / premium |
| wireless / wired | | bass / audio (Sound Quality) |

Rows without a feature in brackets are topics the feature list does not cover. Some clusters are generic praise ("the product is good"); they are shown with their real counts rather than hidden.

---

## 5. Sarcasm flags

**Method:** a review is flagged only if all three hold: the sentiment model called it positive; there is an unhappy signal the irony model cannot see (2 stars or fewer, or a complaint phrase such as "stopped working" or "refund"); and the irony model gives P(irony) of at least 0.7. Only reviews that pass the first two checks are sent to the model, which cut the model pass on 300 real reviews from 267 to 11.

**Results** (`ml_smoke.py`, expected labels written before running):

| Review | Flagged | Expected |
|---|---|---|
| Wow, amazing, the left earbud stopped working after a week. Love it. | yes | yes |
| Great sound, just perfect, returned it after it died on day three (1 star) | **no** | yes |
| Best purchase ever!! Sound is superb | no | no |
| Excellent product, very happy with the bass | no | no |

- Recall 1 of 2, no false flags. The miss is recorded, not tuned away.
- The irony model alone gave "good" 0.72 and "Best purchase ever!!" 0.52, which is why the unhappy-signal rule exists.
- On 300 real boAt reviews: 0 flagged.
- Flags never change a review's sentiment in the scores.

**Update 2026-10-11: rule route for deadpan sarcasm.** The irony model scored the missed review 0.09 and "Superb quality... lasted exactly 2 days. Totally worth the money!" 0.07. Tweet-trained irony needs cues like "Oh great" or "Love it.", so no threshold could catch these. A second route now flags a positive-labelled review that (a) praises the product, (b) has no contrast word (but, however, otherwise, ...), and (c) reports an early failure ("lasted exactly 2 days", "died on day three", "broke in a week"), or has a complaint, a rating of 2 or below and at least two praise words. Negated praise ("not worth") does not count. It needs no model.

| Review | Flagged | Expected |
|---|---|---|
| Wow, amazing, the left earbud stopped working after a week. Love it. | yes (model) | yes |
| Great sound, just perfect, returned it after it died on day three (1 star) | yes (rule) | yes |
| Best purchase ever!! Sound is superb | no | no |
| Excellent product, very happy with the bass | no | no |
| Superb quality... lasted exactly 2 days. Totally worth the money! | yes (rule) | yes |
| Oh great, another charger that broke in a week. Thanks boAt. | yes (model) | yes |
| Great sound but battery died after a month, otherwise good | no | no |
| Amazing earphones, works perfectly fine | no | no |

- The four new rows were written before running. The two misses that motivated the rule are in the set, so this is not a held-out estimate.
- False-flag check, rule route only, on 8,247 real cached reviews (Flipkart + phone): 3 hits. Two are real sarcasm ("Excellent condition? What a joke!"). One is a sincere 1-star review with an edit. In use the rule only sees reviews the sentiment model labelled positive, so live hits will be fewer.

---

## 6. Unusual reviewer behaviour (Isolation Forest)

**Method:** an Isolation Forest, fit separately per site, over signals a shopper would call suspicious: bursts of reviews within 48 hours, duplicate text, gibberish words, star rating contradicting the text, the fabrication check's score, new accounts, capitals, and exclamation marks. A review is shown only if it has at least one reason that passes a fixed, absolute threshold.

**Results:**
- No labelled data exists for this, so there is no accuracy figure. That is the point of an unsupervised method, and it is also its limit.
- The first version flagged ordinary 5-star reviews as "extreme rating" on a live Samsung Galaxy A35 check. It was reworked on 2026-09-26 to the feature set above.
- The panel reports the rank agreement (Spearman) with the existing fabrication check for each product, as a measure of whether the two methods agree.

---

## 7. Similar products

**Method:** each checked product is stored with its per-feature "% positive" scores. Neighbours are found within the same category using `nan_euclidean_distances`, and a pair must share at least 3 scored features.

**Results:** logic is covered by tests. On real use it shows nothing until several products in the same category have been checked; the panel says so rather than showing weak matches.

---

## 8. Local summary fallback (Flan-T5-base)

**When it runs:** only when no LLM API key works. Before this, the card read "Review summary not available".

**Method:** Flan-T5-base summarises a list of short review sentences. Each generated sentence is split into claims, and every claim must have at least 60% of its content words in one review sentence, or the sentence is dropped. Pros and cons are not generated: they come from the feature analysis (65%+ positive with 3+ mentions is a pro, 40% or less is a con).

**Results:**

| Input format | boAt Rockerz 510 | Google Nest Mini 2 |
|---|---|---|
| Whole reviews | copied one review word for word | copied one review word for word |
| **List of sentences (chosen)** | "great sound quality and good battery life" | "it is a good speaker but you need wifi to use it" |

In the final grounded pipeline, the boAt summary was kept ("super sound quality"). The Nest Mini summary was dropped because one claim could not be matched to a review. The fallback is honest but thin; an API model still writes the better summary.

---

## Known limits

- **E25** is measured on hotel reviews, not electronics.
- **Semantic search** finds about half of paraphrases, by design.
- **Sarcasm** catches 4 of 4 in the 8-review smoke set after the 2026-10-11 rule route. That set includes the cases the rule was written for, so real recall is unmeasured. Sarcasm with no failure-over-time phrase and no irony cue ("Great, exactly what I wanted, a paperweight") is still missed.
- **Local summaries** are one short sentence at best.
- **Speed:** the insights panel took 30 to 60 seconds on CPU for about 250 reviews in testing, loaded separately from the main page.
- **Languages:** the multilingual sentiment switch is off, so Hindi and Hinglish reviews still count as "neutral" in the Trust Score until the E19 freeze lifts.

## How to reproduce

```
python -m src.intelligence.local_models --download
python -m src.eval.ml_smoke
python -m src.intelligence.fake_detect_deberta --verify-lock
python -m pytest tests/test_ml_additions.py
```

`fake_detect_deberta --run` retrains E25 (about 2 hours on CPU). It is pre-registered: rerunning it with different settings would need a new pre-registration.
