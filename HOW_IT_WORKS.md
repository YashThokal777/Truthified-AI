# How Truthified AI Actually Works

This document explains, in full technical depth, how every layer of the system works today: data collection, preprocessing, the AI/ML/NLP intelligence layer, the Trust Score math, retrieval-augmented chat, the backend API, the database, and the frontend. It is written to be read start to finish by someone who knows the project exists but hasn't read the code — every claim below is grounded in the actual source, not the aspiration.

A recurring theme you'll see everywhere: **this system is honest about what it doesn't know.** It refuses to score products with too little evidence, keeps a hidden confidence interval on every score, drops factors it can't compute instead of guessing, and every non-obvious number in this document (a threshold, a weight, a model choice) was arrived at by measuring something and is flagged as a judgment call where it wasn't.

---

## 1. What problem this solves

You're about to buy something. Amazon shows 4.6 stars. A YouTube review is glowing (and undisclosed-sponsored). A Reddit thread says the battery is garbage after two months. These three "opinions" are not equally trustworthy, and a single averaged star rating hides that entirely.

Truthified AI (TRF AI) collects real opinions about a product from **Amazon.in, Reddit, and YouTube (comments *and* video transcripts)** at the moment you ask, runs them through a pipeline that screens out noise and weighs evidence by how hard it would be to fake, and produces a **Trust Score** — a number that describes *how much you should believe the evidence*, not whether the product is good. If there isn't enough credible evidence, it refuses to give you a number rather than making one up.

---

## 2. High-level architecture

```
 User query ("noise buds vs202")
        │
        ▼
 ┌─────────────────────────────────────────────────────────┐
 │  COLLECTION (live, every request, nothing cached to disk) │
 │  Amazon.in (OpenCLI browser bridge)                        │
 │  Reddit (OpenCLI browser bridge)                            │
 │  YouTube comments (Data API v3)                              │
 │  YouTube transcripts (timedtext endpoint, up to 3 videos)     │
 └─────────────────────────────────────────────────────────┘
        │  raw text → normalized OpinionUnit objects
        ▼
 ┌─────────────────────────────────────────────────────────┐
 │  INTELLIGENCE PIPELINE (in fixed order)                    │
 │  1. Sentiment (RoBERTa transformer)                          │
 │  2. Reviewer credibility (statistical, per-author shrinkage)  │
 │  3. Fabrication signal (rule-based heuristic, 5 signals)       │
 │  4. Relevance filter (rule-based, 4 signals) — drops off-topic  │
 │  5. Informativeness (rule-based, reporting-only)                │
 │  6. Sponsorship flag (YouTube's own declared field)               │
 │  7. Aspect-based sentiment (regex extraction + transformer)         │
 └─────────────────────────────────────────────────────────┘
        │  scored OpinionUnit objects
        ▼
 ┌─────────────────────────────────────────────────────────┐
 │  TRUST SCORE (src/trust/*)                                  │
 │  credible_subset → six factors f1..f6 → weighted sum →         │
 │  refusal gates → bootstrap confidence interval → band            │
 └─────────────────────────────────────────────────────────┘
        │
        ▼
 ┌─────────────────────────────────────────────────────────┐
 │  FastAPI backend: REST + Server-Sent-Events live progress    │
 └─────────────────────────────────────────────────────────┘
        │
        ▼
 ┌─────────────────────────────────────────────────────────┐
 │  React dashboard (six tabs) + RAG chat over the same evidence  │
 └─────────────────────────────────────────────────────────┘
```

Two facts shape everything downstream: **there is no product catalogue and no persistent cache of scores.** Every dashboard view triggers a fresh, live collection from all three platforms, deduplicates it, scores it in memory, and (for one 10-minute-TTL window) reuses that in-process result across the handful of API calls one page view makes. The CLI (`demo.py`) and the web API call the *exact same* collection and scoring functions, specifically to prevent the two ever disagreeing about the same product (a real bug — see §8.5 — is why this is enforced this way).

---

## 3. Data collection layer

### 3.1 The canonical schema — `OpinionUnit`

Every collector, regardless of platform, must emit objects of one shape, defined in [src/preprocess/schema.py](src/preprocess/schema.py). Nothing downstream is allowed to invent its own review representation. Key fields:

- `text`, `source` (one of `amazon`, `flipkart`, `reddit`, `youtube`, `youtube_transcript`), `timestamp` (must be UTC timezone-aware or `None` — never guessed), `author_hash` (SHA-256 of the real author id; the real id is never stored), `rating`, `product_id`, `source_url`
- Platform-specific signals: `verified_purchase`/`helpful_vote` (Amazon), `like_count` (YouTube), `account_age_days`/`author_karma` (Reddit/YouTube)
- `timestamp_inherited: bool` — set `True` whenever a timestamp was borrowed from a coarser container (e.g., a Reddit comment inheriting its parent post's time, or a Flipkart review getting "day 1" of its stated month). This flag exists so the temporal-burst factor (f5) can exclude these units instead of mistaking N identical inherited timestamps for a coordinated review campaign.
- Model outputs filled in later by the intelligence layer: `sentiment_label`/`sentiment_scores`, `aspect_polarities`, `fabrication_prob`, `promo_prob`, `irrelevance_prob`/`irrelevance_reason`, `informativeness`/`informativeness_weight`, `video_sponsored`, `sponsorship_disclosure`, `author_credibility`

**The timestamp rule** — Amazon gives Unix milliseconds, Reddit gives Unix seconds, YouTube gives ISO-8601 strings. A collector that can't get a real timestamp must either leave it `None` or borrow one and flag `timestamp_inherited=True` — it must never call "now" at collection time, because that manufactures artificial simultaneity that looks like a fabricated review burst.

`flipkart` is kept as a source distinct from `amazon` even though both are e-commerce (they're different platforms with different incentive/verification profiles), and `youtube_transcript` is kept distinct from `youtube` (a video's own words vs. its audience's comments carry different evidential weight) — but for cross-platform-agreement purposes, `factors.platform_of()` folds transcript and comments back into one "youtube" platform, because they're the same self-selected audience, not two independent sources.

### 3.2 Amazon

Two separate pipelines feed Amazon evidence:

**Static snapshot** ([src/collect/amazon_loader.py](src/collect/amazon_loader.py)) streams the McAuley-Lab Amazon-Reviews-2023 dataset from HuggingFace (43.9M Electronics reviews, never fully downloaded — streamed). Caps at 300 products × 300 reviews, floors at 40 reviews/product (below the 20-unit refusal threshold, a smaller cap would be useless). Writes atomic checkpoints every 500 units so an interrupted run doesn't lose progress. Cache: `data/raw_cache.jsonl`. A companion module, [amazon_meta.py](src/collect/amazon_meta.py), resolves product titles/brand/price from a separate 5.25 GB metadata file, using a resumable `hf_hub_download` (not streaming) because HuggingFace's connection resets made naive streaming fail unrecoverably; retries with minutes-scale backoff. Cache: `data/meta_cache.jsonl`. [amazon_phone_loader.py](src/collect/amazon_phone_loader.py) does the same two-pass static download against the *Cell Phones* category specifically to backfill a 50-phone catalogue (see §3.8), with an explicit `"Cell Phones" in categories` gate added after title-keyword matching alone matched an iPhone charging accessory as "iPhone 15."

**Live, per-request Amazon.in collection** ([amazon_in_opencli.py](src/collect/amazon_in_opencli.py), wrapped for live use by [amazon_in_live.py](src/collect/amazon_in_live.py)) is what actually feeds a real dashboard assessment, since the static snapshot is US-only and can't answer an arbitrary live query. It drives a real, logged-in Chrome session through **OpenCLI** — see §3.6. Review-card parsing was hardened against three real markup bugs found live: a review with a photo renders twice in the page (once as the real card, once feeding an image-lightbox popup); the reviewer's name sits in a separate link a few lines *before* the review body; and video-review pages inject player-UI text ("Video Player is loading", "1x") directly ahead of the real text. Only day-resolution dates are available ("Reviewed in India on 29 October 2024" — no clock time).

### 3.3 Flipkart

**Static snapshot** ([flipkart_loader.py](src/collect/flipkart_loader.py)) uses a pre-scraped HuggingFace mirror (`ml-hub/flipkart-reviews`, 30k reviews / 150 products) since no live Flipkart review-text dataset exists. Two fields are structurally absent and *honestly* encoded rather than faked: no per-review timestamp (f5 simply skips these units) and no author identity (each review gets a synthetic author hash). **OpenCLI top-up** ([flipkart_opencli.py](src/collect/flipkart_opencli.py)) fills in phones absent from both the Amazon static snapshot and Amazon.com — since OpenCLI has no dedicated Flipkart adapter, this parses raw page Markdown by line-position heuristics. Every Flipkart-via-OpenCLI unit sets `timestamp_inherited=True` because Flipkart's page only gives "Month, Year," never a day.

### 3.4 Reddit — seven strategies, because Reddit's access kept changing

This is the most convoluted collection story in the project, and it's worth understanding why:

1. **[reddit_loader.py](src/collect/reddit_loader.py)** — the original design, targeting Reddit's public unauthenticated `.json` endpoints. As of 2026-07-27 these return HTTP 403 with a block page. Spoofing a browser User-Agent to get past this was explicitly rejected as evasion that would contradict the project's own written data-use commitment. Dead code today, but its helpers (`build_query`, dedup logic) are reused everywhere else.
2. **[reddit_apify.py](src/collect/reddit_apify.py)** — a paid third-party scraper (Apify), used to build a *separate*, non-Amazon-joined corpus for the standalone RAG knowledge base. Explicitly labeled a compliance departure with a `PROVENANCE.md` audit trail. Known defect: Reddit withholds real vote scores from scrapers, so almost every post/comment comes back with `score: 0`.
3. **[reddit_arctic.py](src/collect/reddit_arctic.py)** — Arctic Shift, a free, keyless academic Pushshift-successor archive, chosen because it returns *real* vote scores (Apify's don't) and is citable. Has to search per-subreddit rather than globally.
4. **[reddit_json_direct.py](src/collect/reddit_json_direct.py)** — Reddit's own public thread-export JSON, saved manually and processed offline; the most "first-party" of the non-blocked options.
5. **[reddit_opencli.py](src/collect/reddit_opencli.py)** — Reddit via the same OpenCLI browser bridge as Amazon.in. **This is the module that feeds the main, Amazon-joined corpus** (the one that actually contributes to f4 cross-platform agreement). A real quirk: `opencli reddit read` never returns a per-comment timestamp — every comment inherits its parent post's time and gets `timestamp_inherited=True`.
6. **[reddit_live.py](src/collect/reddit_live.py)** — the live, no-cache wrapper (`ensure_reddit_collected`) that the dashboard actually calls for a fresh assessment.
7. **[reddit_backfill.py](src/collect/reddit_backfill.py)** / **[reddit_for_annotation.py](src/collect/reddit_for_annotation.py)** — targeted batch drivers that go back and fill in Reddit evidence for specific product lists (refused products, single-source products, or the 60-product human-annotation set), persisting results to `data/reddit_opencli_cache.jsonl`.

A real bug worth knowing about: for a long time, `src/data/audit.py`'s registry pointed at a Reddit cache filename that had never existed, so every corpus-wide analysis silently saw **zero** Reddit units even though live collection was working. It was only caught because none of the 60 annotation products showed Reddit evidence despite Reddit supposedly being a fourth source. Fixed by pointing the registry at the real file, `reddit_opencli_cache.jsonl`.

### 3.5 YouTube — comments and transcripts are collected, and weighted, differently

**Comments** ([youtube_loader.py](src/collect/youtube_loader.py), live wrapper [youtube_live.py](src/collect/youtube_live.py)) use the official Data API v3 (an instant-issuance API key — chosen specifically because Reddit's official API access stalled). Two independent quota ceilings exist and were discovered by direct measurement: a 10,000-unit daily budget, and a *separate* 100-searches-per-day limit that can bind first even with budget to spare — the two error codes (`403 dailyLimitExceeded` vs `429 rateLimitExceeded`) are told apart by parsing the error message text, because conflating "come back tomorrow" with "wait a few seconds" would waste thousands of good quota units.

A relevance filter, `video_is_relevant()`, was added after measuring that 34.5% of collected comments came from videos that didn't even mention the product (a query for a cat toy pulled in cat videos). It accepts a video if the product's model number, brand, or ≥2 distinctive title words appear — deliberately permissive, since rejecting a real video costs the product its entire second source.

**Transcripts** ([youtube_transcript.py](src/collect/youtube_transcript.py), extraction logic in [src/intelligence/transcript_evidence.py](src/intelligence/transcript_evidence.py)) are a newer addition, motivated by a real finding: the original design treated only viewer *comments* as evidence and skipped the video itself — but the video is the creator actually describing the product for ten minutes, while the comment section underneath is often off-topic chatter ("thanks for the tutorial," giveaway requests). That's backwards, so transcripts are now collected as **primary evidence**, separate from and weighted differently than comments. This endpoint isn't quota-limited like the Data API — it's IP-rate-limited instead, and can be blocked outright; a block aborts the whole run rather than being recorded per-video (recording a network block as "no transcript" would permanently poison good videos). Transcripts shorter than 150 words are treated as Shorts and excluded; non-English transcripts are excluded and counted rather than scored by an English-only sentiment model.

**Sponsorship ground truth** ([youtube_video_meta.py](src/collect/youtube_video_meta.py)) reads YouTube's own `hasPaidProductPlacement` disclosure field directly from the API — not a text classifier. An alternative (regexing video descriptions for sponsorship language) was tried and rejected: an affiliate-link regex matched 47% of descriptions purely on boilerplate, and a "sponsored" regex's hits were mostly *negations* ("This is NOT sponsored by...").

### 3.6 The OpenCLI browser bridge

"OpenCLI" is a CLI tool that drives a real, logged-in Chrome session through a browser extension — effectively a browser-automation bridge, not a sanctioned API. It's used for Amazon.in and Reddit specifically because Reddit's public endpoints are blocked and Amazon.in has no equivalent to the US static dataset. Every module that uses it documents this as a deliberate, recorded departure from a clean API integration (each writes a `PROVENANCE.md` file alongside its cache as an audit trail), throttles itself (≈2 seconds between calls) to avoid flagging the underlying logged-in account, and is engineered around two real platform quirks: Windows routes `.cmd`-shimmed executables through `cmd.exe`, so any raw `&` in a URL argument can silently split into two shell commands — fixed by never using more than one query parameter per URL rather than trying to escape it — and Amazon.in and Reddit share one browser-daemon connection, so they must be collected **sequentially relative to each other** (never concurrently) to avoid tab/session races; YouTube, being a plain REST call, has no such restriction and runs concurrently with the other two.

### 3.7 Author profiles

[author_profiles.py](src/collect/author_profiles.py) fills in per-author credibility signals that the scoring rubric always expected but that nothing collected until this module existed: Reddit account age and karma, and YouTube channel age. Both failures were the same class of silent bug as the missing `like_count` DB column (§9) — a formula referencing a field nothing ever populated, quietly returning a neutral default. Never raises; a failed lookup just means "no profile for this author," consistent with the live-collection contract that a page view must still render even if one signal is unavailable.

### 3.8 Product identity resolution — `src/resolve/matcher.py`

Given "does this text refer to the same product as that text," the matcher deliberately does **not** use embeddings or fuzzy-string libraries. It uses character-trigram containment plus token overlap, reasoning that the differences that matter between short product names are substring-level ("Rockerz 450" vs. "Rockerz 510" are almost identical strings but different products), which an embedding model would likely blur together as near-duplicates.

The algorithm layers several deliberate vetoes on top of the base similarity score:
- **Brand veto** — if both names name a known, disagreeing brand, cap the score low.
- **Tier veto** — "Pro/Max/Plus/Ultra/Mini" mismatches (e.g. "iPhone 17" vs. "iPhone 17 Pro Max") get capped before model-number logic can re-inflate the score.
- **Model-number veto/floor** — this is the headline rule: a shared brand and product line but a *different* model number (450 vs. 510) is explicitly capped low, while genuine model-number agreement (including abbreviations like "xm5" for "WH-1000XM5") raises a floor.
- **Accessory handling** — a case, mount, or strap "for" a product must not be confused with the product itself; this was fixed twice after real false positives (a watch band matching "Apple Watch" at a perfect score; a legitimate TV-mount product being permanently unreachable because "mount" looked like an accessory word).

`resolve_query()` also enforces an ambiguity margin: if the top two candidate matches are within 0.05 of each other, **neither** is auto-accepted — silently picking one of two near-tied products is called out in the code as "how a demo shows the wrong product with total confidence."

### 3.9 Text preprocessing

- [clean.py](src/preprocess/clean.py) strips HTML and decodes entities (measured: 11.5% of Amazon text contains raw HTML), normalizes Unicode, and applies the sentiment model's own training-time convention (URLs → literal token, @mentions → `@user`). Emoji are deliberately **kept**, not stripped — the sentiment model was trained on tweets where emoji carry real, learned sentiment signal.
- [language.py](src/preprocess/language.py) is a cheap "can the English model be trusted here" gate (Latin-script check + function-word ratio), not a real language detector — added after measuring that 18.8% of YouTube comments were non-English and were coming back as a confident-looking (but meaningless) "neutral" from the sentiment model.
- [textnorm.py](src/preprocess/textnorm.py) is a shared measurement-unit/spec-token recognizer, unified after the matcher and the YouTube collector each implemented their own version and silently disagreed on 9 of 15 probe tokens (e.g., is "2pack" a model number or a quantity?).

### 3.10 Data registry and audit — `src/data/audit.py`

A single dictionary, `SOURCE_CACHES`, tells every downstream tool which file backs which source (`amazon → raw_cache.jsonl`, `reddit → reddit_opencli_cache.jsonl`, etc.) — this is the file that had the stale-filename bug mentioned in §3.4. `python -m src.data.audit` reports which datasets are present, how many products clear the scoring floor, and how many are eligible for cross-platform comparison (f4) — explicitly distinguishing "lots of reviews" from "reviews from more than one platform," since 52,000 single-sourced Amazon reviews contribute zero f4-eligible products.

---

## 4. The AI / ML / NLP intelligence layer

This is the layer that turns raw text into scored signals. The most important thing to understand about it: **only one component is a genuine deep-learning model doing real inference in production — the sentiment transformer.** Everything else is either a rule-based heuristic (regex, keyword lists, length/ratio thresholds) or a statistical method (MinHash/LSH, Dawid-Skene EM) — and this is a *deliberate, documented* choice, not a shortcut. The recurring philosophy stated across multiple modules' own docstrings is "measure the cheap baseline before training a model," and every place a fancier model was tried, the comparison is reported honestly, including the times it lost.

| Module | What it does | Real ML? |
|---|---|---|
| `sentiment.py` | Document-level positive/neutral/negative sentiment | **Yes** — RoBERTa transformer |
| `absa.py` | Aspect-level sentiment (battery, sound, display, ...) | Regex extraction + the same transformer for polarity |
| `absa_model.py` | Fine-tuned aspect-sentiment variant | Yes, but experimental / opt-in, not the default |
| `credibility.py` | Reviewer trustworthiness score | No — statistical shrinkage formula |
| `fake_detect.py` | Supervised fabrication classifier | Yes — XGBoost, but **disabled in production** |
| `heuristic_fabrication.py` | The fabrication signal actually used today | No — 5 rule-based signals |
| `relevance.py` | Filters out off-topic comments | No — 4 rule-based signals |
| `informativeness.py` | Flags bare/low-value evidence | No — rule-based tiers |
| `sponsorship.py` | Sponsorship flag | No — direct lookup of YouTube's own disclosure field |
| `transcript_evidence.py` | Extracts usable passages from transcripts | Rule-based extraction + the transformer for sentiment |
| `duplicate_signal.py` | Near-duplicate review detection | Statistical (MinHash + LSH), unsupervised |
| `label_model.py` | Combines multiple noisy signals into one probability | Statistical (Dawid-Skene EM), built but currently unused by default |
| `gemini.py` / `llm_summary.py` | AI review summaries, RAG chat answers | Yes — Google Gemini API, but strictly optional |

### 4.1 Sentiment — the one real transformer

[sentiment.py](src/intelligence/sentiment.py) loads `cardiffnlp/twitter-roberta-base-sentiment-latest` via HuggingFace `transformers`, a RoBERTa-base model fine-tuned for 3-class sentiment. Batched inference, 512-token cap forced explicitly (the checkpoint's own tokenizer config would otherwise silently allow overlong text to crash the batch). This is the one model most of the rest of the intelligence layer either calls directly or accepts as an injected dependency.

### 4.2 Aspect-Based Sentiment Analysis (ABSA)

[absa.py](src/intelligence/absa.py) answers "what did they say about the *battery* specifically, as opposed to the product overall." Aspect detection is pure regex over a **category-specific taxonomy** ([aspect_taxonomy.py](src/intelligence/aspect_taxonomy.py) — earbuds get ANC/call quality, phones get camera/charging, and so on), deliberately tuned to over-catch rather than under-catch.

**The shipped model is an aspect-conditioned DeBERTa-v3** (`yangheng/deberta-v3-base-absa-v1.1`, [absa_deberta.py](src/intelligence/absa_deberta.py), `ABSA_MODEL = "deberta"`): it reads the whole sentence once per aspect, so "great sound but terrible battery" gets opposite polarities for the two aspects. On the official SemEval-2014 laptop test set (638 aspects, E22, `data/eval/e22_absa_deberta.json`) it scores **0.818** accuracy overall and **0.680** on mixed-polarity sentences, against 0.784 / 0.510 for the earlier clause-level RoBERTa baseline. The mixed-sentence gain clears a paired sign test (p = 0.016); the overall gain does not (p = 0.078). If the DeBERTa weights are not on disk, it falls back to the clause baseline, and the dashboard's aspect caveat switches to the baseline's figures (`absa.active_model()`).

A **fine-tuned RoBERTa variant** also exists ([absa_model.py](src/intelligence/absa_model.py)): 0.603 vs. 0.539 on its own held-out split but p = 0.227, and no better than the baseline on the official test (0.781). Kept selectable, not recommended — the project's clearest example of "measure first, don't just deploy the fancier model".

### 4.3 Reviewer credibility

[credibility.py](src/intelligence/credibility.py) is pure arithmetic, not a model. It combines available per-source signals (verified purchase, review count, helpful votes, account age, karma — different sets per platform) into a raw credibility score, then **shrinks it toward a neutral 0.5 prior** in proportion to how few signals were actually observed. A reviewer with one strong signal lands much closer to neutral than one with thirty — the formula guarantees an author who's never been observed at all gets exactly the neutral prior, never something that merely *looks* like a real measurement.

### 4.4 Fabrication detection — a real classifier that was built, tested, and turned off

[fake_detect.py](src/intelligence/fake_detect.py) is a genuine supervised ML pipeline: XGBoost over stylometric features (function-word rates, punctuation, casing) plus TF-IDF (word and character n-grams), calibrated with isotonic regression. Two experiments used it, in sequence, and it is easy to conflate them:

- **First (E1/E2), and rejected outright**: trained on Salminen et al.'s 40,432-row dataset of GPT-2-generated vs. human reviews, then cross-domain tested on Ott et al.'s 1,600 genuinely deceptive (human-written) hotel reviews. Chance (ROC-AUC 0.518) — a detector trained to spot machine-generated text does not detect human deception, a different construct entirely, not just a different domain.
- **Second, and the one actually shipped as `build_f1_detector`**: retrained directly **on** Ott (1,600 hotel reviews, human deception) instead — 5-fold CV **0.831 accuracy, 0.905 ROC-AUC in-domain**. This is the detector this project's f1 factor was built around.

**It is switched off in production**, and the reason is one of the most important integrity findings in the project. Cross-domain transfer FROM Ott TO this project's own electronics corpus — hotels to electronics, not hotels as the test domain — was checked twice: an initial 100-unit pass labelled by an LLM scored ROC-AUC 0.550, and a replication with **real human annotators** (3 raters, 90.7% pairwise agreement) rating the project's own corpus measured **ROC-AUC 0.508, 95% CI [0.390, 0.626]** — an interval containing chance either way, with the human numbers superseding the LLM ones. Precision against the human labels was 0.375 and **recall was 0.097** — it missed over 90% of what a human reader would call fabricated. The finding is documented, not hidden, and the module is kept in the codebase specifically as a record of what was tried and rejected on two published corpora, not one.

**What actually runs today** is [heuristic_fabrication.py](src/intelligence/heuristic_fabrication.py) — five independent, explainable, rule-based signals combined by taking the maximum:
1. **Duplicate clusters** — near-identical text across reviews (built on `duplicate_signal.py`, §4.9).
2. **Rating/sentiment mismatch** — a 5-star review with clearly negative sentiment, or vice versa (only at the extremes, not for mild mismatches).
3. **Templated/generic language** — text that's mostly stock phrases ("great sound," "value for money") with zero specific, checkable detail (a number, a comparison, a time reference). This is explicitly the riskiest of the five signals, because an earlier attempt at something similar in `fake_detect.py`'s own history matched 47% of units purely on affiliate-link boilerplate — the current version requires *both* generic-phrase coverage above a threshold *and* the total absence of any specific-detail marker before it fires.
4. **Timing burst** — three or more distinct accounts posting within 24 hours, scaled against the product's *own* normal posting rate (a ratio, not a fixed count, so a naturally viral bestseller isn't penalized) — confirmed by testing to be Amazon-only; applying the same logic to YouTube falsely flagged 30% of comments on a popular video simply because many viewers watched and commented around the same time.
5. **New account with no grounded detail** — Reddit/YouTube only (Amazon has no visible account age), and only fires on accounts younger than 14 days that *also* write vague, unspecific text.

Verified purchases and high-karma Reddit accounts are exempted from signals 2, 3, and 5, but **never** from duplicate clustering or timing bursts — because both verification and karma are themselves things a resourced fraud campaign can fake, while a cluster of near-identical text from "verified" accounts is not made less suspicious by the verification badge.

### 4.5 Relevance filter — is this comment even about the product?

[relevance.py](src/intelligence/relevance.py) exists because a real error-analysis pass found the Trust Score's worst failures shared one mechanism: YouTube comments that aren't opinions about the product at all — "thanks for the tutorial," a giveaway request, nostalgia for an unrelated TV show — were being counted as product sentiment. Four rule-based signals vote independently: does this address the video itself rather than the product; is this meta-commentary (donations, self-promotion, "subscribe to my channel"); is this a bare question with no stated experience; does this contain neither generic experience language nor any product-aspect vocabulary at all. A unit flagged by any signal is excluded from the credible evidence pool.

The combiner is a simple maximum, and this was a **measured, not assumed** decision: a more sophisticated combiner (Dawid-Skene EM, §4.10) was tried and its recall on a 96-unit hand-labeled test set came back at 0.017 — essentially useless — versus 0.559 for the simple maximum. The diagnosis: EM's automatic prior-estimation badly misjudged how common irrelevant comments actually are in this messy real data, and once the prior is wrong, EM actively suppresses correct positive signals rather than merely failing to find new ones. The simple, "worse ceiling but never actively harmful" maximum stayed.

### 4.6 Informativeness — is this evidence actually useful, even if genuine?

[informativeness.py](src/intelligence/informativeness.py) is a separate question from both fabrication and relevance: a genuine, on-topic review that just says "Five Stars, great!" is honest and relevant, but it tells you nothing checkable. Three tiers (high/moderate/low) are assigned by rule: text with a specific, checkable detail (a number, a comparison, "after 3 months") is high; short bare-rating phrases or heavily generic-attribute text ("great sound," "amazing battery") is low; everything else is moderate. This signal currently feeds **only a descriptive dashboard panel** (the "Evidence Quality" card — see §7) and an experimental variant of the evidence-sufficiency factor (§5.2, f6) that is not wired into the production Trust Score, per an explicit "measure first, integrate second" decision.

### 4.7 Sponsorship — a lookup, not a classifier

[sponsorship.py](src/intelligence/sponsorship.py) is the simplest module in the layer: it looks up YouTube's own self-declared `hasPaidProductPlacement` field for a video and copies it onto that video's comment units. It's explicitly documented as ground truth that *under-counts* (a creator who doesn't declare sponsorship isn't detected), never as a classifier that could over-count. The rejected alternative — regexing descriptions for sponsorship language — is the same failed approach noted in §4.4 and §3.5.

### 4.8 Transcript evidence extraction

[transcript_evidence.py](src/intelligence/transcript_evidence.py) turns a raw fetched transcript into usable evidence: it groups caption fragments into ~45-word passages (a width chosen by measuring a real trade-off between losing content to over-splitting and dragging channel-plug/outro text into legitimate passages), classifies each passage as kept or dropped (channel plug, sponsor-read, no product content, or genuine product opinion), and separately detects **spoken** sponsorship disclosure with a negation guard — so "I am in no way sponsored by X" is correctly *not* treated as a disclosure, the exact trap documented elsewhere in the project. Honest finding reported in the code: after tightening the disclosure patterns to avoid false positives, they produced **zero hits** across a real 23-transcript sample — the module states plainly that spoken-disclosure detection currently contributes nothing measurable on this corpus, rather than overselling it.

One video becomes **one** `OpinionUnit`, never one per passage — a deliberate design choice, because scoring per-passage would let a single ten-minute video simulate 20+ independent pieces of evidence, potentially rescuing an otherwise-refused product from the evidence floor on the strength of one creator's opinion.

### 4.9 Duplicate detection

[duplicate_signal.py](src/intelligence/duplicate_signal.py) finds near-identical review text using MinHash signatures and locality-sensitive hashing (LSH) — an unsupervised, label-free statistical method, chosen specifically because the supervised fabrication detector (§4.4) failed for lack of reliable in-domain labels. It scales to tens of thousands of reviews without comparing every pair, and it distinguishes cross-account copying (more suspicious) from one prolific author repeating themselves (less suspicious, possibly just a habitual writer), and excludes known bot signatures (AutoModerator, Fakespot) as "evidence of who wrote it," not evidence of a fabricated product opinion.

### 4.10 Dawid-Skene EM label model — built, tested, currently unused by default

[label_model.py](src/intelligence/label_model.py) is a real implementation of the classic Dawid & Skene (1979) algorithm for combining several noisy "judges" (the individual fabrication or relevance signals) into one probability without any ground-truth labels, via expectation-maximization. It's genuinely useful infrastructure — validated on synthetic data with known answers — and available as a combiner option for both the fabrication and relevance signals. But in both real applications tried so far, it performed measurably worse than the much simpler "take the maximum vote" approach (see §4.5), so it currently sits available-but-off everywhere in the pipeline.

### 4.11 LLM usage — Google Gemini, and only as an optional layer on top

Several features use a real external LLM through one shared client ([gemini.py](src/intelligence/gemini.py)) that tries **four providers in order — Gemini (`gemini-3.5-flash-lite`, pinned), Groq (`llama-3.3-70b-versatile`), Claude Haiku 4.5, OpenAI (`gpt-4o-mini`)** — so any one configured key is enough, and every answer is labelled with the model that actually wrote it: the AI review summary card, the Ask-tab chat (§6), the spec fallback, and the Product Score's scoring agent ([verdict.py](src/intelligence/verdict.py)). In both cases, the LLM is fed **only already-computed aggregate numbers and already-filtered evidence quotes** — never raw, unscreened text — and is explicitly instructed never to judge product quality, only to describe what the evidence says. None is a hard dependency: with no provider key configured, the summary card reports itself unavailable (or uses a local Flan-T5 when installed), the chat falls back to a template answer built from the same numbers and quotes, and the Product Score falls back to its fixed-weight formula.

### 4.12 Reddit product intelligence

[reddit_product_intel.py](src/intelligence/reddit_product_intel.py) is a separate, standalone extraction tool (feeding the RAG knowledge base, not the Trust Score) that pulls out aspects, purchase intent, comparisons to competing products, and "suspicion" signals (promotional language, likely bots) from raw Reddit text using its own, larger, purely lexical rule set. Its own documentation is explicit that these fake-review signals are "suspicion, not detection" — a distinct, cruder concept from the actual fabrication classifier described in §4.4, deliberately not conflated with it.

---

## 5. The Trust Score — exact math

This is the core of the system: [src/trust/constants.py](src/trust/constants.py), [factors.py](src/trust/factors.py), [score.py](src/trust/score.py), [weights.py](src/trust/weights.py), and [bootstrap.py](src/trust/bootstrap.py).

### 5.1 Step 1 — source weight (λ) and effective weight

Every source gets a trust weight `λ`, derived from a three-part rubric (not measured, explicitly labeled a judgment call): **M**onetary incentive to fake, **V**erification signals available, **T**raceability of author history. Formula: `raw = [(1−M) + V + T] / 3`, then rescaled onto `[0.5, 1.0]`.

| Source | M | V | T | λ |
|---|---|---|---|---|
| Amazon / Flipkart | 1.00 | 0.70 | 0.30 | **0.500** |
| YouTube comment | 0.70 | 0.40 | 0.50 | **0.563** |
| YouTube transcript, sponsored & disclosed | 1.00 | 0.80 | 0.90 | **0.719** |
| YouTube transcript, clean | 0.40 | 0.80 | 0.90 | **0.906** |
| Reddit | 0.30 | 0.90 | 1.00 | **1.000** |

One Reddit comment is worth up to two Amazon reviews. Sponsorship discounts a transcript's weight rather than deleting it — disclosure is rewarded relative to *silent* sponsorship, not punished relative to no sponsorship at all.

Every unit also carries an **effective weight** `ω(u) = λ_s × (1 − φ(u))`, where φ is the fabrication probability — used everywhere except the authenticity factor itself (weighting φ by φ would be circular).

### 5.2 Step 2 — the credible subset

A unit is dropped from scoring (not deleted, just excluded) if its fabrication probability exceeds 0.50, or its irrelevance probability exceeds 0.50. Crucially: **a unit with no estimate at all is kept** — absence of a fabrication score is not evidence of fabrication.

### 5.3 Step 3 — six factors, each 0 to 1 or `None`

| | Name | What it measures | Formula (informal) |
|---|---|---|---|
| f1 | Authenticity | Fraction of *all* evidence not flagged as fabricated, weighted by source trust | `1 − Σ(λ·φ)/Σλ` |
| f2 | Reviewer Credibility | Reliability of the people behind the evidence, per-author (capped so no one prolific author dominates) | weighted mean of shrunk per-author credibility |
| f3 | Sponsorship Independence | Share of YouTube evidence from undeclared-paid sources (ground truth flag, YouTube only) | `1 − Σ(ω·declared)/Σω` |
| f4 | Cross-Platform Agreement | Whether independent platforms agree on sentiment *direction* | `exp(−mean excess distance / 0.35)` between platforms' positive/negative distributions |
| f5 | Temporal Consistency | Absence of a coordinated posting-burst campaign | `1 − weighted burst/spike penalty`, computed per source, never pooled |
| f6 | Evidence Sufficiency | How much independent evidence exists, penalizing unequal weighting | `1 − exp(−N_eff / 50)`, N_eff = Kish effective sample size |

f1 and f3 are deliberately computed over *all* evidence, not the credible subset — measuring "how fabricated is the evidence" on evidence that's already had fabricated units filtered out would be self-defeating. f4 needs at least two distinct platforms each clearing a minimum evidence floor, or it's `None`. Every factor returns `None`, never a guessed value, when its own preconditions aren't met — a missing factor is dropped and the remaining weights are rescaled to still sum to 1, rather than being imputed as neutral.

**A real incident shaped the refusal-gate design**: one product had 402 single-platform reviews with no timestamps, leaving only f6 computable — it scored a perfect 100.0 with a zero-width confidence interval, which the team recognized as meaningless ("a perfect score that meant nothing except 'there are a lot of reviews'"). This is why at least 3 of the 6 factors must be computable before any score is issued at all (see refusal gates below).

**f1's live status is worth being explicit about**: the real supervised fabrication detector is switched off (§4.4); the label-free heuristic replacement has been live since 2026-08-20. This is disclosed directly in the dashboard's own factor caveats, not hidden.

### 5.4 Step 4 — combine into one number, with refusal gates

```
Trust Score = 100 × Σ(weight_i × factor_i) / Σ(weight_i)   [over available factors only]
```

Before that number is ever computed, four hard refusal checks run, and failing **any** of them returns "insufficient evidence" instead of a score — with HTTP 200, not an error, because refusing is a correct outcome, not a failure:

1. Fewer than **20** credible units total → refuse.
2. No single source has at least **10** credible units → refuse.
3. Not even one factor is computable → refuse.
4. Fewer than **3** of the six factors are computable → refuse.

Default combination weights (currently fitted on a synthetic corpus, not yet validated against real human judgment — see §5.6): f2 and f4 each get 25%, f5 gets 13.7%, f1 and f3 each get 12.15%, and **f6 is deliberately held fixed at 12%** rather than being allowed to float — an earlier unconstrained weighting scheme gave f6 up to 44% of the total weight, because review-count variation across products is enormous, which would have made the score mostly measure "how many reviews exist" rather than how trustworthy they are.

### 5.5 Step 5 — confidence interval

Every score ships with a 95% confidence interval from a 2,000-iteration statistical bootstrap: units are resampled with replacement (preserving each source's original proportion so a resample can't accidentally erase an entire platform), and — critically — a single shared "how wrong might our calibration be" noise term is added to every unit's fabrication and sentiment estimates in each iteration, because independent per-unit noise mostly cancels out across ~140 units, while a *systematic* bias in the underlying models does not. If the resulting interval is wider than 25 points, the dashboard shows only the qualitative band ("Reasonably trustworthy") and hides the numeric score — the system won't display false precision.

Scores are grouped into four bands: 80–100 Strong, 60–79 Reasonably trustworthy, 40–59 Mixed, 0–39 Low.

### 5.6 An honest note on the weights: the validation result was a null result

A dedicated experiment ([src/eval/e5_weights.py](src/eval/e5_weights.py)) tested whether the current combination weights actually track real human trust judgments, using 60 products rated by 3 independent human annotators. The pre-registered result: **Spearman's ρ = −0.110** (95% CI [−0.413, +0.221], n=50) — the Trust Score, as currently weighted, does not measurably track human ratings on this sample. A follow-up attempt to refit the weights against the same human data, using leave-one-out cross-validation with a pre-registered success criterion, did not find a refit that reliably beat the current (synthetic-corpus) weights out of sample. This is reported as a finding about the underlying factor *measurements*, not just their combination — the honest conclusion the team drew is that tuning the weights is not the lever that will fix this; the individual factors themselves need to improve first. This result, and the retraction of an earlier false "3 independent annotators" claim tied to it, is why `docs/methodology.md` and other project documents currently carry retraction notices.

---

> **Superseded:** the null result above was the retracted first study. The verified repeat found ρ = +0.422 [+0.178, +0.619] for the shipped score (see `README.md`).

### 5.7 Trust Score v2 — opt-in (2026-11-15)

Setting `TRUTHIFIED_TRUST_MODEL=v2` switches the API to a revised score (`src/trust/score_v2.py`). Two changes, both located by reading v1's per-factor breakdown next to the annotators' reasons:

1. **Topicality filter** ([src/intelligence/topicality.py](src/intelligence/topicality.py)). Reddit threads and YouTube videos whose text does not match the product title are dropped, and the remaining Reddit and YouTube-comment units get a soft relevance weight. The constants (`tau_group` = 0.245, logistic a, b) were calibrated by `src/eval/e28_topicality.py` on 9,367 marketplace reviews of 173 products that neither annotation set contains — no human label. On the 58 rated products it removes 2,751 of 10,610 units.
2. **Sufficiency as a gate.** Instead of adding f6 with a 12% weight, v2 multiplies: `S = 100 · g · Σ w'ᵢ fᵢ`, where `g` uses v1's `N_eff` and `KAPPA` and `w'` are v1's weights renormalised over f1–f5. No new constant was fitted. The breakdown stays exact (`g · w'ᵢ · fᵢ` sums to S) and S stays in [0, 100]. Products with fewer than 20 on-topic credible units are refused.

Result (E29, `data/eval/e29_trust_v2.json`): ρ = +0.784 [+0.654, +0.870] against v1's +0.422; v2 is no better than its own gate alone (Δρ = −0.027, n.s.), so the gain comes from measuring *how much usable evidence exists*, not its quality. Manipulation tests (E30): v2 ignores off-topic injections and falls when evidence is removed, but a patient campaign of generic verified reviews lifts it by +11.5 (v1: +6.0). Exploratory — confirmatory test H3 is pre-registered and hash-locks the files involved. Full details: [docs/trust_v2_results.md](docs/trust_v2_results.md).

## 6. Retrieval-augmented chat ("Ask Truthified AI")

[src/rag/retrieve.py](src/rag/retrieve.py) lets a user ask a free-text question ("what do people say about the battery?") and get an answer grounded in real, cited evidence. It's a genuine two-stage retrieval pipeline, though it's worth being precise about what "vector search" means here: embeddings are **hashed TF-IDF vectors** (512-dimensional), not a learned neural embedding model — a deliberate, disclosed engineering tradeoff for short review text, not a hidden limitation.

**Stage 1 — a hard authenticity pre-filter**, applied *before* anything is indexed: a unit is excluded from retrieval if its fabrication probability is ≥0.30 (a stricter cut than the 0.50 used for scoring — letting a likely-fabricated quote into a generated answer is worse than excluding a genuine one), or if it belongs to a sponsored video without spoken disclosure. Nothing failing this filter is ever addressable by the search index at all.

**Stage 2 — retrieval**: cosine similarity search over the remaining, indexed units, with a lexical corroboration requirement (at least one real query word must appear in the retrieved passage) — added after a real hash-collision false positive where two completely unrelated short texts scored a "perfect" 1.0 similarity purely because they landed in the same one of 512 hash buckets.

**Generation** is strictly additive on top of retrieval: a plain, template-built answer (the real factor numbers, real quoted units, and a fixed disclaimer that this describes the *evidence*, not the product) is always constructed; if a Gemini API key is configured, the same already-filtered passages are optionally handed to the LLM to produce more natural prose, but the numbers and disclaimer are never left to the LLM to remember to include. If no relevant evidence exists for a question, the system **abstains** rather than assembling an answer from marginally relevant material — abstention is treated as a correct answer, not a failure.

---

## 7. Backend API

FastAPI ([src/api/main.py](src/api/main.py)), served as `uvicorn src.api.main:app`. Every route is a `GET` — there's no product catalogue or persistent per-user state to mutate. Key endpoints:

| Endpoint | Purpose |
|---|---|
| `GET /api/search?q=` | Mints a fresh, ephemeral product ID from free text — no catalogue lookup |
| `GET /api/product/{id}` | Full scored payload (collect → pipeline → score, or served from a 10-minute in-process cache) |
| `GET /api/product/{id}/assess-stream` | **Server-Sent Events** stream of real per-stage progress (Reddit → Amazon.in → YouTube → sentiment → analysis → scoring → complete) |
| `GET /api/product/{id}/summary` | AI-generated pros/cons summary (Gemini, optional) |
| `GET /api/product/{id}/units` | Drill-through list of underlying evidence, optionally scoped to one factor |
| `GET /api/product/{id}/ask?q=` | RAG chat |
| `GET /api/session/recent` | Other products still warm in memory this session, for quick comparison |

The live-progress stream (`assess-stream`) reports **genuinely measured** stage status, not an animated fake percentage — a deliberate rejection of an earlier mockup design that faked progress. There is no database read or write anywhere in this live path; the only thing standing between a "cold" and "warm" request is a plain in-process dictionary with a 10-minute TTL, cleared on every process restart. A refusal ("insufficient evidence") is returned with HTTP 200 inside the normal payload shape, never as an error status — the module's own comment is explicit that treating a correct refusal as a failure would misrepresent the system's core safety behavior.

The "Evidence Quality" panel on the dashboard is computed here too (`_evidence_quality_summary`): useful vs. low-information unit counts, aspect coverage, source count, and a cross-platform agreement label (Strong/Moderate/Weak, reusing f4's own calibration bands) — explicitly descriptive, and proven by a dedicated test to never change the Trust Score itself.

---

## 8. Database

A separate PostgreSQL/SQLAlchemy layer ([src/db/models.py](src/db/models.py)) exists for **offline, batch, research-corpus work** — corpus-wide scoring runs, the human-annotation pipeline, evaluation scripts. It is completely separate from the live dashboard, which never reads or writes it. Tables include immutable evidence (`opinion_units`), versioned/replaceable model output (`unit_analysis`), author profiles, cached AI summaries, score history, weight versions, and human annotations.

Schema evolution has no formal migration tool (no Alembic) — instead, a hand-maintained, explicitly idempotent list of SQL statements re-runs safely on every startup (`ADD COLUMN IF NOT EXISTS`, etc.), each one dated and documented with the bug it fixed. The most instructive one: a missing `like_count` column meant YouTube author credibility was silently computed without its largest signal for a period, causing the exact same product to score 50.7 via one code path and 49.3 via another — the incident that motivated both this migration discipline and the "CLI and API must share one collection/scoring path" rule mentioned in §2.

---

## 9. Frontend

React 18 + Vite, no state-management library (plain component state), no charting library (every chart — the score ring, sentiment bars, aspect bars — is hand-built SVG/CSS), and a single deliberately whimsical "hand-drawn notebook paper" visual identity (`Kalam`/`Patrick Hand` handwriting fonts, warm off-white paper background, hard offset drop-shadows with no blur, slightly rotated cards) applied consistently across a scroll-driven GSAP-animated marketing landing page and a six-tab data dashboard: **Overview, Evidence, Chat, Recommendations, Sources, Model Validation**.

The Overview tab leads with the verdict and the Evidence Quality card; the Evidence tab shows the full factor-by-factor breakdown and the underlying units (with sponsorship-disclosure quotes deep-linked to the exact spoken timestamp in the source video); the Model Validation tab is the "research mode" view — it shows the source-weight table explicitly labeled as reasoned judgment rather than measurement, and the real (currently null-result) human-correlation figures from §5.6, rather than hiding them. Live assessment progress is driven by an `EventSource` connection to the SSE endpoint described in §7, rendering real per-stage state, not a synthetic loading animation.

---

## 10. What a single live request actually does, end to end

1. You search "noise buds vs202." `/api/search` mints an ephemeral product ID from the string — no catalogue lookup happens.
2. The dashboard opens an SSE connection to `/assess-stream`. In parallel: Reddit and Amazon.in are collected sequentially (they share one browser-automation session and can't run concurrently), while YouTube comments and up to 3 video transcripts are collected concurrently on a separate thread (a plain REST call, no shared session to race).
3. Every collected item is normalized into an `OpinionUnit`, and text seen twice across sources (a crosspost, a mirrored review) is deduplicated by normalized text.
4. The intelligence pipeline runs in a fixed order: sentiment → credibility → fabrication heuristic → relevance filter → informativeness (reporting only) → sponsorship flag → aspect sentiment.
5. `credible_subset()` drops anything flagged as fabricated or off-topic (keeping anything simply *unscored*).
6. The six factors are computed; any that can't be computed drop out of the weighted average entirely rather than being guessed.
7. Four refusal checks run. If any fails, you get an honest "not enough evidence" response — still HTTP 200.
8. Otherwise, the weighted score, a 2,000-iteration bootstrap confidence interval, and a qualitative band are computed and returned as one JSON payload, exactly identical whether it came from the streaming or the plain endpoint.
9. The dashboard renders six tabs from that one payload; asking a question in Chat re-uses the exact same evidence base through the RAG pipeline in §6, never touching new, unscreened data.

---

## 11. Honest limitations (read this before citing a number from this system)

- **f1 (Authenticity)** currently runs on a label-free heuristic, not the trained classifier — the trained one measurably failed to generalize outside its training domain and was switched off.
- **f2 (Reviewer Credibility)** is structurally compressed for Amazon evidence specifically, because Amazon only ever supplies a subset of the signals the shrinkage formula expects — this is disclosed in the dashboard's own factor caveats, not smoothed over.
- **f3 (Sponsorship Independence)** is ground truth but self-declared — it can only ever under-count real sponsorship, never over-count.
- **f6 (Evidence Sufficiency)** saturates (≥0.99) for roughly half of scored products in the current corpus — its ceiling reflects a review-count choice, not a property of the product.
- **The combination weights themselves are not yet validated against real human judgment** — the one experiment that tested this returned a null (slightly negative) correlation, and that finding is preserved in the dashboard rather than hidden.
- **RAG retrieval uses hashed TF-IDF, not a neural embedding model** — fine for short, keyword-rich review text, but not semantic search in the deep-learning sense.
- **There is no product catalogue** — two different phrasings of the same product query are treated as two different products, since there's nothing to fuzzy-match a live query against.
- Every one of these limitations is stated in-app (dashboard factor caveats, Model Validation tab) — this document doesn't say anything the system doesn't already disclose to a user who looks.

---

## 12. Where to find things

| Area | Path |
|---|---|
| Canonical evidence schema | `src/preprocess/schema.py` |
| Collectors | `src/collect/*.py` |
| Product identity resolution | `src/resolve/matcher.py` |
| Sentiment / ABSA / credibility / fabrication / relevance / informativeness / sponsorship / transcripts | `src/intelligence/*.py` |
| Trust Score math | `src/trust/{constants,factors,score,weights,bootstrap}.py` |
| RAG chat | `src/rag/retrieve.py` |
| Backend API | `src/api/main.py` |
| Database models | `src/db/models.py` |
| CLI entry point | `demo.py` |
| Frontend | `frontend/src/{App,Landing,Shader,index.css}` |
| Evaluation / validation scripts | `src/eval/*.py` |
