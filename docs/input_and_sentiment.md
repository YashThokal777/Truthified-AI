# Two questions from the project guide — answered with measurements

*2026-07-28. Reproduce with `python -m src.eval.diagnose_inputs`.*

---

## Q1. In which part are we checking our inputs — text, emoji, GIFs?

**Four stages inspect input. Stage 3 did not exist until this was asked, and
building it uncovered a real defect.**

| # | Stage | Responsible for |
|---|---|---|
| 1 | `is_noise()` in each collector | length floor (8 words), bot text, affiliate spam, language rejection |
| 2 | `preprocess/language.py` | Latin-script check + English function-word density |
| 3 | **`preprocess/clean.py`** *(new)* | HTML tags, HTML entities, invisible characters, URL/@mention convention |
| 4 | `intelligence/sentiment.py` | 512-token truncation |

### What was actually found

Before stage 3 existed, raw cached text went **straight into RoBERTa** carrying
whatever markup the platform embedded. `sentiment.py` did no preprocessing at all.

```
amazon   (n = 52,000)                    youtube  (n = 4,689)
  HTML tags            5,983   11.5%       contains emoji      655   14.0%
  HTML entities        1,005    1.9%       non-Latin script     35    0.7%
  invisible chars         22    0.0%       Latin but not Eng   598   12.8%
  contains emoji         484    0.9%       URLs                 31    0.7%
  Latin but not Eng    2,984    5.7%
  >512 tokens            385    0.7%
  ------------------------------------     ------------------------------------
  MARKUP REMOVED       6,834   13.1%       MARKUP REMOVED       90    1.9%
```

**26,676 `<br />` tags in total — 4.5 per affected review** — plus 2,384 `&#34;`
entities. Real example from the corpus:

> `solid sound for the price Update 2-they sent a new warranty replacement. Good`
> `company.<br />Update- was 5 star until they left headphone died after 1.5 years.`

The markup is in **Amazon**, not YouTube — it comes from the McAuley dataset,
which preserves the HTML Amazon renders. This was not anticipated.

### Reporting honesty note

A naive audit reports *"99.9% of Amazon units change when cleaned"*. That number
is true and misleading: **86.8% of it is whitespace collapsing**, which no
tokenizer cares about. The diagnostic separates cosmetic from substantive and
reports **13.1%** as the real figure. Quoting 99.9% would have inflated the
finding roughly eightfold.

### The decision worth defending: emoji are KEPT

The instinct is to strip emoji as noise. **That would be wrong, for a reason
specific to the model in use.**

`cardiffnlp/twitter-roberta-base-sentiment-latest` is trained on ~124M tweets.
Emoji are not out-of-distribution for it — they are among the most
sentiment-bearing tokens it ever saw, and its tokenizer holds learned
representations for them. Stripping emoji would **destroy signal while looking
like cleaning**. 14.0% of YouTube units carry emoji.

So the rule is not "remove non-text". It is:

| | |
|---|---|
| **Keep** what the model was trained on | emoji, capitalisation, casual punctuation |
| **Remove** what it never saw | HTML markup, control and zero-width characters |
| **Normalise** what it saw in one canonical form | URLs → `http`, `@name` → `@user` |

The URL/mention convention is not invented — it is the preprocessing published
on the checkpoint's own model card. Feeding a raw URL is a distribution mismatch
in the same way `<br />` is.

A unit that is *only* emoji has polarity but no analysable opinion and no aspect
can attach to it. `is_emoji_only()` flags those for the noise filter (28 units in
Amazon) rather than stripping them here.

### GIFs, images, stickers

**No ingestion path exists.** Both collectors read text fields only — Amazon's
review body and YouTube's comment text. There is no code that requests, stores
or decodes binary media, so it cannot enter the corpus.

This is worth stating precisely, because *"we do not handle GIFs"* and *"GIFs
cannot reach our pipeline"* are very different answers. Ours is the second.

### Outstanding

Prevalence is measured; **impact is not yet**. Whether markup actually changes
the model's output requires running both forms through RoBERTa:

```
python -m src.eval.diagnose_inputs --sentiment
```

This reports label-flip rate and mean probability shift. Until it runs, the
honest statement is *"markup is present in 13.1% of Amazon units and is now
removed"* — not *"sentiment was wrong"*.

**Cost if adoption is warranted:** `data/sentiment_cache.jsonl` is keyed on a
hash of the text. Cleaning changes the text, so all 18,607 cached inferences are
invalidated and the corpus needs a ~40-minute re-run.

---

## Q2. Where is sentiment analysis happening, and in which factor?

**Sentiment feeds exactly 2 of the 6 factors.** Verified against
`src/trust/factors.py`.

| Factor | Uses sentiment? | What it consumes instead / how |
|---|---|---|
| f1 Authenticity | No | φ, fabrication probability |
| f2 Reviewer Credibility | No | c(u), author metadata |
| f3 Sponsorship Independence | No | σ and the disclosure flag |
| **f4 Cross-Platform Agreement** | **Yes — primary** | full per-unit distribution `P_u` |
| **f5 Temporal Consistency** | **Yes — secondary** | `sentiment_label`, to subset positive units |
| f6 Evidence Sufficiency | No | ω, evidence mass |

### f4 — the primary consumer, and the project's central claim

Per-unit sentiment distributions are aggregated into a per-source distribution,
weighted by `ω(u) = λ_s(u)·(1−φ(u))`:

```
Q_s(k) = Σ_{u∈C_s} ω(u)·P_u(k) / Σ_{u∈C_s} ω(u)
f4     = exp( −d̄ / 0.35 ),  d̄ = mean over source pairs of √JSD(Q_a, Q_b)
```

**f4 carries weight 0.25 — jointly the highest of the six.** So although
sentiment touches only two factors, it is load-bearing for the most heavily
weighted one. That is precisely why calibration was the metric that mattered in
E3a: f4 compares *soft distributions*, so a model that is 94% accurate but
over-confident would manufacture apparent platform disagreement.

**Implementation detail worth knowing:** f4 calls
`source_direction_distributions` — a **two-bin** (positive/negative) form in
which neutral mass *abstains proportionally* rather than counting as a third
position. A unit at 95% neutral contributes 5% of a vote. The three-bin
distribution is retained as the **reporting** view (*"battery: Amazon 88%
positive"*). The reason is measured: neutral rate is a platform-level constant,
not a product property — correlation between the two sources' neutral rates
across products is **−0.032**, i.e. none.

### f5 — the secondary consumer

`_f5_penalty` computes burstiness twice: over all credible units, and over
positive-sentiment units alone, taking the worse. The reasoning is that **a
review campaign is a burst of praise**, whereas a burst of complaints after a bad
firmware update is genuine signal about the product and should not be penalised
identically.

### The framing that matters

**The Trust Score is deliberately not mostly about sentiment.** It measures
whether opinion can be *believed*, not what the opinion *is* — that separation is
the project's entire thesis. Sentiment enters as evidence for a credibility
argument (*do commercially asymmetric platforms tell the same story?*), never as
the thing being scored.

Sentiment is also consumed **outside** the Trust Score entirely: aspect-level
dashboard rows, RAG retrieval metadata, and recommendation ranking.

---

## Status of both findings

| | |
|---|---|
| `src/preprocess/clean.py` | built, 31 tests |
| `src/eval/diagnose_inputs.py` | built, reproduces every number above |
| Full suite | 365 passing |
| Corpus re-inference | **not yet run** — pending the `--sentiment` impact measurement |
