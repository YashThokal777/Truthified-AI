# Problem Statement — Truthified AI

*2026-07-28. Replaces synopsis §4. Objectives are in `OBJECTIVES.md`.*

---

## Statement

Online reviews now mediate a large share of purchasing decisions, yet their
evidentiary value has been eroded by three developments: fabricated reviews generated
cheaply and at scale, promotional content published without disclosure, and opinion
fragmented across platforms whose commercial incentives differ. The systems available
to consumers address none of these. They report a single aggregate rating that
conflates two logically independent quantities — what users think of a product, and
whether those users can be believed — while assuming the honesty of the evidence from
which that rating is derived. Where such systems remove suspicious reviews they do so
silently, offering no account of what was removed or how much of the remainder
deserves belief.

Prior research is fragmented in a way that limits its practical value. Credibility
models operate within a single platform and are seldom validated across sources;
explainability techniques interpret individual classifiers but do not compose several
credibility signals into one product-level measure; and review-oriented retrieval
systems draw from unfiltered corpora, leaving them liable to ground answers in the
very fabrications a user needs protection from.

The burden of credibility assessment therefore falls entirely on the consumer, who
must reconcile contradictory evidence with no indication of which sources to trust.
There is accordingly a need for a system that assesses the authenticity and
credibility of review evidence across multiple independent sources, and that:

- treats systematic disagreement between sources of differing commercial incentive
  **not as noise to be averaged away but as a measurable credibility signal in its own
  right**;
- quantifies the degree to which those sources corroborate one another, and presents
  the result in a decomposable and examinable form, accompanied by an explicit
  statement of uncertainty;
- constrains any answer it generates to the evidence it judges genuine, rather than
  retrieving from the corpus indiscriminately;
- and declines to issue a judgement where the available evidence is too thin to
  support one.

Truthified AI (TRF AI) is directed to this problem.

---

## What changed from the version supplied

The three paragraphs are kept substantially intact. Five changes:

**1. Fixed `productlevel` → `product-level`.** A line-break artefact.

**2. Added the conflation sentence to paragraph 1.** The original said available
systems "report ratings and summaries while assuming the honesty of the underlying
evidence". That is true but understates the point. The sharper claim — and the one the
whole project rests on — is that a rating *conflates two logically independent
quantities*. Without it, the reader is not told why reporting credibility separately
is necessary rather than merely nice.

**3. Added cross-platform disagreement as a signal — the most important addition.**
The supplied version notes that platforms have differing commercial incentives, then
never uses the observation. It is the project's headline contribution and it was
absent from the statement of need. As written, a reader could satisfy every stated
requirement without ever exploiting platform asymmetry.

**4. Closed the retrieval thread.** Paragraph 2 criticises retrieval systems for
drawing on unfiltered corpora, but the original statement of need did not say the
system fixes this. Raising a gap and not claiming it is a loose end an examiner will
notice.

**5. Added uncertainty and the refusal path.** Both are distinctive commitments —
the confidence interval and the INSUFFICIENT EVIDENCE gate — and both were missing.

### Not changed

The formal register is preserved throughout. The paragraph order, the three-part
structure of paragraph 1, and the three-part structure of the prior-work gap in
paragraph 2 are all as supplied.

---

## Why this version works where synopsis §4 did not

The approved §4 opened *"To design and implement a cross-platform review intelligence
system that…"* — which describes the system to be built and assumes the solution in
its first six words. It is an objective, not a problem statement.

The version above states a difficulty that exists whether or not this project happens,
explains why prior work has not resolved it, and only then names the project. That
ordering is what an examiner asking *"what problem does this solve?"* is looking for.

---

## What would count as a solution

Not part of the statement itself, but it should be answerable from it. The problem is
addressed only if all four hold:

| | Criterion |
|---|---|
| **1** | The measure **agrees with blind human judgement** of evidence trustworthiness — Spearman ρ ≥ 0.60, three annotators rating independently without sight of system output |
| **2** | It **outperforms the raw star rating** and four further baselines, including a review-count-only baseline |
| **3** | Every reported value **decomposes into named factors** and **traces back** to the individual opinions producing it |
| **4** | The system **declines to score** below an evidence threshold derived from interval width rather than chosen by hand |

**Criterion 2 decides whether the work was worth doing.** A measure correlating with
human judgement at ρ = 0.65 is uninteresting if the star rating already achieves 0.63.

---

## Explicitly out of scope

Stating these prevents the work being assessed against a problem it never claimed:

- **Not a judgement of product quality.** The measure concerns the credibility of the
  *evidence*, not the merit of the product. A well-made product may have an
  untrustworthy evidence base, and the reverse also holds.
- **Not an authoritative determination.** The system is decision *support*: it makes
  the reliability of opinion examinable and leaves the decision to the reader.
- **Not platform policing.** The aim is to characterise one product's evidence base,
  not to detect every fabricated review in a corpus.
- **Not real-time monitoring.** Assessment is performed on request.

---

## Constraints discovered once the system ran on real data

None of these were visible until the pipeline processed real evidence, and each
narrows the problem as originally posed:

| Finding | Consequence for the problem as stated |
|---|---|
| Undisclosed promotion is **structurally unmeasurable in retail review text** — Amazon's incentivised-review population was removed by FTC-driven policy in October 2016, leaving 14 disclosures in 52,000 units and 1 in 4,689 video comments | Paragraph 1 correctly identifies undisclosed promotion as a problem in the world. Detecting it requires **creator-published content**, not audience opinion — a scoping decision, not a retreat from the claim |
| Only **26%** of collected video-platform comments are usable opinions about the product | Cross-platform comparison is limited far more by upstream identity resolution than by the comparison method itself |
| Sources occupy **non-overlapping time windows**, so pooling their timestamps manufactures apparent burstiness | Temporal analysis must be computed per source and combined, never pooled |

**The factor arithmetic was correct throughout** — all 82 verification checks pass and
none has ever failed. Every constraint above lay in the *data reaching* the formula
rather than in the formula itself.

---

## Plain-language version

*Retained in case a simpler register is wanted for a presentation or viva opening.*

Most people read online reviews before buying. That only works if the reviews are
real, and many are not — fake reviews are written at scale and sold cheaply, paid
promotions often appear without saying they were paid for, and the same product gets
described very differently depending on which site you read.

A shopper looking at 4.6 stars cannot tell whether that number came from hundreds of
genuine buyers or from a paid campaign. The two look identical. A star rating tells
you what people said; it does not tell you whether to believe them, and every current
platform rolls those two questions into one number.

Existing tools do not close the gap. They judge one review at a time, so you never
learn whether the evidence as a whole can be trusted. When a platform removes
suspicious reviews it does so quietly. And systems that answer questions about
products read from unfiltered reviews, so they can repeat the fake content the user
needed protecting from.

There is also a clue nobody uses. A five-star review on a shopping site turns directly
into a sale; the same praise in an anonymous forum earns nobody anything. So when a
shopping site and a discussion forum tell very different stories about the same
product, that disagreement is itself worth measuring.

**The problem, then:** given a product and the public opinion about it spread across
platforms with different reasons to tolerate fake content, produce a score saying how
far that evidence can be trusted — one that breaks into parts the reader can inspect,
links back to the actual reviews, states how confident it is, and is withheld entirely
when there is too little evidence to justify it.
