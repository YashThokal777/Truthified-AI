"""
Turn a fetched transcript into product evidence: which passages are about
the product, and did the creator say who paid for the video.

THREE JOBS, DELIBERATELY SEPARATE
    1. PASSAGE EXTRACTION -- a ten-minute review is not ten minutes of
       product opinion. It opens with a channel intro, closes with a
       subscribe plug, and wanders. Only the passages actually describing
       the product become evidence, and the DROPPED ones are kept too, with
       a reason, because "why did you use these twelve passages and not the
       other forty" is a question a reader is entitled to ask.

    2. SPONSORSHIP DISCLOSURE -- did the creator SAY it, in words, in the
       video. This is a different signal from YouTube's
       `has_paid_product_placement` flag (a checkbox the creator ticks, in
       youtube_video_cache.jsonl), and comparing the two is the point: the
       flag under-reports, and a creator who discloses aloud is behaving
       more honestly than one who neither ticks nor says.

    3. UNIT CONSTRUCTION -- exactly ONE OpinionUnit per video. See
       ONE UNIT PER VIDEO below; this is the load-bearing decision.

ONE UNIT PER VIDEO, NOT ONE PER PASSAGE
    Tempting to emit each product passage as its own unit -- a 964-word
    transcript would yield ~15 of them and the corpus would look richer.
    It would break three things at once:

      f5  every passage carries the SAME video timestamp, so fifteen units
          land in the same instant and the arrival pattern reads as an
          extreme coordinated burst. f5 would score a normal review video
          the way it scores an astroturfing campaign.
      N_MIN  one video alone would clear the 20-unit refusal gate, so a
          product with a single review video and nothing else would become
          "scorable" on one person's opinion. That is precisely the
          degenerate case constants.N_MIN and F_MIN exist to prevent (see
          the Hindware chimney note in constants.py: 402 units, one
          platform, score 100.0, meaningless).
      f2  one creator counted fifteen times, so a single author's
          credibility would dominate a product's f2 by weight of repetition.

    One unit per video keeps all three honest. Nothing is lost analytically:
    absa.polarities_for_unit already works clause-by-clause WITHIN a unit,
    so per-aspect sentiment survives intact.

WHY SENTIMENT IS COMPUTED HERE AND NOT LEFT TO apply_sentiment
    sentiment.py pins max_length=512 (its own comment explains why: the
    tokenizer config leaves model_max_length unset and long text crashes the
    batch). A 964-word median transcript is roughly 1,300 tokens, so
    apply_sentiment would silently score the FIRST THIRD -- the channel
    intro -- and label the whole review from it.

    So each kept passage is scored separately and the distributions are
    combined, weighted by passage length. apply_sentiment then skips these
    units, because it only scores units whose sentiment_label is still None.
    That is an existing, documented guard, not a change to that module.

WHY THE NEGATION GUARD IS NOT OPTIONAL
    fake_detect.py already recorded what happens without one: regexing for
    sponsorship language over descriptions matched 47% of them on affiliate
    boilerplate, and the disclosure hits it did find were NEGATIONS -- "I am
    in no way sponsored by Logitech". A detector that reads that sentence as
    a sponsorship disclosure is worse than no detector, because it converts
    an explicit statement of independence into evidence of the opposite.

Run:
    python -m src.intelligence.transcript_evidence --self-test
    python -m src.intelligence.transcript_evidence --build
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

from src.collect.youtube_transcript import RAW_CACHE, load_raw_cache
from src.intelligence.absa import ASPECT_PATTERNS

# Imported rather than redefined, deliberately. These two encode "this text
# addresses the video/creator, not the product", and that definition must be
# identical for a comment and for a transcript outro -- two copies would drift
# and the system would start disagreeing with itself about what a channel plug
# is. They are module-private in relevance.py because nothing outside that
# module needed them until now.
from src.intelligence.relevance import _META_COMMENTARY_RE, _VIDEO_ADDRESS_RE

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
VIDEO_CACHE = DATA_DIR / "youtube_video_cache.jsonl"
META_CACHE = DATA_DIR / "meta_cache.jsonl"
UNIT_CACHE = DATA_DIR / "youtube_transcript_cache.jsonl"

SOURCE = "youtube_transcript"

# Auto-captions arrive as 2-8 word fragments with no punctuation, so sentence
# splitting is not available -- passages are built by word count instead.
#
# 45 IS MEASURED, NOT ASSUMED. Passage width is a genuine precision/recall
# trade-off: too wide and a channel plug drags neighbouring product content out
# with it (classify_passage drops the whole passage), too narrow and a spoken
# sentence is split so neither half reads as product content. Measured over the
# 23 usable transcripts (26,073 words), 2026-08-29:
#
#     window   evidence words kept   retained   lost with a plug
#       20            16,253           62.3%          454
#       30            18,725           71.8%          638
#       45            20,771           79.7%          909
#       60            21,832           83.7%        1,205
#
# Counted in WORDS, not passages: by passage count narrower windows look
# better (700 kept at w=20 vs 434 at w=45), but that is an artifact of
# chopping the same speech into more pieces -- it retains LESS actual
# evidence. 45 takes the knee: the 30->45 step buys 2,046 words for 271 lost,
# while 45->60 buys only 1,061 for 296 and widens each passage enough that a
# single aspect word starts carrying a mostly-irrelevant passage into the
# evidence.
PASSAGE_TARGET_WORDS = 45

_ASPECT_RE = re.compile("|".join(ASPECT_PATTERNS.values()), re.I)

# Generic first-hand-use vocabulary, for passages that describe the product
# without naming a taxonomy aspect ("I've been carrying it around all week").
_EXPERIENCE_RE = re.compile(
    r"\b(use[ds]?|using|works?|worked|bought|buy|price|cost|worth|quality|"
    r"feel[s]?|felt|weigh|size|fit|setup|set up|install|charge|last(s|ed)?|"
    r"recommend|complaint|problem|issue|honest|compare[ds]?|versus|vs\b)", re.I)

# HIGH-PRECISION ONLY. Looser patterns were written first, run over the 23
# usable transcripts, and REJECTED on the evidence -- every hit they produced
# was a false positive drawn from ordinary review language:
#
#   "for free"      -> "offers 24 hour loop recording to the cloud FOR FREE"
#                      (a product feature, not a gift to the reviewer)
#   "provided by"   -> "my current modem PROVIDED TO ME BY Mediacom"
#                      (the reviewer's own ISP hardware, part of the test rig)
#   "sent to me" /
#   "gave me"       -> matched inside passages about handling the product
#
# That is the same trap fake_detect.py already documented for descriptions
# (47% matched on affiliate boilerplate; the disclosure hits were negations),
# arriving here through a different door: in a tech review, the vocabulary of
# GIFTING and the vocabulary of PRODUCT FEATURES overlap almost completely.
#
# The patterns below are the unambiguous ones. Measured 2026-08-29 over 23
# transcripts (26,073 words): ZERO hits, in any category. That is reported as
# the finding rather than loosened until something fires -- E11 reached the
# same place for f3 from the other direction ("there is no affiliate content
# in retail reviews", disclosure 0.03% of units, 93.7% of products at zero).
# These will fire on a genuinely sponsored video; they do not invent one.
#
# CONSEQUENCE, stated plainly: spoken-disclosure detection currently
# contributes nothing on this corpus. It UNDER-counts by construction, exactly
# as f3's platform flag does, and must be described that way -- never as
# "no sponsored videos were found".
_PAID_RE = re.compile(
    r"\b(this (video|one) is sponsored|sponsored by|paid (partnership|promotion)|"
    r"brought to you by|thanks (?:you )?to \w+ for sponsoring|#ad|"
    r"in partnership with)\b", re.I)
_GIFTED_RE = re.compile(
    r"\b(sent me (?:this|these|a|the)[\w\s]{0,20}?(?:to|for) review|"
    r"review (?:unit|sample)|press (?:sample|unit)|gifted me|"
    r"sent me a free)\b", re.I)
_AFFILIATE_RE = re.compile(
    r"\b(affiliate link|use (my|the) (code|link)|discount code|promo code)\b",
    re.I)

# Looked for in the ~60 characters BEFORE a sponsorship match. See WHY THE
# NEGATION GUARD IS NOT OPTIONAL.
_NEGATION_RE = re.compile(
    r"\b(not|isn'?t|wasn'?t|aren'?t|no way|never|nobody|no one|didn'?t|"
    r"don'?t|doesn'?t|without)\b", re.I)
_NEGATION_WINDOW = 60


def segments_to_passages(segments: Sequence[dict],
                         target_words: int = PASSAGE_TARGET_WORDS) -> list[dict]:
    """
    Group caption fragments into passages of roughly `target_words`.

    Each passage keeps the start time of its FIRST fragment, which is what
    makes a citation deep-linkable (`watch?v=ID&t=NNs`) -- the reader can
    jump to the moment and hear the sentence for themselves. That is the
    single most verifiable thing this feature produces, so the timestamp is
    carried from here all the way to the UI rather than dropped after
    extraction.
    """
    passages: list[dict] = []
    buf: list[str] = []
    start: Optional[float] = None
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        if start is None:
            start = float(seg.get("start") or 0.0)
        buf.append(text)
        if sum(len(t.split()) for t in buf) >= target_words:
            passages.append({"start": start, "text": " ".join(buf)})
            buf, start = [], None
    if buf:
        passages.append({"start": start or 0.0, "text": " ".join(buf)})
    return passages


def classify_passage(text: str, product_terms: Sequence[str] = ()) -> tuple[bool, Optional[str]]:
    """
    (keep, drop_reason) for one passage.

    Order is deliberate. A passage that both plugs the channel AND mentions
    the product ("link in the description if you want to grab this speaker")
    is dropped as a plug: its purpose is the sale, not the assessment, and
    counting it as product opinion is the error that started this whole
    piece of work.
    """
    if _VIDEO_ADDRESS_RE.search(text) or _META_COMMENTARY_RE.search(text):
        return False, "channel_plug"
    if _sponsorship_hit(text)[0]:
        # Real evidence about who paid, but not an opinion about the product.
        # Routed to detect_disclosure instead of into the evidence text.
        return False, "sponsor_read"
    low = text.lower()
    if any(t in low for t in product_terms):
        return True, None
    if _ASPECT_RE.search(text) or _EXPERIENCE_RE.search(text):
        return True, None
    return False, "no_product_content"


def _sponsorship_hit(text: str) -> tuple[Optional[str], Optional[re.Match], bool]:
    """
    (kind, match, negated) for the first sponsorship cue in `text`.

    `negated` is returned rather than silently discarded so callers can tell
    "no sponsorship language at all" from "an explicit denial of
    sponsorship" -- different facts, and the second is worth surfacing.
    """
    for kind, rx in (("paid", _PAID_RE), ("gifted", _GIFTED_RE),
                     ("affiliate", _AFFILIATE_RE)):
        m = rx.search(text)
        if not m:
            continue
        window = text[max(0, m.start() - _NEGATION_WINDOW):m.start()]
        return kind, m, bool(_NEGATION_RE.search(window))
    return None, None, False


def detect_disclosure(passages: Sequence[dict]) -> Optional[dict]:
    """
    The creator's own spoken disclosure, if there is one.

    Returns the QUOTE and its timestamp, never a bare boolean: a reader who
    is told "this video is sponsored" should be able to check that claim in
    one click, and a boolean cannot be checked at all. `paid` outranks
    `gifted` outranks `affiliate` -- a video that is both sponsored and has
    affiliate links is reported as sponsored, the stronger fact.
    """
    best = None
    rank = {"paid": 3, "gifted": 2, "affiliate": 1}
    for p in passages:
        kind, m, negated = _sponsorship_hit(p["text"])
        if not kind or negated:
            continue
        if best is None or rank[kind] > rank[best["kind"]]:
            best = {"kind": kind, "quote": p["text"].strip()[:300],
                    "start": p["start"], "phrase": m.group(0)}
    return best


def extract(segments: Sequence[dict],
            product_terms: Sequence[str] = (),
            target_words: int = PASSAGE_TARGET_WORDS) -> dict:
    """Full extraction for one video: kept passages, dropped ones, disclosure.

    `target_words` is exposed because passage width is a real trade-off, not
    a constant to hide: too wide and a channel plug drags neighbouring
    product content out with it (classify_passage drops the whole passage);
    too narrow and a spoken sentence is split across passages so neither
    half reads as product content. See PASSAGE_TARGET_WORDS for the measured
    setting.
    """
    passages = segments_to_passages(segments, target_words=target_words)
    kept, dropped = [], []
    for p in passages:
        keep, reason = classify_passage(p["text"], product_terms)
        (kept if keep else dropped).append(
            p if keep else {**p, "reason": reason})
    return {"kept": kept, "dropped": dropped,
            "disclosure": detect_disclosure(passages),
            "n_passages": len(passages)}


# ------------------------------------------------------------------ helpers

def load_video_meta(path: Optional[Path] = None) -> dict[str, dict]:
    """{video_id: record} from youtube_video_cache.jsonl.

    Supplies three things the transcript endpoint cannot: the creator's
    channel (author identity for f2), the real publication date (an OBSERVED
    timestamp for f5, not a proxy), and YouTube's own paid-placement flag
    (the second sponsorship signal this module's detection is compared
    against).
    """
    path = path or VIDEO_CACHE
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                out[rec["video_id"]] = rec
    return out


def product_terms_for(product_id: str, meta: dict) -> list[str]:
    """Lowercase title/brand tokens used to spot passages naming the product."""
    rec = meta.get(product_id) or {}
    terms = set()
    brand = (rec.get("brand") or "").strip().lower()
    if len(brand) > 2:
        terms.add(brand)
    title = (rec.get("canonical_title") or "").lower()
    for tok in re.findall(r"[a-z0-9]{4,}", title)[:6]:
        terms.add(tok)
    return sorted(terms)


def load_product_meta(path: Optional[Path] = None) -> dict[str, dict]:
    path = path or META_CACHE
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                out[rec["product_id"]] = rec
    return out


def _author_hash(video_meta: Optional[dict], video_id: str) -> str:
    """
    SHA-256 of the CHANNEL, not the video.

    A creator who reviews six products is one author, and f2's per-author
    shrinkage should see them that way; hashing the video id instead would
    make every video a first-time reviewer. Falls back to the video id only
    when the video is absent from the metadata cache, which is honest -- an
    unknown channel is not the same author as another unknown channel. The
    fallback no longer fires on the evaluation set: all 452 known review
    videos have a metadata record as of the 2026-09-09 fetch, up from 387.
    """
    channel = (video_meta or {}).get("channel_title")
    basis = f"channel:{channel}" if channel else f"video:{video_id}"
    return hashlib.sha256(basis.encode("utf-8")).hexdigest()


def _aggregate_sentiment(passages: Sequence[dict], analyse) -> tuple[Optional[str], Optional[dict]]:
    """
    One sentiment verdict for the whole transcript, from per-passage scores
    weighted by passage length.

    Length-weighted because a 60-word account of a defect is a bigger part
    of what the review SAYS than a 10-word aside, and an unweighted mean
    would let a handful of short filler passages outvote it.
    """
    texts = [p["text"] for p in passages if p.get("text")]
    if not texts:
        return None, None
    results = analyse(texts)
    totals: dict[str, float] = {}
    total_w = 0.0
    for p, res in zip(passages, results):
        scores = res.get("scores") or res
        w = float(len(p["text"].split())) or 1.0
        total_w += w
        for k, v in scores.items():
            totals[k] = totals.get(k, 0.0) + w * float(v)
    if not totals or total_w == 0:
        return None, None
    avg = {k: v / total_w for k, v in totals.items()}
    return max(avg, key=avg.get), avg


def build_units(analyse=None, limit: Optional[int] = None) -> list[dict]:
    """
    Build OpinionUnit-shaped cache rows, one per usable transcript.

    Written to UNIT_CACHE so the rest of the pipeline reads transcripts the
    same way it reads every other source -- through
    amazon_loader.opinion_unit_from_cache_dict -- rather than needing a
    bespoke path.
    """
    if analyse is None:
        from src.intelligence.sentiment import analyze_sentiment_batch

        def analyse(texts):
            return analyze_sentiment_batch(texts, batch_size=32)

    raw = load_raw_cache()
    vmeta = load_video_meta()
    pmeta = load_product_meta()

    usable = [r for r in raw.values() if r.get("status") == "ok"]
    if limit:
        usable = usable[:limit]

    rows = []
    for rec in usable:
        vid, pid = rec["video_id"], rec["product_id"]
        vm = vmeta.get(vid)
        ex = extract(rec["segments"], product_terms_for(pid, pmeta))
        if not ex["kept"]:
            continue  # a transcript with no product passage is not evidence

        label, scores = _aggregate_sentiment(ex["kept"], analyse)
        published = (vm or {}).get("published_at")
        ts = None
        if published:
            ts = published.replace("Z", "+00:00")

        rows.append({
            "text": " ".join(p["text"] for p in ex["kept"]),
            "source": SOURCE,
            "timestamp": ts,
            "author_hash": _author_hash(vm, vid),
            "rating": None,
            "product_id": pid,
            "source_url": f"https://www.youtube.com/watch?v={vid}",
            "sentiment_label": label,
            "sentiment_scores": scores,
            "video_sponsored": (vm or {}).get("has_paid_product_placement"),
            "transcript_passages": ex["kept"],
            "transcript_dropped": ex["dropped"],
            "sponsorship_disclosure": ex["disclosure"],
            "built_at": datetime.now(timezone.utc).isoformat(),
        })

    UNIT_CACHE.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8")
    return rows


LIVE_MAX_VIDEOS = 3


def live_transcript_units(video_ids: Sequence[str], product_id: str,
                          video_meta: Optional[dict] = None,
                          max_videos: int = LIVE_MAX_VIDEOS,
                          analyse=None) -> list:
    """
    OpinionUnits for a live assessment, built straight into memory.

    CAPPED AND FAIL-SOFT ON PURPOSE. The transcript endpoint rate-limits by
    IP and WILL block a caller that hammers it -- this project hit exactly
    that during bulk collection, after roughly 40 consecutive fetches (see
    youtube_transcript.fetch_all). A dashboard request must never be the
    thing that triggers a block, and must never fail because one is already
    in force, so: at most `max_videos` per assessment, already-cached
    transcripts cost nothing, and ANY failure yields zero transcript units
    rather than an error. A live assessment losing this evidence is a
    degraded answer; a live assessment crashing is not an answer at all.

    Returns [] rather than raising, in every failure mode.
    """
    from src.collect.youtube_transcript import (ALLOWED_LANGUAGES,
                                                MIN_TRANSCRIPT_WORDS,
                                                fetch_one, load_raw_cache)
    from src.preprocess.schema import OpinionUnit

    if not video_ids:
        return []
    if analyse is None:
        from src.intelligence.sentiment import analyze_sentiment_batch

        def analyse(texts):
            return analyze_sentiment_batch(texts, batch_size=32)

    try:
        cached = load_raw_cache()
    except Exception:
        cached = {}
    vmeta = video_meta or {}
    pmeta = load_product_meta()
    terms = product_terms_for(product_id, pmeta)

    out = []
    fetched_this_call = 0
    for vid in list(video_ids)[:max_videos]:
        rec = cached.get(vid)
        if rec is None:
            if fetched_this_call >= max_videos:
                break
            try:
                rec = fetch_one(vid, product_id)
                fetched_this_call += 1
            except Exception:
                continue
            if rec.get("status") == "blocked":
                break  # stop immediately; see the docstring
        if rec.get("status") != "ok":
            # Re-check the gates for records that predate them rather than
            # trusting a stale status string.
            if (rec.get("language_code") not in ALLOWED_LANGUAGES
                    or (rec.get("n_words") or 0) < MIN_TRANSCRIPT_WORDS
                    or not rec.get("segments")):
                continue
        try:
            ex = extract(rec.get("segments") or [], terms)
            if not ex["kept"]:
                continue
            label, scores = _aggregate_sentiment(ex["kept"], analyse)
            vm = vmeta.get(vid) or {}
            published = vm.get("published_at")
            ts = None
            if published:
                ts = datetime.fromisoformat(published.replace("Z", "+00:00"))
            out.append(OpinionUnit(
                text=" ".join(p["text"] for p in ex["kept"]),
                source=SOURCE,
                timestamp=ts,
                author_hash=_author_hash(vm, vid),
                rating=None,
                product_id=product_id,
                source_url=f"https://www.youtube.com/watch?v={vid}",
                sentiment_label=label,
                sentiment_scores=scores,
                video_sponsored=vm.get("has_paid_product_placement"),
                transcript_passages=ex["kept"],
                transcript_dropped=ex["dropped"],
                sponsorship_disclosure=ex["disclosure"],
            ))
        except Exception:
            continue
    return out


# ---------------------------------------------------------------- self-test

def _self_test() -> None:
    ok = True

    def check(name, cond):
        nonlocal ok
        if not cond:
            ok = False
        print(f"  {'OK' if cond else 'FAIL'}: {name}")

    segs = [{"start": 0.0, "text": "hey guys welcome back to the channel"},
            {"start": 3.0, "text": "make sure to like and subscribe"},
            {"start": 6.0, "text": "the battery lasted about eight hours"},
            {"start": 9.0, "text": "but it got quite warm during gaming"}]
    ps = segments_to_passages(segs, target_words=6)
    check("passages carry a start time", all("start" in p for p in ps))
    check("passages are produced", len(ps) >= 2)

    check("channel plug dropped",
          classify_passage("make sure to like and subscribe") == (False, "channel_plug"))
    check("aspect passage kept",
          classify_passage("the battery lasted about eight hours")[0] is True)
    check("experience passage kept",
          classify_passage("I have been using it all week and it works well")[0] is True)
    check("empty chatter dropped",
          classify_passage("anyway moving on to the next thing here")
          == (False, "no_product_content"))
    check("product name keeps an otherwise bare passage",
          classify_passage("so the zebronics here is what we have",
                           product_terms=["zebronics"])[0] is True)

    # Sponsorship + the negation guard
    d = detect_disclosure([{"start": 5.0, "text": "this video is sponsored by acme"}])
    check("spoken sponsorship detected", d is not None and d["kind"] == "paid")
    check("disclosure carries a quote and timestamp",
          d is not None and d["quote"] and d["start"] == 5.0)
    check("NEGATED sponsorship is not a disclosure",
          detect_disclosure(
              [{"start": 1.0, "text": "I am in no way sponsored by logitech"}]) is None)
    check("'sent me this to review' detected as gifted",
          (detect_disclosure([{"start": 2.0, "text": "acme sent me this to review"}])
           or {}).get("kind") == "gifted")
    # The rejected loose patterns, pinned so they cannot creep back in.
    check("a product feature described as free is NOT a disclosure",
          detect_disclosure([{"start": 1.0, "text":
              "it offers 24 hour cloud recording for free"}]) is None)
    check("the reviewer's own ISP hardware is NOT a disclosure",
          detect_disclosure([{"start": 1.0, "text":
              "this is my current modem provided to me by Mediacom"}]) is None)
    check("paid outranks affiliate",
          (detect_disclosure([
              {"start": 1.0, "text": "affiliate link below"},
              {"start": 2.0, "text": "this video is sponsored by acme"},
          ]) or {}).get("kind") == "paid")

    # Length-weighted aggregation, with a stub analyser
    def stub(texts):
        out = []
        for t in texts:
            if "terrible" in t:
                out.append({"scores": {"negative": 0.9, "neutral": 0.05, "positive": 0.05}})
            else:
                out.append({"scores": {"positive": 0.9, "neutral": 0.05, "negative": 0.05}})
        return out

    long_neg = {"text": "terrible " * 40, "start": 0.0}
    short_pos = {"text": "good", "start": 1.0}
    label, _ = _aggregate_sentiment([long_neg, short_pos], stub)
    check("long passage outweighs a short one", label == "negative")

    # Narrow window on purpose: this checks the CLASSIFICATION path, and at
    # the default 45-word width these four short fragments merge into a
    # single passage, which is a windowing question measured separately (see
    # PASSAGE_TARGET_WORDS) rather than what this assertion is about.
    ex = extract(segs, product_terms=[], target_words=6)
    check("extract keeps the product passage and drops the plug",
          any("battery" in p["text"] for p in ex["kept"])
          and any(p.get("reason") == "channel_plug" for p in ex["dropped"]))
    check("dropped passages carry a reason",
          all("reason" in p for p in ex["dropped"]))

    print("\nSELF-TEST", "PASSED" if ok else "FAILED")
    if not ok:
        raise SystemExit(1)


# --------------------------------------------------------------- validation

def _validate() -> None:
    """
    Precision/recall against data/annotation/transcript_dev_set.csv --
    29 real, hand-labelled passages from actually-fetched transcripts (see
    src/eval/build_transcript_dev_set.py for how each row was chosen and
    labelled, and why). Same honest framing as relevance.py's dev set: a
    developer-labelled sanity check, not human-validation data.

    Unlike relevance.py's _validate(), this needs no corpus lookup: every
    row carries the exact text classify_passage()/detect_disclosure() run
    against, since both are pure functions of text (plus optional product
    terms) rather than something computed once and cached on a unit.

    HONEST GAP, stated plainly rather than hidden in the numbers: every
    transcript fetched so far contains ZERO genuine paid/gifted/affiliate
    disclosure spoken cleanly within one passage -- this module's own
    docstring already reports that finding over the 23-transcript sample.
    The dev set's one positive disclosure example is real speech
    (2Me1Acf93zk) but had to be reassembled across a passage-window boundary
    to test the REGEX itself in isolation from that windowing gap -- see
    src/eval/build_transcript_dev_set.py's own note on that row. If the dev
    set ever ends up with zero positive examples (e.g. after a future
    relabelling), recall prints "n/a" rather than a fabricated number.
    """
    import csv
    from pathlib import Path

    dev_path = (Path(__file__).resolve().parents[2] / "data" / "annotation"
                / "transcript_dev_set.csv")
    if not dev_path.exists():
        print(f"  No dev set at {dev_path}. Run "
              "`python -m src.eval.build_transcript_dev_set` to regenerate it -- "
              "it hand-labels real cached transcript passages, so it only "
              "covers whatever has actually been fetched, not a fixed target.")
        return

    rows = list(csv.DictReader(dev_path.open(encoding="utf-8")))

    keep_true, keep_pred = [], []
    reason_matches = reason_total = 0
    disc_true, disc_pred = [], []

    for row in rows:
        text = row["text"]
        expected_keep = int(row["expected_keep"])
        keep, reason = classify_passage(text)
        keep_true.append(expected_keep)
        keep_pred.append(1 if keep else 0)

        if expected_keep == 0:
            reason_total += 1
            if reason == row["expected_reason"]:
                reason_matches += 1

        disc = detect_disclosure([{"start": 0.0, "text": text}])
        disc_true.append(0 if row["expected_disclosure"] == "none" else 1)
        disc_pred.append(0 if disc is None else 1)

    def prf(y_true, y_pred):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
        precision = tp / (tp + fp) if (tp + fp) else float("nan")
        recall = tp / (tp + fn) if (tp + fn) else float("nan")
        return precision, recall, tp, fp, fn

    print(f"  {len(rows)} hand-labelled real passages "
          "(data/annotation/transcript_dev_set.csv)")

    p, r, tp, fp, fn = prf(keep_true, keep_pred)
    print(f"  classify_passage KEEP    precision={p:.3f}  recall={r:.3f}  "
          f"(tp={tp} fp={fp} fn={fn})")
    if reason_total:
        print(f"  drop reason matches expected on the {reason_total} rows "
              f"labelled as dropped: {reason_matches}/{reason_total}")

    n_pos_disc = sum(disc_true)
    p, r, tp, fp, fn = prf(disc_true, disc_pred)
    recall_str = "n/a (0 real positive examples in the fetched corpus)" if n_pos_disc == 0 else f"{r:.3f}"
    print(f"  detect_disclosure FIRED  precision={p:.3f}  recall={recall_str}  "
          f"(tp={tp} fp={fp} fn={fn})")


def main(argv: Optional[list[str]] = None) -> int:
    import io
    import sys

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--validate", action="store_true",
                    help="precision/recall against the hand-labelled dev set")
    ap.add_argument("--build", action="store_true",
                    help="build transcript OpinionUnit rows into the cache")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)

    if args.self_test:
        _self_test()
        return 0
    if args.validate:
        _validate()
        return 0
    if args.build:
        rows = build_units(limit=args.limit)
        print(f"  built {len(rows)} transcript units -> {UNIT_CACHE}")
        kept = sum(len(r["transcript_passages"]) for r in rows)
        dropped = Counter(p["reason"] for r in rows for p in r["transcript_dropped"])
        disc = Counter(
            (r["sponsorship_disclosure"] or {}).get("kind", "none") for r in rows)
        flag = Counter(str(r["video_sponsored"]) for r in rows)
        print(f"  passages kept: {kept}   dropped: {dict(dropped)}")
        print(f"  spoken disclosure: {dict(disc)}")
        print(f"  platform flag:     {dict(flag)}")
        return 0
    print("Pass --self-test, --validate, or --build.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
