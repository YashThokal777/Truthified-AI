"""
Product Score, flash.co-style: category sub-scores with a one-line reason
each, averaged into one number, plus a verdict paragraph, "What we found"
and "Watch out for".

REPLACES src/intelligence/product_score.py AS THE SHIPPED PRODUCT SCORE
    Decided 2026-09-26. The old fixed-weight formula stays in the repo --
    it is the fallback while this runs (or when no LLM is configured), and
    it is what E24 (docs/e24_product_score_prereg.md, hash-locked) was
    pre-registered against. E24 therefore no longer describes the shipped
    score; a new pre-registration is needed to evaluate this one.

THE PIPELINE -- flash.co's "See what ran", on the evidence we already have
    flash.co runs a YouTube agent, a lab-studies agent, a fact-check agent
    ("kill any finding independent sources can't back"), then a scoring
    agent ("sub-scores, then the average"). Here, with no new scraping:

    1. CLAIMS. Every piece of evidence becomes a claim {category, stance,
       text, source}:
         expert   -- editorial pros, cons and aspect quotes
                     (src.collect.expert_reviews, cached only)
         youtube  -- sentences from creator-review transcript passages
         buyers   -- per category, the trusted buyers' share of positive
                     mentions, plus a few of their own sentences
         spec     -- spec-sheet rows (Amazon.in listing / web spec page;
                     never the AI-generated sheet)
       A claim's category comes from the category taxonomy's own patterns
       (src.intelligence.aspect_taxonomy), mapped onto 4 CATEGORY_GROUPS.

    2. FACT-CHECK. An opinion claim is KEPT only if at least MIN_SOURCES
       independent sources (different outlets, different videos, the buyer
       pool) say the same thing about the same category -- same category,
       same stance. Everything else is killed. Spec rows are facts and are
       always kept. The counts (tested / killed / kept) are reported.
       One exception (2026-09-28): when NO expert reviewed the product, the
       credible-buyer pool counts alone for a category that at least
       BUYER_LED_MIN_MENTIONS buyers mentioned -- a "Buyer-led" verdict.

    3. SCORING AGENT (LLM, src.intelligence.gemini.generate_json). Given
       only the kept claims, it scores each category 0-100 against RUBRIC,
       writes a one-sentence reason with a concrete detail, and cites the
       claim ids it used. Output is VALIDATED: a sub-score citing no kept
       claim of its own category, or a found/watch-out line citing an id
       that doesn't exist, is dropped -- the model can only rephrase kept
       evidence, not add to it.

    4. SCORE = plain mean of the category sub-scores, as flash.co does
       (4 sub-scores averaged -> 66). At least MIN_CATEGORIES must be
       scored, otherwise there is no verdict score.

WHAT STAYS FROM THE OLD PRODUCT SCORE
    Only trusted evidence (credible_subset) feeds the buyer claims; the
    number is marked unreliable when the Review Trust band is Low; no
    Product Score when the Review Trust refused.

RUNS IN THE BACKGROUND, CACHED
    start_verdict() runs the pipeline on a worker thread (the LLM call takes
    5-15 s); cached_verdict() never computes. The cache key includes the
    evidence counts, so a verdict is redone once expert reviews arrive or
    the review set changes, and never on a timer. Never raises.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Optional

CACHE_PATH = Path(__file__).resolve().parents[2] / "data" / "verdict_cache.jsonl"
CACHE_TTL_S = 7 * 24 * 3600
# Bumped whenever the pipeline changes what a verdict would say, so the cache
# never serves a verdict built by an older, fixed method.
METHOD_VERSION = 5  # 5: buyer-led verdicts when no expert covered the product (2026-09-28)

# Band labels and colour cut-offs taken from RUBRIC itself, so a 62 the
# scoring agent was told means "good" is never labelled "Average". The
# fallback formula keeps its own bands (product_score.BANDS, locked by E24).
VERDICT_BANDS = [(90, "Best in class"), (75, "Very good"), (60, "Good"), (45, "Mediocre"), (0, "Poor")]
LEVELS = {"good": 60, "weak": 45}  # frontend: blue at/above good, orange below weak


def band_for(score: float) -> str:
    return next(label for floor, label in VERDICT_BANDS if score >= floor)


MIN_SOURCES = 2          # independent sources a claim needs to survive fact-check
MIN_CATEGORIES = 2       # scored categories needed for a verdict score
BUYER_MIN_MENTIONS = 5   # trusted buyer mentions before the buyer pool counts as a source
# BUYER-LED VERDICTS (decided 2026-09-28): with NO expert review of the
# product on the listed sites -- common for Indian budget audio (boAt,
# Noise) -- the credible-buyer pool may stand alone for a category, if at
# least this many credible buyers mentioned it. Without this, such products
# never got a verdict (every buyer claim is one source, and the fact-check
# wants two). The page labels the verdict "Buyer-led" (evidence_basis).
BUYER_LED_MIN_MENTIONS = 10
MAX_CLAIMS_PER_CATEGORY = 14
MAX_FOUND, MAX_WATCH = 7, 4

# 4 categories per product type, like flash.co's laptop page (Performance,
# Display, Battery Life, Build & Portability). Each maps onto the aspect
# taxonomy's own keys for that type.
CATEGORY_GROUPS: dict[str, list[tuple[str, list[str]]]] = {
    "laptop": [("Performance", ["performance", "thermals"]), ("Display", ["display"]),
               ("Battery Life", ["battery"]), ("Build & Portability", ["build", "portability", "keyboard"])],
    "phone": [("Performance", ["performance", "software"]), ("Camera", ["camera"]),
              ("Display", ["display", "build"]), ("Battery & Charging", ["battery", "charging"])],
    "tablet": [("Display", ["display"]), ("Performance", ["performance", "software"]),
               ("Battery Life", ["battery"]), ("Build & Extras", ["build", "stylus", "speakers"])],
    "audio": [("Sound Quality", ["sound"]), ("Noise Cancelling & Calls", ["anc", "call_quality"]),
              ("Battery Life", ["battery"]), ("Comfort & Controls", ["comfort", "controls", "connectivity"])],
    "smartwatch": [("Display", ["display"]), ("Health & Fitness", ["health_tracking", "gps"]),
                   ("Battery Life", ["battery"]), ("Comfort & Software", ["comfort", "software", "calling"])],
    "speaker": [("Sound Quality", ["sound", "bass", "loudness"]), ("Battery Life", ["battery"]),
                ("Portability & Durability", ["portability", "durability"]), ("Connectivity", ["connectivity"])],
    "powerbank": [("Capacity", ["capacity"]), ("Charging Speed", ["charging_speed", "output"]),
                  ("Portability & Build", ["portability", "build", "heat"]), ("Value", ["price"])],
    "universal": [("Performance", ["performance"]), ("Build Quality", ["build", "comfort"]),
                  ("Battery", ["battery"]), ("Sound & Display", ["sound", "display"])],
}

# Spec-sheet rows that speak to a category (matched on "label value").
SPEC_HINTS = {
    "performance": r"processor|cpu|chipset|ram|memory|graphics|gpu|storage|ssd",
    "thermals": r"cooling|fan",
    "display": r"display|screen|resolution|refresh|nits|brightness|panel",
    "battery": r"battery|wh\b|mah|backup|playback|playtime",
    "charging": r"charg|watt",
    "build": r"weight|material|dimension|body|water|ip\d",
    "portability": r"weight|dimension|thickness",
    "keyboard": r"keyboard|backlit",
    "camera": r"camera|megapixel|\bmp\b|aperture",
    "sound": r"driver|speaker|audio|frequency",
    "anc": r"noise|anc",
    "call_quality": r"mic",
    "capacity": r"capacity|mah",
    "charging_speed": r"output|watt|\bw\b|fast charg",
}

RUBRIC = """Score each category 0-100 from the claims only:
90-100 best in class, praised by experts and buyers alike, no real weakness.
75-89 strong, clearly above average, minor trade-offs.
60-74 good and competent, with trade-offs reviewers mention.
45-59 mediocre: a notable weakness that affects everyday use.
0-44 poor: a serious, repeatedly reported problem.
Weigh expert and tested claims above single opinions; a spec row alone is not praise."""

SYSTEM_PROMPT = f"""You are the scoring agent of a product research tool.
You receive fact-checked claims about one product, grouped by category, each with an id.
Use ONLY these claims. Never add facts, numbers or opinions that are not in a claim.

{RUBRIC}

Return JSON:
{{"categories": [{{"name": str, "score": int, "reason": str, "claim_ids": [str]}}],
  "verdict": str,
  "found": [{{"text": str, "claim_ids": [str]}}],
  "watch_out": [{{"text": str, "claim_ids": [str]}}]}}

Rules:
- One entry per category given. "reason": one sentence, at most 22 words, naming a concrete
  detail from the claims (a spec, a tested number, what reviewers found). Cite the claim ids used.
- A claim can mention several topics. Use only what it says about THAT category; a reason for
  Sound Quality must be about sound, not calls or battery. Ignore claims that are off-topic.
- EXPERT claims (kind "expert": published reviews from the editorial sites) come first. When a
  category has expert claims, base its score mainly on them; buyer and YouTube claims then
  adjust it. When a category has no expert claim, score it from buyer and YouTube claims.
- Buyer percentages are aspect-level and count as real evidence: a low share means buyers
  complain about that category, and the score must reflect it.
- "verdict": two sentences, at most 45 words, the overall picture: main strengths, then main weaknesses.
- "found": up to {MAX_FOUND} strengths, "watch_out": up to {MAX_WATCH} weaknesses; each one sentence,
  at most 20 words, citing the claim ids it rests on. Only positive claims support "found",
  only negative claims support "watch_out".
- Plain factual tone. No marketing words, no em dashes, no emoji."""


# ------------------------------------------------------------------ helpers

def _category_for(title: str) -> str:
    from src.api.product_profile import _spec_category
    from src.intelligence.aspect_taxonomy import detect_category

    return _spec_category(title, detect_category(title))


def groups_for(title: str) -> list[tuple[str, list[str]]]:
    return CATEGORY_GROUPS.get(_category_for(title), CATEGORY_GROUPS["universal"])


def _compiled_patterns(title: str) -> list[tuple[str, re.Pattern]]:
    """[(category name, pattern)] -- every aspect of every group."""
    from src.intelligence.aspect_taxonomy import taxonomy_for

    tax = taxonomy_for(_category_for(title))
    out = []
    for name, aspects in groups_for(title):
        for a in aspects:
            meta = tax.get(a)
            if meta and meta.get("pattern"):
                out.append((name, re.compile(meta["pattern"], re.I)))
    return out


def _match_category(text: str, patterns) -> Optional[str]:
    for name, pat in patterns:
        if pat.search(text or ""):
            return name
    return None


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


WINDOW_WORDS = 28


def _sentences(text: str) -> list[str]:
    """Sentences of 25-260 characters. Text with no sentence punctuation
    (YouTube auto-captions -- confirmed 2026-09-26 that every transcript
    passage was one unpunctuated run, so none survived the length cap) is
    cut into WINDOW_WORDS-word windows instead."""
    parts = _SENT_SPLIT.split(text or "")
    out = []
    for part in parts:
        part = part.strip()
        if len(part) > 260:
            words = part.split()
            out += [" ".join(words[i:i + WINDOW_WORDS]) for i in range(0, len(words), WINDOW_WORDS)]
        else:
            out.append(part)
    return [x for x in out if 25 <= len(x) <= 260]


def _stance(label: Optional[str]) -> str:
    return {"positive": "pos", "negative": "neg"}.get((label or "").lower(), "neutral")


def _platform(source: str) -> str:
    return "youtube" if (source or "").startswith("youtube") else (source or "")


# ------------------------------------------------------------------ 1. claims

def collect_claims(title: str, units, experts: Optional[dict], specs: Optional[dict],
                   sentiment=None) -> list[dict]:
    """Every claim, before fact-check. `sentiment` labels a list of sentences
    (defaults to src.intelligence.sentiment.analyze_sentiment_batch)."""
    from src.trust import factors as F

    patterns = _compiled_patterns(title)
    claims: list[dict] = []

    def add(kind, source, category, stance, text, url=None):
        claims.append({"id": f"{kind[0]}{len(claims) + 1}", "kind": kind, "source": source,
                       "category": category, "stance": stance, "text": text[:260], "url": url})

    # expert: pros / cons / aspect quotes, attributed to the outlet
    for art in (experts or {}).get("articles") or []:
        outlet, url = art.get("outlet") or art.get("domain") or "expert", art.get("url")
        for text in art.get("pros") or []:
            add("expert", outlet, _match_category(text, patterns), "pos", text, url)
        for text in art.get("cons") or []:
            add("expert", outlet, _match_category(text, patterns), "neg", text, url)
        for q in art.get("quotes") or []:
            add("expert", outlet, _match_category(q.get("text", ""), patterns),
                _stance(q.get("sentiment")), q.get("text", ""), url)

    credible = F.credible_subset(units)

    # youtube: transcript sentences that talk about a category, one source per video
    yt: list[tuple[str, str, str]] = []
    for u in credible:
        for p in getattr(u, "transcript_passages", None) or []:
            for s in _sentences(p.get("text", "")):
                cat = _match_category(s, patterns)
                if cat:
                    yt.append((s, cat, u.source_url or u.author_hash))
    yt = yt[:120]
    if yt:
        if sentiment is None:
            from src.intelligence.sentiment import analyze_sentiment_batch as sentiment
        labels = sentiment([s for s, _c, _v in yt])
        for (s, cat, vid), lab in zip(yt, labels):
            st = _stance(lab.get("label"))
            if st != "neutral":
                add("youtube", vid, cat, st, s, vid if str(vid).startswith("http") else None)

    # buyers: one aggregate per category (the pool is one source), with quotes.
    # Stance is the ASPECT-level polarity (absa.py, u.aspect_polarities), never
    # the whole review's mood -- confirmed live 2026-09-26: with review-level
    # sentiment, "89% of 28 buyer mentions of battery are positive" sat next
    # to the page's own aspect analysis saying 26% of 15, because happy
    # reviews that complain about the battery counted as battery praise.
    buyer_units = [u for u in credible if _platform(u.source) != "youtube"
                   or not getattr(u, "transcript_passages", None)]
    group_pats = dict(_group_patterns(patterns))
    for name, aspects in groups_for(title):
        pat = group_pats.get(name)
        labelled = []
        for u in buyer_units:
            pol = getattr(u, "aspect_polarities", None) or {}
            stances = [_stance(pol[a]) for a in aspects if a in pol]
            stance = "neg" if "neg" in stances else ("pos" if "pos" in stances else None)
            if stance:
                labelled.append((u, stance))
        pos = sum(1 for _u, st in labelled if st == "pos")
        neg = sum(1 for _u, st in labelled if st == "neg")
        if pos + neg < BUYER_MIN_MENTIONS:
            continue
        share = round(100 * pos / (pos + neg))
        add("buyers", "trusted buyers", name, "pos" if share >= 50 else "neg",
            f"{share}% of {pos + neg} trusted buyer reviews that mention {name.lower()} are positive about it.")
        claims[-1]["n_mentions"] = pos + neg
        for want in ("pos", "neg"):
            shown = 0
            for u, st in labelled:
                if st != want or shown >= 2:
                    continue
                sent = next((x for x in _sentences(u.text) if pat and pat.search(x)), None)
                if sent:
                    add("buyers", "trusted buyers", name, st, sent, u.source_url)
                    shown += 1

    # spec rows: facts, no stance
    if specs and specs.get("available") and specs.get("source") != "ai_generated_unverified":
        for name, aspects in groups_for(title):
            hint = "|".join(SPEC_HINTS[a] for a in aspects if a in SPEC_HINTS)
            if not hint:
                continue
            rx = re.compile(hint, re.I)
            n = 0
            for g in specs.get("groups") or []:
                for item in g.get("items") or []:
                    row = f"{item.get('label', '')}: {item.get('value', '')}"
                    if rx.search(item.get("label", "")) and n < 5:
                        add("spec", "spec sheet", name, "neutral", row)
                        n += 1
    return claims


def _group_patterns(patterns) -> list[tuple[str, re.Pattern]]:
    """One combined pattern per category name."""
    by: dict[str, list[str]] = {}
    for name, pat in patterns:
        by.setdefault(name, []).append(pat.pattern)
    return [(n, re.compile("|".join(f"(?:{p})" for p in ps), re.I)) for n, ps in by.items()]


# ------------------------------------------------------------------ 2. fact-check

def fact_check(claims: list[dict]) -> tuple[list[dict], dict]:
    """(kept claims, stats). See FACT-CHECK in the module docstring."""
    support: dict[tuple, set] = {}
    for c in claims:
        if c["category"] and c["stance"] in ("pos", "neg"):
            support.setdefault((c["category"], c["stance"]), set()).add((c["kind"], c["source"]))

    # Buyer-led: see BUYER_LED_MIN_MENTIONS. Only when no expert claim exists
    # at all, and only for categories the buyer pool covers well enough.
    buyer_led = not any(c["kind"] == "expert" for c in claims)
    strong_pool = {c["category"] for c in claims
                   if buyer_led and c["kind"] == "buyers" and (c.get("n_mentions") or 0) >= BUYER_LED_MIN_MENTIONS}

    kept, killed = [], 0
    for c in claims:
        if c["kind"] == "spec" and c["category"]:
            kept.append(c)
        elif (c["category"] and c["stance"] in ("pos", "neg")
              and len(support.get((c["category"], c["stance"]), ())) >= MIN_SOURCES):
            kept.append(c)
        elif c["kind"] == "buyers" and c["category"] in strong_pool and c["stance"] in ("pos", "neg"):
            kept.append(c)
        else:
            killed += 1
    opinions = [c for c in claims if c["kind"] != "spec"]
    stats = {"tested": len(opinions), "killed": killed,
             "kept": sum(1 for c in kept if c["kind"] != "spec"),
             "spec_rows": sum(1 for c in kept if c["kind"] == "spec"),
             "by_kind": {k: sum(1 for c in kept if c["kind"] == k)
                         for k in ("expert", "youtube", "buyers", "spec")},
             "sources": len({(c["kind"], c["source"]) for c in claims}),
             "buyer_led_categories": sorted(strong_pool)}
    return kept, stats


# ------------------------------------------------------------------ 3. scoring agent

def _prompt(title: str, kept: list[dict], groups) -> tuple[str, dict[str, list[dict]]]:
    by_cat: dict[str, list[dict]] = {}
    for name, _a in groups:
        cs = [c for c in kept if c["category"] == name]
        # Opinions first (they carry the judgement), specs after, capped.
        cs.sort(key=lambda c: (c["kind"] == "spec", c["kind"] != "expert"))
        if any(c["kind"] != "spec" for c in cs):
            by_cat[name] = cs[:MAX_CLAIMS_PER_CATEGORY]
    payload = {"product": title,
               "categories": [{"name": n, "claims": [
                   {"id": c["id"], "stance": c["stance"], "from": c["kind"], "text": c["text"]} for c in cs]}
                   for n, cs in by_cat.items()]}
    return json.dumps(payload, ensure_ascii=False), by_cat


# The model sometimes echoes the ids it cites into the prose: "(e16, e17, b19)".
_ID_ECHO = re.compile(r"\s*[\(\[]\s*[a-z]\d+(?:\s*,\s*[a-z]\d+)*\s*[\)\]]")


def _clean_text(s, limit: int) -> str:
    s = _ID_ECHO.sub("", str(s or ""))
    s = " ".join(s.replace("—", ", ").replace("–", "-").split())
    return s[:limit].rstrip()


def validate(raw: dict, by_cat: dict[str, list[dict]], kept: list[dict]) -> dict:
    """Keep only what the kept claims back -- see SCORING AGENT above."""
    ids = {c["id"]: c for c in kept}
    cats = []
    for entry in raw.get("categories") or []:
        name = entry.get("name")
        own = {c["id"] for c in by_cat.get(name, [])}
        cited = [i for i in entry.get("claim_ids") or [] if i in own]
        score = entry.get("score")
        if name not in by_cat or not cited or not isinstance(score, (int, float)) or not 0 <= score <= 100:
            continue
        cats.append({"name": name, "score": int(round(score)),
                     "reason": _clean_text(entry.get("reason"), 200),
                     "claim_ids": cited,
                     "n_claims": sum(1 for c in by_cat[name] if c["kind"] != "spec"),
                     "kinds": sorted({ids[i]["kind"] for i in cited})})

    def lines(key, stance, cap):
        out = []
        for e in raw.get(key) or []:
            cited = [i for i in e.get("claim_ids") or [] if i in ids]
            if cited and any(ids[i]["stance"] == stance for i in cited) and e.get("text"):
                out.append({"text": _clean_text(e["text"], 180), "claim_ids": cited})
        return out[:cap]

    return {"categories": cats, "verdict": _clean_text(raw.get("verdict"), 360),
            "found": lines("found", "pos", MAX_FOUND), "watch_out": lines("watch_out", "neg", MAX_WATCH)}


def build_verdict(title: str, units, result: dict, experts: Optional[dict],
                  specs: Optional[dict], generate=None, sentiment=None) -> dict:
    """The full pipeline, synchronously. {available, ...}; never raises."""
    if result.get("refused") or result.get("trust_score") is None:
        return {"available": False, "reason": "No Review Trust score, so there is no trusted evidence to score."}
    try:
        claims = collect_claims(title, units, experts, specs, sentiment=sentiment)
        kept, stats = fact_check(claims)
        groups = groups_for(title)
        prompt, by_cat = _prompt(title, kept, groups)
        if len(by_cat) < MIN_CATEGORIES:
            return {"available": False, "pipeline": stats,
                    "reason": "Too few fact-checked findings to score the product by category."}
        if generate is None:
            from src.intelligence.gemini import generate_json as generate
        out = validate(generate(SYSTEM_PROMPT, prompt) or {}, by_cat, kept)
    except Exception as e:  # noqa: BLE001 -- never crash the page
        return {"available": False, "reason": f"The scoring agent failed: {type(e).__name__}: {e}"}

    if len(out["categories"]) < MIN_CATEGORIES:
        return {"available": False, "pipeline": stats,
                "reason": "The scoring agent could not back enough category scores with evidence."}

    # Categories in the fixed order, like flash.co's rows.
    order = [n for n, _a in groups]
    out["categories"].sort(key=lambda c: order.index(c["name"]))
    score = round(sum(c["score"] for c in out["categories"]) / len(out["categories"]))
    sources = {c["id"]: {"kind": c["kind"], "source": c["source"], "text": c["text"], "url": c["url"],
                         "stance": c["stance"]} for c in kept}
    trust_band = (result.get("band") or "").lower()
    reliable = not trust_band.startswith("low") and result.get("display_number", True)
    return {
        "basis": evidence_basis(kept, out),
        "available": True, "method": "verdict", "experimental": True,
        "score": score, "band": band_for(score), "levels": LEVELS,
        "reliable": bool(reliable),
        "reliability_note": None if reliable else (
            "The reviews behind this number aren’t trustworthy enough to rely on it. See the Review Trust."),
        **out,
        "claims": sources,
        "pipeline": {**stats, "categories_scored": len(out["categories"])},
        "generated_at": time.time(),
        "note": ("Scored like flash.co: findings from expert reviews, YouTube reviews, trusted buyers and "
                 "the spec sheet, kept only when two independent sources agree, then scored by category "
                 "and averaged." + (
                     f" With no expert review of this product, a category that at least "
                     f"{BUYER_LED_MIN_MENTIONS} credible buyers mentioned counts on the buyers' word alone."
                     if stats.get("buyer_led_categories") else "")),
    }


def evidence_basis(kept: list[dict], out: dict) -> dict:
    """What the score actually rests on, from the claims the scoring agent
    CITED (not merely the ones it was shown): how many expert outlets,
    YouTube videos and whether the buyer pool. `lead` is "experts" (2+
    outlets cited), "mixed" (1) or "buyers" (none) -- the page says which,
    so a buyer-led score is never mistaken for an expert consensus."""
    by_id = {c["id"]: c for c in kept}
    cited = {i for c in out.get("categories") or [] for i in c.get("claim_ids") or []}
    cited |= {i for f in (out.get("found") or []) + (out.get("watch_out") or []) for i in f.get("claim_ids") or []}
    used = [by_id[i] for i in cited if i in by_id]
    outlets = sorted({c["source"] for c in used if c["kind"] == "expert"})
    videos = len({c["source"] for c in used if c["kind"] == "youtube"})
    buyers = any(c["kind"] == "buyers" for c in used)
    lead = "experts" if len(outlets) >= 2 else "mixed" if outlets else "buyers"
    parts = []
    if outlets:
        parts.append(f"{len(outlets)} expert review{'s' if len(outlets) != 1 else ''} ({', '.join(outlets)})")
    if videos:
        parts.append(f"{videos} YouTube review{'s' if videos != 1 else ''}")
    if buyers:
        parts.append("credible buyer reviews")
    text = ("Scored mainly from " if lead == "experts" else "Scored from ") + (
        ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else (parts[0] if parts else "the spec sheet"))
    if lead == "buyers":
        text += ". No expert review of this product was found on the sites we read"
    return {"lead": lead, "expert_outlets": outlets, "youtube_videos": videos, "buyers": buyers, "text": text + "."}


# ------------------------------------------------------------------ cache + background

_MEM: dict[str, dict] = {}
_JOBS: dict[str, Future] = {}
_FAILED: dict[str, tuple[float, str]] = {}  # key -> (when, reason); not cached, retried later
FAILED_RETRY_S = 10 * 60
# A timeout is transient (seen live 2026-09-26: Gemini read timeout at 25 s),
# so it is retried much sooner than a missing key or a refusal.
TRANSIENT_RETRY_S = 60
_LOCK = threading.Lock()
_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="verdict")


def cache_key(title: str, units, experts: Optional[dict]) -> str:
    """Changes when the evidence does: the trusted review count or the set
    of expert articles."""
    from src.trust import factors as F

    n_credible = len(F.credible_subset(units))
    outlets = sorted(a.get("url") or "" for a in (experts or {}).get("articles") or [])
    raw = json.dumps([METHOD_VERSION, " ".join(title.lower().split()), n_credible, outlets])
    return hashlib.sha1(raw.encode()).hexdigest()


def _load(key: str) -> Optional[dict]:
    if key in _MEM:
        return _MEM[key]
    if not CACHE_PATH.exists():
        return None
    found = None
    try:
        with CACHE_PATH.open(encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("key") == key and time.time() - row.get("at", 0) <= CACHE_TTL_S:
                    found = row.get("value")
    except OSError:
        return None
    if found:
        _MEM[key] = found
    return found


def _save(key: str, value: dict) -> None:
    _MEM[key] = value
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with CACHE_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "at": time.time(), "value": value}, ensure_ascii=False) + "\n")
    except OSError:
        pass


def cached_verdict(title: str, units, experts: Optional[dict]) -> Optional[dict]:
    """The finished verdict for this evidence, or None. Never computes.
    Band and levels are re-derived on read, so a verdict cached before
    VERDICT_BANDS existed is labelled the same way as a new one."""
    v = _load(cache_key(title, units, experts))
    if v and v.get("available") and v.get("score") is not None:
        v = {**v, "band": band_for(v["score"]), "levels": LEVELS}
    return v


def _recent_failure(key: str) -> Optional[str]:
    hit = _FAILED.get(key)
    if not hit:
        return None
    window = TRANSIENT_RETRY_S if "Timeout" in hit[1] or "timed out" in hit[1] else FAILED_RETRY_S
    return hit[1] if time.time() - hit[0] < window else None


def verdict_status(title: str, units, experts: Optional[dict]) -> str:
    """"ready", "pending" (running now), "failed" (recently, e.g. no LLM
    key; retried after FAILED_RETRY_S) or "not_started"."""
    key = cache_key(title, units, experts)
    if _load(key) is not None:
        return "ready"
    with _LOCK:
        job = _JOBS.get(key)
    if job is not None and not job.done():
        return "pending"
    return "failed" if _recent_failure(key) else "not_started"


def failure_reason(title: str, units, experts: Optional[dict]) -> Optional[str]:
    return _recent_failure(cache_key(title, units, experts))


def start_verdict(title: str, units, result: dict, experts: Optional[dict], specs_fn) -> str:
    """Run build_verdict on a worker thread unless it is cached or running.
    `specs_fn()` returns the spec sheet (it may fetch, so it runs on the
    worker too). Returns the status after the call."""
    key = cache_key(title, units, experts)
    if _load(key) is not None:
        return "ready"
    if _recent_failure(key):
        return "failed"
    with _LOCK:
        job = _JOBS.get(key)
        if job is not None and not job.done():
            return "pending"

        def run():
            try:
                specs = specs_fn()
            except Exception:  # noqa: BLE001 -- specs are optional evidence
                specs = None
            v = build_verdict(title, units, result, experts, specs)
            # A missing LLM key or a failed call is not cached, so it is
            # retried; a real "too little evidence" answer is.
            if v.get("available") or v.get("pipeline"):
                _save(key, v)
            else:
                _FAILED[key] = (time.time(), v.get("reason") or "unknown")
            return v

        _JOBS[key] = _POOL.submit(run)
    return "pending"
