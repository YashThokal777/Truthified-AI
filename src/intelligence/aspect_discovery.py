"""
Topic discovery: what are reviewers actually talking about, found from the
text rather than from the fixed aspect list.

WHY
    aspect_taxonomy.py matches reviews against a hand-written regex per
    feature ("sound", "anc", "call quality", ...). That misses a feature the
    list never anticipated, and it misses paraphrase: "blocks outside sound"
    never says "ANC". This module clusters what reviewers wrote by MEANING,
    so "ANC", "noise cancelling" and "blocks outside sound" land in one
    group, and a topic the list lacks (say, "fit falls out while running")
    still shows up.

METHOD (BERTopic-style, from parts already in the venv)
    1. Split credible reviews into clauses (sentences, then " but ").
    2. Embed each clause with the multilingual sentence model (embeddings.py).
    3. Mean-centre the vectors, then cluster with HDBSCAN (scikit-learn's
       own implementation). HDBSCAN,
       not k-means: the number of topics is unknown, and HDBSCAN can leave
       a clause unassigned as noise instead of forcing it into a topic.
    4. Name each cluster by class-based TF-IDF: the words frequent in THIS
       cluster and rare in the others.
    5. Map a cluster to a known taxonomy aspect when at least half its
       clauses match that aspect's regex; otherwise it is reported as "new".

WHAT A SHOPPER SEES (reworked 2026-09-26)
    On a live Philips air fryer the section listed "Thank / thanks"
    (comments saying "Thanks for the review"), "Fryer / air" and "Philips /
    na231" (the product's own name) and "Touch / controls" mapped to Display,
    with no word on whether any topic was liked. Now:
      - clauses that are chatter or only repeat the product name are dropped
        before clustering (fewer than MIN_CONTENT_TOKENS words left once
        stop words, CHATTER and the title's own words are removed);
      - markdown left in Reddit text ("# ", "* ") is stripped from quotes;
      - each topic carries a CLAUSE-level sentiment (the topic's own
        sentences, not the whole review's mood) with a verdict and one
        quote from each side;
      - a clause only counts toward a known feature when the word that
        matched is not a WEAK_MATCH ("touch" is touch controls far more
        often than a touchscreen on anything but a phone).

OPINIONS FIRST (2026-09-26, second pass)
    On a Samsung Galaxy A35 the groups were still "A55 & s23" (comparisons
    with other models), "Years & old" / "Months & years" (how long someone
    has owned it) and "Phone & week" ("I plan on getting this phone soon").
    Those are ways people talk, not things about the product. So:
      - every clause is sentiment-labelled BEFORE clustering, and only
        clauses that carry an opinion (positive/negative at >= OPINION_MIN)
        or name a known feature are clustered;
      - tokens with digits (model codes: a55, s23) and TIME_WORDS / generic
        product nouns never count as content or name a topic;
      - the quote for each side is its most confident clause, not just the
        most central one.

DISPLAY ONLY
    Nothing here feeds the Trust Score, the Product Score or the aspect
    scores. It reads the credible subset (factors.credible_subset) so fake
    or off-topic reviews cannot create a topic.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Optional, Sequence

MIN_CLAUSE_TOKENS = 3
MAX_CLAUSE_TOKENS = 25
MAX_CLAUSES = 1500
MIN_CLAUSES_TO_CLUSTER = 20
KNOWN_ASPECT_SHARE = 0.5
TOP_TERMS = 3
QUOTES_PER_TOPIC = 2
MIN_CONTENT_TOKENS = 2      # content words a clause needs once title words are removed
SENTIMENT_CLAUSES = 40      # per topic, closest to its centre
MIN_DIRECTIONAL = 3         # positive + negative clauses before a verdict is given
SENTIMENT_MAX_CLAUSES = 800 # labelled before clustering (~9 s on CPU, measured)
OPINION_MIN = 0.6           # sentiment confidence for a clause to count as an opinion
QUOTE_MIN_TOKENS = 4        # content words a quote needs

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+|;\s*|\s+but\s+", re.IGNORECASE)
_TOKEN = re.compile(r"[^\W\d_][\w']*", re.UNICODE)

# Words that name no topic. Separate from retrieve.py's list on purpose:
# that one keeps "good"/"bad" because a chat question is about them; a topic
# NAME built from "good" says nothing.
_STOP = frozenset("""
a an the this that these those i me my we our you your it its is am are was
were be been being do does did have has had will would should can could may
might must of in on at to for from by with about into over after before and
or but if then than so as not no there here what which who how why when where
all any both each more most other some such only own same too very just also
product good great nice bad best better really quite much well even still get
got one like use using used bought buy amazon flipkart review price worth
dont don't didn't doesn't it's i'm im ive i've value money
hai ka ki ke ko se mein nahi bhi bahut accha acha ye yeh aur
""".split())

# How long someone has owned it, and nouns that name the product itself.
TIME_WORDS = frozenset("""
year years month months week weeks day days hour hours old ago now soon today yesterday
plan planning planned getting hello guys phone phones mobile mobiles device devices smartphone
product products model models unit item version
one two three four five six seven eight nine ten couple few several
honestly literally basically actually mom dad her his she him wife husband brother sister friend
""".split())

# Common Hinglish filler in Indian reviews and comments (romanised Hindi).
HINGLISH = frozenset("""
rha raha rahi rhe hai hain hu hoon tha thi the kam kar karo kiya diya liya mera meri mere
tera teri yaha yahan waha dikha dikh bhi bhai yaar lekin par pe aur nahi nhi mat sab koi
kuch bohot bahut accha acha achha badiya bekar liye wala wali wale ho gaya gayi
""".split())

# A clause that is thanking the reviewer or talking about the video.
_CHATTER_PHRASE = re.compile(r"\bthank(s| you)\b|\b(this|the|your) (video|review)\b|\bsubscrib", re.I)

# Comment-section chatter: never a product topic.
CHATTER = frozenset("""
come comes came out make makes made thing things time lot bit way thanks thank thx video videos channel subscribe subscribed sir bro bhai please plz
comment comments link links watch watching watched unboxing reply sharing share
""".split())

# Praise and filler that name no topic ("Fryers & excellent").
NAMING_STOP = frozenset("""
excellent amazing awesome perfect fantastic superb wonderful happy love loved lovely
recommend recommended satisfied definitely highly overall officially without totally
choose chose choice option options confidence affiliate because since while though
""".split())

# Topics that come up for almost any product, with a readable name. A
# discovered topic takes the name when at least COMMON_TOPIC_HITS of its top
# terms are in the set (live 2026-09-26: "India & officially" was a group
# of purchase and delivery remarks).
COMMON_TOPICS: list[tuple[str, frozenset]] = [
    ("Buying & delivery", frozenset("""delivery delivered package packaging packed sale festival
        bought purchase purchased order ordered india indian seller shipping box offer discount""".split())),
    ("Service & warranty", frozenset("""service warranty support customer care repair replacement
        replaced installation install technician complaint""".split())),
    ("Cleaning", frozenset("clean cleaning cleaned wash washing dishwasher nonstick coating".split())),
    ("Size & capacity", frozenset("""capacity size litre liter litres liters family members people
        space compact bulky large small big""".split())),
    ("Speakers & sound", frozenset("speaker speakers sound audio volume loud loudness distorted stereo".split())),
    ("Noise", frozenset("noise noisy quiet silent".split())),
    ("Ease of use", frozenset("""easy controls control settings button buttons touch panel display
        simple operate operation beginners""".split())),
    ("Cooking results", frozenset("""crispy crisp fries tasty taste cooked cooking evenly food oil
        fried frying chicken snacks""".split())),
    ("Everyday use", frozenset("everyday daily regular routine regularly".split())),
    ("Build & design", frozenset("build design plastic material sturdy looks look premium finish".split())),
]
COMMON_TOPIC_HITS = 2
NAME_TERMS = 6   # top terms read when matching a common topic


# Words that match a feature pattern but usually mean something else.
WEAK_MATCH = frozenset({"touch"})

_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_MARKDOWN = re.compile(r"^[\s#*>\-•·]+|[*_`]+")
_URL = re.compile(r"https?://\S+")


def _clean(clause: str) -> str:
    c = _MD_LINK.sub(lambda m: m.group(1), clause)  # links first, so the URL goes with its brackets
    c = _MARKDOWN.sub("", _URL.sub("", c))
    return " ".join(c.split()).strip(" ,.-")


def _title_words(title: Optional[str]) -> frozenset:
    """The title's own words and their plurals ("fryer" -> "fryers")."""
    words = {t.lower() for t in re.findall(r"[A-Za-z][A-Za-z0-9]+", title or "")}
    return frozenset(words | {w + "s" for w in words} | {w + "es" for w in words})


# Joins that usually move to a new feature ("sound is good AND battery lasts
# a day"). Only split on them when both halves keep MIN_CLAUSE_TOKENS, so
# "bass and treble are balanced" stays whole.
_JOIN = re.compile(r"(\s+(?:and|also|however|though|although|plus|whereas)\s+|,\s*)", re.IGNORECASE)
# Flipkart and YouTube text often arrives lower-cased with no punctuation at
# all, so a 60-word review would be one "clause". Past this length it is cut
# into windows instead of dropped.
WINDOW_TOKENS = 15


def _split_joins(part: str) -> list[str]:
    # The capturing group keeps each separator, so a merge puts back exactly
    # the words that were there ("bass and treble", not "bass treble").
    bits = _JOIN.split(part)
    pieces, seps = bits[0::2], [""] + bits[1::2]
    merged: list[str] = []
    for sep, p in zip(seps, pieces):
        p = p.strip(" ,.-")
        if merged and (len(_TOKEN.findall(p)) < MIN_CLAUSE_TOKENS
                       or len(_TOKEN.findall(merged[-1])) < MIN_CLAUSE_TOKENS):
            merged[-1] = f"{merged[-1]}{sep}{p}".strip(" ,.-")
        elif p:
            merged.append(p)
    return merged


def split_clauses(text: str) -> list[str]:
    out = []
    for sent in _SENT_SPLIT.split(text or ""):
        for part in _split_joins(sent.strip(" ,.-")):
            words = part.split()
            n = len(_TOKEN.findall(part))
            if n > MAX_CLAUSE_TOKENS:
                chunks = [" ".join(words[i:i + WINDOW_TOKENS])
                          for i in range(0, len(words), WINDOW_TOKENS)]
            else:
                chunks = [part]
            out.extend(c for c in chunks
                       if MIN_CLAUSE_TOKENS <= len(_TOKEN.findall(c)) <= MAX_CLAUSE_TOKENS)
    return out


def _content_tokens(text: str, extra: frozenset = frozenset()) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower())
            if t not in _STOP and t not in CHATTER and t not in TIME_WORDS and t not in HINGLISH
            and t not in extra
            and len(t) > 2 and not any(ch.isdigit() for ch in t)]  # a55, s23: model codes


def _cluster(vectors, min_cluster_size: int) -> list[int]:
    import numpy as np
    from sklearn.cluster import HDBSCAN

    X = np.asarray(vectors, dtype="float32")
    # MEAN-CENTRED, then back to unit length. Sentence vectors share a
    # strong common direction; raw, HDBSCAN merged 787 of 1,133 real boAt
    # Rockerz 510 clauses into one "sound quality" blob. Centred, the same
    # data splits into battery, bass, design, ear pain, mic, wired/wireless
    # and more. Euclidean on unit vectors is monotone in cosine.
    X = X - X.mean(axis=0, keepdims=True)
    X /= np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-9, None)
    # "leaf", not the default "eom": on that data eom swung from 2 topics to
    # 15 between min_cluster_size 5 and 10; leaf gave fine, stable groups at
    # both, and the caller keeps only the largest.
    return HDBSCAN(min_cluster_size=min_cluster_size, min_samples=2, metric="euclidean",
                   cluster_selection_method="leaf", copy=True).fit_predict(X).tolist()


def _ctfidf_terms(clusters: dict[int, list[str]], extra: frozenset = frozenset()) -> dict[int, list[str]]:
    tf = {c: Counter(t for s in sents for t in _content_tokens(s, extra))
          for c, sents in clusters.items()}
    total = Counter()
    for counts in tf.values():
        total.update(counts)
    avg = sum(sum(c.values()) for c in tf.values()) / max(len(tf), 1)
    names = {}
    for c, counts in tf.items():
        scored = {t: n * math.log(1 + avg / total[t]) for t, n in counts.items() if n >= 2}
        picked: list[str] = []
        for t, _ in sorted(scored.items(), key=lambda kv: -kv[1]):
            if t in NAMING_STOP or any(t[:5] == q[:5] for q in picked):  # clean / cleaning
                continue
            picked.append(t)
            if len(picked) == NAME_TERMS:
                break
        names[c] = picked
    return names


def _topic_name(terms: list[str]) -> str:
    """A COMMON_TOPICS name when the terms fit one, else the top two terms."""
    for name, words in COMMON_TOPICS:
        # one of the two strongest terms, or several of the weaker ones
        if any(t in words for t in terms[:2]) or sum(1 for t in terms if t in words) >= COMMON_TOPIC_HITS:
            return name
    return " & ".join(terms[:2])


def _verdict(pos: int, neg: int) -> str:
    if pos + neg < MIN_DIRECTIONAL:
        return "few_opinions"
    share = pos / (pos + neg)
    return "mostly_positive" if share >= 0.7 else "mostly_negative" if share <= 0.3 else "mixed"


def discover_topics(units: Sequence, taxonomy: Optional[dict] = None,
                    embed=None, max_topics: int = 8, title: Optional[str] = None,
                    sentiment=None) -> dict:
    """
    {"available": bool, "reason": str|None, "topics": [...], "n_clauses": int}

    Each topic: {"label", "terms", "known_aspect", "n_reviews",
    "share_of_reviews", "quotes", "review_sentiment", "sentiment",
    "quote_positive", "quote_negative"}. `sentiment` is CLAUSE-level (the
    topic's own sentences) with a `verdict`; `review_sentiment` is the
    overall mood of the reviews it appears in, kept for comparison.
    `sentiment(texts)` defaults to sentiment.analyze_sentiment_batch.

    `units` should already be the credible subset. `embed(texts, role)`
    defaults to embeddings.embedder(); tests inject a fake.
    """
    if embed is None:
        from src.intelligence.embeddings import embedder

        model = embedder()
        if model is None:
            return {"available": False, "reason": "The embedding model is not installed.",
                    "topics": [], "n_clauses": 0}
        embed = model.embed

    own = _title_words(title)
    clauses: list[tuple[str, int]] = []
    for i, u in enumerate(units):
        for c in split_clauses(getattr(u, "text", "") or ""):
            c = _clean(c)
            if _CHATTER_PHRASE.search(c):
                continue
            if len(_content_tokens(c, own)) >= MIN_CONTENT_TOKENS:
                clauses.append((c, i))
    clauses = clauses[:MAX_CLAUSES]
    compiled = {k: (meta["label"], re.compile(meta["pattern"], re.IGNORECASE))
                for k, meta in (taxonomy or {}).items()}
    clauses, clause_sent = _opinions_only(clauses[:SENTIMENT_MAX_CLAUSES], compiled, sentiment)
    if len(clauses) < MIN_CLAUSES_TO_CLUSTER:
        return {"available": False,
                "reason": f"Only {len(clauses)} usable sentences; topics need at least "
                          f"{MIN_CLAUSES_TO_CLUSTER}.",
                "topics": [], "n_clauses": len(clauses)}

    try:
        vectors = embed([c for c, _ in clauses], "passage")
        labels = _cluster(vectors, min_cluster_size=max(5, round(len(clauses) / 100)))
    except Exception as e:  # noqa: BLE001 -- display-only feature
        return {"available": False, "reason": f"{type(e).__name__}: {e}",
                "topics": [], "n_clauses": len(clauses)}

    groups: dict[int, list[int]] = {}
    for idx, lab in enumerate(labels):
        if lab >= 0:
            groups.setdefault(lab, []).append(idx)
    if not groups:
        return {"available": True, "reason": "No sentence group was tight enough to call a topic.",
                "topics": [], "n_clauses": len(clauses)}

    def hits(pat, text):
        return any(m.group(0).lower() not in WEAK_MATCH for m in pat.finditer(text))

    def known_of(idxs):
        texts = [clauses[i][0] for i in idxs]
        for key, (label, pat) in compiled.items():
            if sum(1 for t in texts if hits(pat, t)) / len(texts) >= KNOWN_ASPECT_SHARE:
                return {"aspect": key, "label": label}
        return None

    # ONE ROW PER KNOWN FEATURE. Leaf clustering splits a big feature into
    # sub-groups (on real boAt reviews: "bass / quality" and "sound /
    # quality", both Sound Quality); listing both would count one feature
    # twice. Groups that map to the same taxonomy aspect are merged; groups
    # that map to none -- the new topics this module exists to find -- stay
    # separate.
    merged: dict = {}
    knowns: dict = {}
    for c, idxs in groups.items():
        known = known_of(idxs)
        key = ("known", known["aspect"]) if known else ("new", c)
        merged.setdefault(key, []).extend(idxs)
        knowns[key] = known
    names = _ctfidf_terms({k: [clauses[i][0] for i in idxs] for k, idxs in merged.items()}, own)

    # Same idea for new topics that get the same COMMON_TOPICS name: two
    # "Cooking results" rows would count one topic twice.
    common_names = {n for n, _w in COMMON_TOPICS}
    regrouped: dict = {}
    for k, idxs in merged.items():
        name = None if knowns[k] else _topic_name(names.get(k) or [])
        k2 = ("common", name) if name in common_names else k
        regrouped.setdefault(k2, []).extend(idxs)
        knowns.setdefault(k2, knowns[k])
        terms_so_far = names.setdefault(k2, [])
        if k2 != k:
            terms_so_far.extend(t for t in names.get(k) or [] if t not in terms_so_far)
    merged = regrouped
    n_units = len(units)

    topics = []
    for c, idxs in merged.items():
        all_terms = names.get(c) or []
        terms = all_terms[:TOP_TERMS]
        if not terms:
            continue
        known = knowns[c]
        # Representative quotes: the clauses closest to the cluster centroid.
        dim = len(vectors[idxs[0]])
        centroid = [sum(vectors[i][d] for i in idxs) / len(idxs) for d in range(dim)]
        ranked = sorted(idxs, key=lambda i: -sum(a * b for a, b in zip(vectors[i], centroid)))
        quotes, seen_units = [], set()
        for i in ranked:
            if clauses[i][1] in seen_units:
                continue
            seen_units.add(clauses[i][1])
            quotes.append(clauses[i][0])
            if len(quotes) == QUOTES_PER_TOPIC:
                break
        review_ids = {clauses[i][1] for i in idxs}
        senti = Counter(getattr(units[j], "sentiment_label", None) for j in review_ids)
        named = next((w for n, w in COMMON_TOPICS if n == _topic_name(all_terms)), frozenset())
        topics.append({
            "_ranked": ranked,
            "_words": set(all_terms) | set(named),
            "label": known["label"] if known else _topic_name(all_terms),
            "terms": terms,
            "known_aspect": known,
            "n_reviews": len(review_ids),
            "share_of_reviews": round(len(review_ids) / n_units, 3) if n_units else 0.0,
            "quotes": quotes,
            "review_sentiment": {k: senti.get(k, 0) for k in ("positive", "neutral", "negative")},
        })
    # A new topic is shown only when it has a readable COMMON_TOPICS name.
    # Raw keyword pairs ("Her & honestly", "Rha & kam") were, on real
    # products, almost always comment chatter rather than a product topic.
    topics = [t for t in topics if t["known_aspect"] or t["label"] in common_names]
    topics.sort(key=lambda t: -t["n_reviews"])
    topics = topics[:max_topics]
    _add_clause_sentiment(topics, clauses, sentiment, clause_sent)
    return {"available": True, "reason": None, "topics": topics,
            "n_clauses": len(clauses)}


def _opinions_only(clauses, compiled, sentiment):
    """(kept clauses, [(label, confidence)] per kept clause) -- see OPINIONS
    FIRST. If the sentiment model fails, every clause is kept unlabelled
    (the old behaviour) rather than losing the section."""
    try:
        if sentiment is None:
            from src.intelligence.sentiment import analyze_sentiment_batch as sentiment
        results = sentiment([c for c, _u in clauses]) if clauses else []
    except Exception:  # noqa: BLE001 -- display only
        return clauses, [None] * len(clauses)
    kept, labels = [], []
    for (c, u), r in zip(clauses, results):
        lab = r.get("label")
        conf = (r.get("scores") or {}).get(lab, 1.0)
        opinion = lab in ("positive", "negative") and conf >= OPINION_MIN
        feature = any(pat.search(c) for _l, pat in compiled.values())
        if opinion or feature:
            kept.append((c, u))
            labels.append((lab, conf))
    return kept, labels


def _good_quote(text: str) -> bool:
    words = text.split()
    return (len(_content_tokens(text)) >= QUOTE_MIN_TOKENS - 2 and len(words) >= QUOTE_MIN_TOKENS
            and words[-1].lower().strip(".,!?") not in _STOP)  # not cut off: "Good side about A55 is"


def _add_clause_sentiment(topics: list[dict], clauses, sentiment, clause_sent=None) -> None:
    """`sentiment` + one quote per side for each topic, from its
    SENTIMENT_CLAUSES most central clauses. Uses the labels from
    _opinions_only when there are any; otherwise labels them here. On any
    model failure the topic simply has no sentiment -- display only."""
    picked = [(t_i, i) for t_i, t in enumerate(topics) for i in t["_ranked"][:SENTIMENT_CLAUSES]]
    labels: list = []
    if picked and clause_sent and any(clause_sent):
        labels = [clause_sent[i] for _t, i in picked]
    elif picked:
        try:
            if sentiment is None:
                from src.intelligence.sentiment import analyze_sentiment_batch as sentiment
            labels = [(r.get("label"), (r.get("scores") or {}).get(r.get("label"), 1.0))
                      for r in sentiment([clauses[i][0] for _t, i in picked])]
        except Exception:  # noqa: BLE001
            labels = []
    by_topic: dict[int, list[tuple[int, str, float]]] = {}
    for (t_i, i), lc in zip(picked, labels):
        if lc:
            by_topic.setdefault(t_i, []).append((i, lc[0], lc[1]))
    for t_i, t in enumerate(topics):
        t.pop("_ranked", None)
        t.pop("_words", None)
        rows = by_topic.get(t_i)
        if not rows:
            t["sentiment"] = None
            t["quote_positive"] = t["quote_negative"] = None
            continue
        pos = sum(1 for _i, lab, _c in rows if lab == "positive")
        neg = sum(1 for _i, lab, _c in rows if lab == "negative")
        t["sentiment"] = {"positive": pos, "negative": neg, "neutral": len(rows) - pos - neg,
                          "n": len(rows), "verdict": _verdict(pos, neg)}

        topic_words = set(t.get("_words") or t["terms"])

        def on_topic(text):
            return bool(topic_words & set(_TOKEN.findall(text.lower())))

        def best(side):
            # on topic, most confident; on a tie, the most central (rows are centre-first)
            cands = [(c, -pos, clauses[i][0]) for pos, (i, lab, c) in enumerate(rows)
                     if lab == side and _good_quote(clauses[i][0]) and on_topic(clauses[i][0])]
            return max(cands)[2] if cands else None
        t["quote_positive"] = best("positive")
        t["quote_negative"] = best("negative")
