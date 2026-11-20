"""
Product identity resolution: do two names refer to the same product?

ONE OPERATION, TWO CALLERS
    resolve_query()  a human types "boat airdopes 141" and needs the
                     product_id. Without this the demo can only be driven by
                     internal ids, which is not a thing anyone will type.
    verify_alias()   a candidate name from another source -- a YouTube video
                     title, a Flipkart listing string -- claims to be about a
                     product, and we decide whether to believe it. This is
                     failure mode 1 in diagnose_f4.py ("WRONG VIDEO"), named
                     there as the largest single f4 contaminant: the query
                     builder searched "<brand> <model> review", took the top
                     hits, and for 'AUPET Cute Wish Cat' collected comments
                     from cat videos. Real comments, wrong product, and the
                     resulting neutral mass reads downstream as cross-platform
                     disagreement.

WHY NO EMBEDDING MODEL, NO sklearn, NO rapidfuzz
    None are installed, and the same argument language.py makes applies here:
    the decision only has to be roughly right, and the cost of being slightly
    wrong is one candidate ranked one place lower. Character trigrams over a
    normalised string, in pure Python, are strong on exactly the text this
    handles -- short strings, heavy on brand and model tokens, where the
    informative differences are substrings ("Rockerz 450" vs "Rockerz 510")
    rather than meaning. An embedding model would be worse here, not better:
    it would map both of those to nearly the same vector, because semantically
    they ARE nearly the same thing. They are just not the same product.

THE RULE THAT MATTERS MOST
    A disagreeing model number is treated as near-conclusive evidence AGAINST
    a match, and it overrides high surface similarity. "boAt Rockerz 450" and
    "boAt Rockerz 510" share a brand, a product line, and most of their
    characters -- they score 0.79 on trigrams alone, comfortably inside the
    grey zone and within reach of an accept. They are different products, and
    a resolver that confidently returns one for the other is worse than one
    that returns nothing. Everything else here is ranking; this is a veto.

THRESHOLDS come from constants.py and are not re-derived here:
    >= SIM_MATCH (0.82)                 accept, method "cosine"
    SIM_GREY_LOW (0.75) .. SIM_MATCH    GREY -- returned, never auto-accepted.
                                        constants.py designates this band for
                                        LLM verification; until that exists the
                                        honest behaviour is to surface the
                                        candidate and let the caller decide,
                                        not to quietly accept it.
    < SIM_GREY_LOW                      reject

    Exact match on the normalised string short-circuits to 1.0 / "exact"
    without any of the above.

NOT DONE HERE
    The `llm_verified` match_method that ProductAliasRecord anticipates. That
    needs a model call and a budget decision, and the grey band is defined so
    that adding it later is a drop-in: send GREY pairs to the model, keep the
    accept and reject bands as they are.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

from src.preprocess.textnorm import SPEC_TOKEN_RE
from src.preprocess.textnorm import squash as _squash
from src.trust.constants import SIM_GREY_LOW, SIM_MATCH

# Character n-gram width. 3 is the standard choice and the right one for short
# product names: 2 is too permissive (most brand names share bigrams), 4 starts
# missing genuine matches across spelling variants like "Zeb-Vita"/"ZebVita".
NGRAM = 3

# Weighting between the two surface signals. Trigrams lead because they survive
# word-order changes and partial tokens, which listing strings are full of
# ("boAt Rockerz 510 Super Extra Bass Bluetooth Headset" vs "boAt Rockerz 510").
# Token overlap is kept as a corrective: trigrams alone over-reward long shared
# boilerplate ("Bluetooth Wireless Headphones With Mic").
W_TRIGRAM = 0.6
W_TOKEN = 0.4

# Ceiling applied when model numbers disagree, and floor when they agree. See
# the module docstring -- these encode the veto, they are not tuned.
MODEL_CONFLICT_CEILING = 0.40
MODEL_AGREE_FLOOR = 0.90
BRAND_CONFLICT_CEILING = 0.50
# Below SIM_GREY_LOW, so an unrequested accessory is rejected outright rather
# than surfaced as a candidate a caller might accept.
ACCESSORY_CEILING = 0.50
# Same severity as MODEL_CONFLICT_CEILING -- a tier mismatch ('17' vs
# '17 Pro Max') is the same category of identity conflict as a disagreeing
# model number, not a milder one.
TIER_CONFLICT_CEILING = 0.40

# Catalogue filler with no identifying power. A name is not more likely to be
# the right product because it also says "wireless".
#
# NOTE what is deliberately NOT here: case, cover, cable, charger, adapter and
# the rest of _ACCESSORY_MARKERS. Those were in this set until 2026-07-31, and
# stripping them is what let "airpods pro 2" resolve at 1.000 to *'Maxjoy for
# AirPods Pro 2 Case Leather...'* -- with the accessory nouns removed, the case
# listing reduced to exactly the query. They are not filler. They are the word
# that says which object this is.
_STOPWORDS = frozenset("""
with without and the for pack set new original genuine compatible inch black
white blue red silver gold grey gray wireless wired portable premium quality
product item model type size color colour combo free offer buy online best top
latest edition version series official
""".split())

# Words naming an ACCESSORY FOR a product rather than the product. The US half
# of the corpus is full of these -- 21 products sit in the 'Cases' category --
# so a query for a device will otherwise land on a case for that device.
_ACCESSORY_MARKERS = frozenset("""
case cover protector shield skin sleeve pouch bag strap band keychain lanyard
mount holder stand dock cradle bracket clip adapter converter cable cord charger
tips eartips earpads cushions replacement spare kit
""".split())


def accessory_markers(text: str) -> set[str]:
    """Accessory nouns present in a name."""
    return _ACCESSORY_MARKERS.intersection(_WORD.findall(text.lower()))


# Product-TIER qualifiers -- 'iPhone 17' and 'iPhone 17 Pro Max' share a
# generation number and a brand, and every trigram of the shorter name sits
# inside the longer one, so containment-based similarity alone scores them
# ~1.0 -- confirmed live 2026-08-21: a bootstrapped catalogue entry titled
# just "iphone 17" matched a query for "iphone 17 pro max" at exactly 1.0.
# They are different products with different prices and different reviews.
#
# Kept deliberately short. 'note', 'edge', 'air', 'se' and 'neo' are
# excluded on purpose -- each is legitimately part of a BASE product name
# for a real product line (Galaxy Note, Motorola Edge, iPad Air, iPhone SE,
# Moto/Crest Neo), not only a tier suffix, and including them would veto
# real matches rather than catch a real conflict. The five kept here are
# high-confidence tier suffixes with no equivalent double life in this
# catalogue's brands.
_TIER_MARKERS = frozenset("pro max plus ultra mini".split())


def tier_markers(text: str) -> set[str]:
    """Product-tier qualifiers present in a name -- see _TIER_MARKERS."""
    return _TIER_MARKERS.intersection(_WORD.findall(text.lower()))


def names_target_of(query: str, listing: str) -> bool:
    """
    Does `listing` say it is FOR the thing `query` names?

    English marks the accessory relation explicitly, and that is the cheapest
    reliable way to tell an accessory FOR a device from a product that merely
    happens to be a mount or a stand:

        'Road ID FOR Apple Watch Sport'        query 'apple watch'  -> True
        'Maxjoy FOR AirPods Pro 2 Case'        query 'airpods pro 2' -> True
        'OmniMount OCSBA ... Mount FOR 32-Inch' query 'omnimount ocsba' -> False

    The last one puts a SIZE after "for", not the queried product, which is why
    a size spec is skipped when reading what follows.

    True only when a majority of the query's content tokens appear after some
    "for" -- one incidental shared word should not condemn a listing.
    """
    words = _WORD.findall(listing.lower())
    if "for" not in words:
        return False
    after = set(words[words.index("for") + 1:])
    q = [t for t in tokens(query) if not _SPEC_TOKEN.match(t)]
    if not q:
        return False
    return sum(1 for t in q if t in after) * 2 > len(q)

# Tokens that look like a model number but are measurements or capacities.
# THE DEFINITION LIVES IN src/preprocess/textnorm.py, shared with the YouTube
# collector, because two copies of it drifted: this one lacked pack/pcs/oz/a/x
# and so read '3Pack', '2A', '40Pcs' and '16oz' as STRONG model tokens on 15 of
# the 329 real titles. A strong token fires the veto below, so those products
# could not be resolved by name at all.
_SPEC_TOKEN = SPEC_TOKEN_RE

_WORD = re.compile(r"[a-z0-9]+")


def squash(text: str) -> str:
    """Re-exported from src.preprocess.textnorm -- see that module for why."""
    return _squash(text)


def tokens(text: str) -> list[str]:
    """Content tokens: lowercase alphanumerics, stopwords and pure spec units removed."""
    raw = _WORD.findall(text.lower())
    out = []
    for i, t in enumerate(raw):
        if t in _STOPWORDS:
            continue
        # A bare number followed by a unit is a specification, not an identity.
        if t.isdigit() and i + 1 < len(raw) and _SPEC_TOKEN.match(f"{t} {raw[i + 1]}"):
            continue
        out.append(t)
    return out


@dataclass(frozen=True)
class ModelToken:
    """
    A model designator and how much identifying power it carries.

    STRONG -- mixes letters and digits: 'WHCH520', 'SRSXB13', 'VS104', 'Z40'.
        Near-unique. Agreement is close to proof, disagreement close to
        disproof.
    WEAK -- a bare generation number: '141', '510', '3', '4'.
        Only meaningful WITHIN a product line. 'Rockerz 450' vs 'Rockerz 510'
        turns entirely on it, so a CONFLICT still vetoes. But agreement proves
        almost nothing on its own -- measured 2026-07-31, treating a bare match
        as strong evidence resolved "jbl go 3" to a US catalogue product that
        merely also contained a 3, and "redmi buds 4" likewise. So agreement on
        a weak token grants no boost and lets surface similarity decide.
    """
    value: str
    strong: bool


# Ordinals are not model numbers. 'Nest Mini 2ND Gen' and 'Echo Dot 3RD Gen'
# would otherwise read as models and veto each other against their own listings.
_ORDINAL = re.compile(r"^\d+(st|nd|rd|th)$", re.IGNORECASE)

# Splits on whitespace only, so an internal hyphen survives to be squashed away.
_HYPHEN_SAFE = re.compile(r"[^\w-]+")


def model_number(text: str) -> Optional[ModelToken]:
    """
    The identifying model token, or None.

    Tokenises on whitespace rather than on word characters, because
    `[a-z0-9]+` splits 'WH-CH520' into 'wh' and 'ch520' -- and 'ch520' then
    disagrees with the 'whch520' extracted from an unhyphenated spelling of the
    same model, which the veto turns into a confident REJECTION of a correct
    match. Measured 2026-07-31: "sony whch520" failed to resolve to
    'Sony WH-CH520 Wireless Headphones' for exactly this reason.

    A bare number is skipped when it is a measurement: '1200' in 'Crest Neo
    1200 mm' is a blade span shared with every competing fan, and reading it as
    identity would match a Bajaj fan to an Atomberg one.
    """
    parts = [p for p in _HYPHEN_SAFE.sub(" ", text.lower()).split() if p]
    best_weak = None
    for i, raw_tok in enumerate(parts):
        t = raw_tok.strip("-")
        if not t or _ORDINAL.match(t):
            continue
        nxt = parts[i + 1] if i + 1 < len(parts) else ""
        if _SPEC_TOKEN.match(f"{t} {nxt}") or _SPEC_TOKEN.match(t):
            continue
        squashed = squash(t)
        if not squashed:
            continue
        has_d = any(c.isdigit() for c in squashed)
        has_a = any(c.isalpha() for c in squashed)
        if has_d and has_a and len(squashed) >= 2:
            return ModelToken(squashed, strong=True)
        if squashed.isdigit() and best_weak is None:
            best_weak = squashed
    return ModelToken(best_weak, strong=False) if best_weak else None


def brand_of(text: str, known_brands: Iterable[str]) -> Optional[str]:
    """
    The known brand named in the text, squashed. None if absent.

    Matches on TOKEN BOUNDARIES, not raw substrings. Searching the squashed
    string for a squashed brand looks equivalent and is not: measured
    2026-07-31, 'Canon EOS 3000D DSLR Camera 18-55 mm Lens' squashes to
    '...ds|lrca|mera...' and matched the brand **RCA**, so a Canon query and its
    own Canon catalogue entry were judged different brands and the conflict rule
    rejected a perfect match. Short brand names -- RCA, LG, TCL, Mi -- make this
    failure common rather than exotic.

    Consecutive tokens are also joined before comparison, so a brand stored as
    'OnePlus' still matches a user who types 'one plus'.

    Longest match wins. With several hundred brands in the catalogue, first-match
    would let a two-letter brand shadow the real one.
    """
    toks = _WORD.findall(text.lower())
    spans: set[str] = set()
    for i in range(len(toks)):
        acc = ""
        for j in range(i, min(i + 3, len(toks))):  # brands run to ~3 words
            acc += toks[j]
            spans.add(acc)
    best = None
    for b in known_brands:
        sb = squash(b)
        if sb and sb in spans and (best is None or len(sb) > len(best)):
            best = sb
    return best


def _ngrams(s: str, n: int = NGRAM) -> Counter:
    if len(s) < n:
        return Counter([s]) if s else Counter()
    return Counter(s[i:i + n] for i in range(len(s) - n + 1))


def trigram_cosine(a: str, b: str) -> float:
    """Cosine similarity over character-trigram count vectors of squashed text."""
    ca, cb = _ngrams(squash(a)), _ngrams(squash(b))
    if not ca or not cb:
        return 0.0
    shared = set(ca) & set(cb)
    if not shared:
        return 0.0
    dot = sum(ca[g] * cb[g] for g in shared)
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (na * nb) if na and nb else 0.0


def trigram_containment(a: str, b: str) -> float:
    """
    Overlap coefficient over trigrams: shared / min(len(a), len(b)).

    Used INSTEAD of cosine for ranking, because the asymmetry it ignores is the
    normal case here and cosine punishes it hard. A user types "nest mini"; the
    catalogue holds "Google Nest Mini 2nd Gen Smart Speaker". Every trigram of
    the query is in the title -- that is a complete match on everything the user
    said -- but cosine reads the title's extra 30 characters as evidence of
    difference and scored the pair 0.45. Measured 2026-07-31, cosine ranking
    missed "nest mini" entirely and left "atomberg renesa fan" and "oneplus
    bullets z2" stranded in the grey band at 0.81, just under the accept line.

    The risk this takes on is that a very short query is contained in many
    titles. That is handled where it belongs -- AMBIGUITY_MARGIN refuses to pick
    between candidates it cannot separate, so an over-broad query returns
    several candidates rather than one confident wrong answer.
    """
    ca, cb = _ngrams(squash(a)), _ngrams(squash(b))
    if not ca or not cb:
        return 0.0
    shared = sum(min(ca[g], cb[g]) for g in set(ca) & set(cb))
    return shared / min(sum(ca.values()), sum(cb.values()))


def token_overlap(a: str, b: str) -> float:
    """
    Containment, not Jaccard.

    Jaccard punishes length asymmetry, and asymmetry is the normal case here: a
    query is "boat airdopes 141" and the catalogue entry is "boAt Airdopes 141
    True Wireless Earbuds". Those should score 1.0 on token evidence -- every
    query token is present -- and Jaccard gives 0.5 purely because the
    catalogue entry is more verbose.
    """
    ta, tb = set(tokens(a)), set(tokens(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def similarity(a: str, b: str, known_brands: Sequence[str] = ()) -> float:
    """
    How strongly do these two names refer to the same product? [0, 1].

    Surface similarity is the base; model number and brand act as overrides,
    because both are identity claims rather than shades of resemblance.
    """
    if squash(a) == squash(b):
        return 1.0

    base = W_TRIGRAM * trigram_containment(a, b) + W_TOKEN * token_overlap(a, b)

    # Brand is resolved BEFORE the model rules and feeds them. Two different
    # brands reusing a number ('Buds 3') is common, and letting a model match
    # override a brand mismatch would resolve a Realme query to a Redmi product.
    brands_agree = False
    if known_brands:
        ba, bb = brand_of(a, known_brands), brand_of(b, known_brands)
        if ba and bb:
            if ba != bb:
                return min(base, BRAND_CONFLICT_CEILING)
            brands_agree = True

    # A tier conflict is checked BEFORE the model-number logic and returns
    # immediately, rather than merely capping `base` -- it must win over the
    # model-agreement floor below too. 'iPhone 17' and 'iPhone 17 Pro Max'
    # share the bare model token '17' and the brand, which is exactly what
    # MODEL_AGREE_FLOOR boosts to 0.90+; without this check running first,
    # that floor would re-inflate the score straight back past the cap this
    # check exists to apply. See _TIER_MARKERS' own comment for what this
    # does and does not cover, and why.
    if tier_markers(a) != tier_markers(b):
        return min(base, TIER_CONFLICT_CEILING)

    ma, mb = model_number(a), model_number(b)

    # An accessory FOR a product is not that product. The test is "b names an
    # accessory and a names none at all", not "b has a marker a lacks" -- a case
    # listing routinely piles up several ('Case ... with Keychain'), and
    # differencing the sets made a case-for-a-case fail to match itself.
    #
    # RESOLVED AFTER BRAND AND MODEL, not before (fixed 2026-08-02). The markers
    # include mount, stand, dock and holder, which are head nouns of real
    # catalogue products and not only of accessories, and running the cap first
    # meant nothing could overturn it. Measured: "omnimount ocsba" -- the exact
    # brand and the exact product code, and nothing else -- scored 0.50 against
    # 'OmniMount OCSBA Universal Sound Bar Mount for 32-Inch or Larger' and
    # resolve_query returned NO candidates at all, because a mount is inevitably
    # "an accessory a query for it does not name". The product was reachable
    # only by typing its category noun.
    #
    # The exemption is narrow: the query must name THIS LISTING'S OWN brand, the
    # model evidence must be absent on both sides or strong and agreeing, AND the
    # query must not be what the listing says it is FOR. Agreement on a WEAK
    # token is not enough -- 'boat rockerz 510' against 'boAt Rockerz 510 Carry
    # Case' agrees on brand and on the bare 510, and that is a genuine accessory.
    #
    # THE "for" CLAUSE WAS ADDED 2026-08-03 AND THE EXEMPTION WAS WRONG WITHOUT
    # IT. The original reasoning was that an accessory listing carries the
    # ACCESSORY MAKER's brand, so naming that brand means asking for the
    # accessory. That fails whenever the title names the DEVICE's brand instead,
    # which accessory listings do constantly for searchability. Measured:
    #
    #   query 'Apple Watch'
    #   title 'Road ID for Apple Watch Sport - Apple Watch ID, Apple Watch
    #          Accessory, Apple Watch Band'
    #
    # brand_of reads 'apple' from BOTH sides -- the maker is Road ID -- neither
    # side has a model token, so the exemption fired and this scored 1.000. It
    # was found when 6,332 Reddit units keyed by search term were resolved
    # against the catalogue: 'Apple Watch' landed on a wristband ID tag and
    # 'Apple AirPods' and 'Apple iPhone' both landed on a MagSafe charger.
    #
    # English marks the relation explicitly. An accessory names its target after
    # "for": 'Road ID FOR Apple Watch', 'Maxjoy FOR AirPods Pro 2 Case'. A
    # product that merely happens to be a mount does not -- 'OmniMount OCSBA
    # Universal Sound Bar Mount FOR 32-Inch or Larger' puts a SIZE after "for",
    # not the queried thing. So the exemption is refused when the query's own
    # tokens sit after a "for" in the listing.
    # A listing that says it is FOR the queried thing is an accessory for it,
    # whether or not it uses a noun from _ACCESSORY_MARKERS. That list cannot be
    # complete, and the gap is not hypothetical:
    #
    #   query 'Apple Watch'
    #   title 'Road ID for Apple Watch Sport - Apple Watch ID, Apple Watch
    #          Accessory, Apple Watch Running'
    #
    # scored 1.000. It is a wristband ID tag. The title contains no marker --
    # 'accessory' itself is not one, and adding it would not generalise -- so
    # the marker rule below never fired, while the query's tokens are stuffed
    # through the title often enough that trigram and token overlap both
    # saturate. Found 2026-08-03 when 6,332 Reddit units keyed by search term
    # were resolved against the catalogue.
    if names_target_of(a, b) and not accessory_markers(a):
        return min(base, ACCESSORY_CEILING)

    if accessory_markers(b) and not accessory_markers(a):
        models_absent = ma is None and mb is None
        models_confirm = bool(
            ma and mb and ma.strong and mb.strong and _models_agree(ma, mb, a, b)
        )
        if not (brands_agree and (models_absent or models_confirm)):
            return min(base, ACCESSORY_CEILING)

    if ma and mb:
        if not _models_agree(ma, mb, a, b):
            # The veto, and it applies to WEAK tokens too: 'Rockerz 450' and
            # 'Rockerz 510' differ in nothing else, and surface similarity is
            # near-blind to the one character that matters.
            return min(base, MODEL_CONFLICT_CEILING)
        # Strong tokens are near-unique and stand alone. A bare number does not:
        # it identifies only WITHIN a line, so it needs the brand to agree too.
        # With that pairing, "boAt Rockerz 450 Review - Best Budget Headphones?"
        # is recognised as the boAt Rockerz 450 despite a video title's worth of
        # extra marketing words, while "jbl go 3" still fails against an
        # unrelated "Random Widget 3 Piece Set" -- no brand, no boost.
        if (ma.strong and mb.strong) or brands_agree:
            return max(base, MODEL_AGREE_FLOOR)

    # A query that NAMES A GENERATION against a listing with NO generation
    # marker of its own at all -- deliberately asymmetric, and deliberately
    # NOT the `ma and mb` case above (that needs a value on both sides to
    # compare). CONFIRMED LIVE 2026-09-23: 'iphone 15' (query, model '15')
    # scored 0.60 -- comfortably over _CANDIDATE_MIN_RELEVANCE -- against
    # 'iPhone Air 256 GB' (listing, model_number None: 'Air' is a name, not
    # a digit, and '256' is correctly read as a capacity spec, not a
    # model). Base similarity alone cannot tell these apart because
    # 'iphone' dominates both short strings' trigrams; the listing's total
    # ABSENCE of any generation marker, set against a query that gave one,
    # is exactly the kind of identity claim this module's own docstring
    # says a model number should settle, and here it settles it the same
    # way an outright disagreement would -- the listing simply never said
    # which generation, or any, it is.
    #
    # NOT the reverse (`mb and not ma`): a query naming NO generation must
    # keep matching every member of a product line ('boat rockerz' ->
    # 'Boat Rockerz 450') -- that asymmetry is this module's whole reason
    # for existing (see AMBIGUITY_MARGIN and resolve_query's own
    # docstring), and reversing this check would break it outright.
    #
    # No tier_markers() exemption needed: model_number() scans for a digit
    # independently of any tier word in the SAME title ('iPhone 15 Pro
    # Max' still extracts '15' -- confirmed), so a real tier-suffixed
    # listing for the queried generation already has mb set and takes the
    # `if ma and mb` branch above instead of reaching this one at all.
    if ma and not mb:
        return min(base, MODEL_CONFLICT_CEILING)

    return base


# A partial model designator must be at least this long to count as the same
# model. Below it, coincidence is likelier than abbreviation: 'z2' is a suffix
# of 'xz2' and they are different products.
MIN_PARTIAL_MODEL = 3


_MODEL_SPLIT = re.compile(r"^([a-z]+)(\d+)$")


def _models_agree(a: ModelToken, b: ModelToken,
                  text_a: str = "", text_b: str = "") -> bool:
    """
    Same model, allowing either side to write it differently.

    Two spellings have to be reconciled, and both are things real users type.

    PARTIAL QUOTE -- people drop the series prefix: 'srs xb13' for the SRS-XB13,
    'xm5' for the WH-1000XM5. A whitespace split then yields a different token
    from the hyphenated catalogue spelling. Measured 2026-07-31, "srs xb13"
    extracted 'xb13' against the listing's 'srsxb13' and the veto REJECTED a
    correct match at 0.40. Restricted to affixes of two STRONG tokens, at least
    MIN_PARTIAL_MODEL long: a fragment shared in the middle ('520' inside both
    'ch520' and 'ax5201') is coincidence, not abbreviation.

    SPACED GENERATION -- the catalogue writes 'Galaxy Buds2', the user types
    'galaxy buds 2'. The space turns one strong token into a weak bare digit,
    which the veto read as a conflict and rejected. Reconciled by splitting the
    strong token into its alphabetic stem and digits, then requiring the stem to
    appear as a real word in the other name: 'buds2' -> 'buds' + '2', and the
    query does say "buds". Checking the stem is what keeps this narrow -- a bare
    '2' does NOT agree with '512' or with an unrelated 'a2'.

    MISSING SPACE, BOTH SIDES STRONG -- a user runs two words together instead
    of dropping one: 'oneplus bulletsz2 bluetoothwireless' for 'OnePlus Bullets
    Z2 Bluetooth Wireless Earphones'. 'bulletsz2' mixes letters and digits, so
    it reads as its own strong model token, and against the catalogue's 'z2' the
    short-fragment guard below fires -- 'z2' is exactly the coincidence it
    exists to catch (a suffix of unrelated 'xz2'). The two cases are told apart
    by the leftover text: strip the shared suffix/prefix and 'bulletsz2' leaves
    'bullets', a real word the title itself uses; 'xz2' leaves 'x', which
    'phone z2' does not say anywhere. Measured 2026-08-19: the correctly-spaced
    query resolved at 1.0 while the run-together one scored 0.40 and vanished
    from the candidate list entirely, on a product that is in the catalogue.
    """
    if a.value == b.value:
        return True

    if a.strong and b.strong:
        if len(a.value) <= len(b.value):
            short, short_text, long_ = a.value, text_a, b.value
        else:
            short, short_text, long_ = b.value, text_b, a.value
        if not (long_.startswith(short) or long_.endswith(short)):
            return False
        if len(short) >= MIN_PARTIAL_MODEL:
            return True
        remainder = long_[:-len(short)] if long_.endswith(short) else long_[len(short):]
        return remainder in set(_WORD.findall(short_text.lower()))

    # One strong, one a bare number.
    strong, weak = (a, b) if a.strong else (b, a)
    other_text = text_b if a.strong else text_a
    m = _MODEL_SPLIT.match(strong.value)
    if not m or not weak.value.isdigit():
        return False
    stem, digits = m.group(1), m.group(2)
    if digits != weak.value:
        return False
    return stem in set(_WORD.findall(other_text.lower()))


# --------------------------------------------------------------------------- API


@dataclass
class Candidate:
    product_id: str
    title: str
    score: float
    method: str  # exact | cosine | grey

    @property
    def accepted(self) -> bool:
        return self.method in ("exact", "cosine")


@dataclass
class Resolution:
    """
    The outcome of a lookup. `product_id` is None unless something was ACCEPTED,
    so a grey-zone near-miss can never be read as a match by a caller that only
    checks that field.
    """
    query: str
    product_id: Optional[str] = None
    score: float = 0.0
    method: Optional[str] = None
    candidates: list[Candidate] = field(default_factory=list)

    @property
    def resolved(self) -> bool:
        return self.product_id is not None

    @property
    def needs_verification(self) -> bool:
        """Nothing accepted, but something landed in the grey band."""
        return not self.resolved and any(c.method == "grey" for c in self.candidates)


def _classify(score: float) -> Optional[str]:
    if score >= 1.0:
        return "exact"
    if score >= SIM_MATCH:
        return "cosine"
    if score >= SIM_GREY_LOW:
        return "grey"
    return None


def resolve_query(
    query: str,
    catalogue: Sequence[dict],
    known_brands: Sequence[str] = (),
    top_k: int = 5,
) -> Resolution:
    """
    Resolve a human-typed product name against the catalogue.

    `catalogue` is meta_cache-shaped: dicts with `product_id`, `canonical_title`
    and optionally `brand`. Brands are read from the catalogue when
    `known_brands` is not supplied, so callers do not have to maintain a list.

    Ambiguity is reported, not broken arbitrarily: if the top two accepted
    candidates are within AMBIGUITY_MARGIN of each other, neither is returned as
    the answer and both stay in `candidates`. Silently picking the first of two
    equally good matches is how a demo shows the wrong product with total
    confidence.
    """
    if not query or not query.strip():
        return Resolution(query=query)

    brands = list(known_brands) or [
        p["brand"] for p in catalogue if p.get("brand")
    ]

    scored: list[Candidate] = []
    for entry in catalogue:
        title = entry.get("canonical_title") or ""
        if not title:
            continue
        # The brand is part of the product's identity but is often omitted from
        # the stored title's start; scoring against "<brand> <title>" as well and
        # taking the better of the two lets "sony wh-ch520" match a title that
        # happens to lead with the model.
        s = similarity(query, title, brands)
        if entry.get("brand"):
            s = max(s, similarity(query, f"{entry['brand']} {title}", brands))
        method = _classify(s)
        if method:
            scored.append(Candidate(entry["product_id"], title, s, method))

    scored.sort(key=lambda c: -c.score)
    result = Resolution(query=query, candidates=scored[:top_k])

    accepted = [c for c in scored if c.accepted]
    if not accepted:
        return result
    if len(accepted) > 1 and (accepted[0].score - accepted[1].score) < AMBIGUITY_MARGIN:
        return result  # genuinely ambiguous -- candidates are populated, answer is not

    result.product_id = accepted[0].product_id
    result.score = accepted[0].score
    result.method = accepted[0].method
    return result


# Two accepted candidates closer than this are not distinguishable by this
# method, and choosing between them would be arbitrary.
AMBIGUITY_MARGIN = 0.05


def verify_alias(
    candidate_name: str,
    product_title: str,
    brand: Optional[str] = None,
    known_brands: Sequence[str] = (),
) -> tuple[bool, float, Optional[str]]:
    """
    Does `candidate_name` -- a video title, a listing string -- refer to this product?

    Returns (accepted, score, method). GREY is NOT accepted: for collection this
    is the right asymmetry, since a wrong video costs a whole product's worth of
    contaminated units while a rejected borderline one costs only that video.
    """
    brands = list(known_brands) or ([brand] if brand else [])
    full = f"{brand} {product_title}" if brand else product_title
    score = max(
        similarity(candidate_name, product_title, brands),
        similarity(candidate_name, full, brands),
    )
    method = _classify(score)
    return (method in ("exact", "cosine")), score, method
