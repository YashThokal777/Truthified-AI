"""
Shared text normalisation for product names.

WHY THIS MODULE EXISTS
    `squash()` and the "is this token a measurement?" test were each implemented
    twice, in `src/resolve/matcher.py` and `src/collect/youtube_loader.py`. Both
    pairs answer the same question about the SAME catalogue, and the second
    copies drifted -- which is the failure this project has now hit three times
    (the f5 penalty in three modules, the E5 sampler's private source list, and
    this). Measured 2026-08-02 over the 329 real titles, the two spec-token
    regexes disagreed on 9 of 15 probe tokens and produced:

        matcher.model_number   returned a MEASUREMENT as a STRONG model token
                               for 15/329 titles -- '2a', '3pack', '2pack',
                               '40pcs', '16oz'. A strong token fires the veto,
                               so similarity() capped at MODEL_CONFLICT_CEILING
                               and those products could not be resolved by name.

        youtube._model_number  did the same for 2/329 -- '50L', '24K' -- and
                               there a false model is the strongest signal in
                               video_is_relevant, so it never matches and the
                               product loses its entire second source.

    Neither list was wrong on purpose. matcher lacked pack/pcs/oz/a/x; youtube
    lacked l/mah/k/wh/rpm. Each had units the other needed, which is what two
    copies of one idea look like after a few months.

THE UNIT LIST IS THE UNION, and that direction is deliberate. A false negative
here (failing to recognise a spec) invents a model number, and `_model_number`'s
own docstring is explicit that a wrong model number is strictly worse than none:
None falls through to weaker checks, whereas a wrong one is the strongest signal
available and simply never matches. Being generous about what counts as a
measurement is therefore the safe direction.
"""

from __future__ import annotations

import re

# Measurement and packaging units. A number immediately followed by one of these
# is a specification shared with every competing product, not an identity.
#
# 'a' (amperes) and 'x' (zoom/multiplier) are in here on catalogue evidence, not
# by symmetry: '12V 2A Power Adapter', '3.4A 4 USB', '1625W/13A', '30x Optical
# Zoom', '42x Optical Zoom' and '52X Recordable' are all real titles. The cost is
# that a genuinely digit-first model ending in a bare 'a' or 'x' -- a Redmi 10A,
# say -- would be read as a spec. No such product is in this corpus; if the
# catalogue gains Indian phone models, revisit this line specifically.
SPEC_UNITS = (
    "mm cm m km l ml g kg mg w kw v mv hz khz mhz ghz kb mb gb tb "
    "inch in ft feet foot yd oz lb lbs mah wh rpm cmh k a x "
    "pack pk pc pcs piece pieces set "
    "h hr hrs"
    # 'h'/'hr'/'hrs' (battery-life HOURS) added 2026-08-31: CONFIRMED LIVE
    # that model_number() read '60H' (from "60H Battery") as a STRONG model
    # token for boAt Rockerz listings, capping similarity() at
    # MODEL_CONFLICT_CEILING against the query's real (weak) model number
    # '255' -- trigram/token overlap were both a perfect 1.0 for the exact
    # right product, and the veto still fired. Same failure class this
    # module's own docstring already documents for pack/pcs/oz/l/mah/k/wh/
    # rpm; "60H Battery"/"40HRS Battery Life" is simply as common on live
    # Amazon.in listings as those units are, just not in either original list.
).split()

# Optional space or hyphen between number and unit: '1200 mm', '32-Inch' and
# '5000mAh' are the same kind of token. matcher's copy allowed only a space and
# so read '32-Inch' as a STRONG model; youtube's allowed only a hyphen.
SPEC_TOKEN_RE = re.compile(
    r"^\d+(?:\.\d+)?[\s-]*(?:" + "|".join(SPEC_UNITS) + r")$",
    re.IGNORECASE,
)

_SQUASH_RE = re.compile(r"[^a-z0-9]+")


def squash(text: str) -> str:
    """
    Lowercase, strip every non-alphanumeric character.

    'Zeb-Vita' and 'ZebVita' are the same product; 'WH-CH520' and 'WHCH520' are
    the same model. Comparing raw lowercase strings makes them different, and
    the failure is silent -- the product simply never matches and loses its
    second source.
    """
    return _SQUASH_RE.sub("", text.lower())


def is_spec_token(token: str, next_token: str = "") -> bool:
    """
    Is this a measurement rather than a model designator?

    `next_token` supports the SPACED form, where the number and its unit are
    separate tokens ('1200' followed by 'mm'). Callers that tokenise on
    whitespace need it; callers that keep '1200mm' as one token do not.
    """
    if SPEC_TOKEN_RE.match(token.strip()):
        return True
    return bool(next_token) and bool(SPEC_TOKEN_RE.match(f"{token.strip()} {next_token.strip()}"))
