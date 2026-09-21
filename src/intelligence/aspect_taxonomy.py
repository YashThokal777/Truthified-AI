"""
Category-aware aspect taxonomy for ABSA (src/intelligence/absa.py).

WHY THIS EXISTS
    absa.py's ASPECT_PATTERNS (battery, sound, display, build, price,
    connectivity, comfort, performance) was one fixed set of 8 aspects for
    every product category -- a phone review and a pair of earbuds were
    read through the identical lens, so "Sentiment by Feature" on an
    earbuds product could show "Display" (never mentioned, never shown as
    covered) while having no slot for "ANC" or "Call Quality" at all.
    Requested directly, 2026-09-16, with a worked example: a mouse/keyboard
    taxonomy (sensor, click feel, companion software) is right for a mouse,
    wrong for the Airdopes case it was actually being shown against.

    This module supplies a PER-CATEGORY taxonomy instead. `detect_category`
    reads the product title; `taxonomy_for` returns that category's aspect
    definitions, falling back to UNIVERSAL_ASPECTS -- deliberately IDENTICAL
    to absa.py's original 8, so a product in a category this module doesn't
    cover yet keeps today's exact behaviour, never a blank Overview.

    absa.py's extraction functions stay generic (they take a `patterns`
    dict rather than importing one fixed dict) -- this module is the only
    place a new category needs to be added; nothing about clause-splitting
    or polarity scoring changes per category. src/intelligence/relevance.py
    and src/intelligence/transcript_evidence.py import absa.ASPECT_PATTERNS
    directly for their own, unrelated purpose (a broad "does this text
    address any product aspect at all" relevance net) and are deliberately
    NOT made category-aware here -- that is a more foundational filter than
    which aspects Overview highlights, and changing it was not asked for.

SCOPE, AND WHY IT STOPS HERE
    Full taxonomies for phones, laptops, tablets, audio (earbuds /
    headphones / neckbands -- merged, since their aspects overlap almost
    completely and a regex-level extractor cannot reliably tell an in-ear
    review from an over-ear one), smartwatches, bluetooth speakers and
    power banks -- the categories this project's own demo panel actually
    searches (see the "demo panel expects Indian products" project memory:
    boAt/Noise/JBL/Sony, overwhelmingly audio/wearables). Everything else
    (TVs, monitors, cameras, routers, gaming peripherals, ...) falls back
    to UNIVERSAL_ASPECTS -- narrower coverage there, but adding a category
    later is one CATEGORIES entry, not a pipeline change.

    Each category lists 7 aspects -- the "best for Overview" tier a shopper
    actually reads, not the full 15-25 a spec sheet could enumerate. This is
    a deliberate cut, not a shortcut: absa.py's own baseline scores 0.506
    accuracy on mixed-polarity SemEval sentences (barely above chance), and
    splitting that same budget across "Display Quality" vs "Display
    Brightness" vs "Display Refresh Rate" as three separate regex-matched
    aspects would not produce three distinct, trustworthy readings from a
    two-sentence review -- it would produce three noisy ones.

WHY REGEX AND NOT A CLASSIFIER
    Same choice absa.py's own ASPECT_PATTERNS already made, for the same
    reason: these are recall-oriented buckets a clause gets ROUTED to,
    with the actual polarity call left to the (separately validated)
    sentiment model on that clause -- a false-positive route dilutes into
    a weak/neutral reading, a missed one costs the aspect an observation
    entirely, which is the worse failure for a feature whose whole point is
    surfacing what reviewers said. Not tuned/measured per category the way
    the base 8 were (absa.py's own docstring reports that measurement) --
    an honest gap, not hidden: treat a category's exact aspect list as a
    reasoned first cut, worth revisiting once real per-category coverage
    numbers exist the way absa.py's own docstring reports for the base 8.
"""

from __future__ import annotations

import re
from typing import Optional

Taxonomy = dict[str, dict[str, str]]  # aspect_key -> {"label", "pattern"}

# Deliberately IDENTICAL to absa.ASPECT_PATTERNS -- not re-derived, so the
# two can never drift apart, and so a product this module cannot categorise
# keeps EXACTLY today's behaviour. Labels are the single source of truth
# moved here from src/api/services.py's former standalone ASPECT_LABELS
# dict (nothing else imported it -- confirmed before the move).
UNIVERSAL_ASPECTS: Taxonomy = {
    "battery": {"label": "Battery",
               "pattern": r"\b(batter|charg|power ?bank|backup|mah\b)"},
    "sound": {"label": "Sound",
             "pattern": r"\b(sound|audio|bass|treble|music|volume|noise ?cancel|anc\b|mic\b)"},
    "display": {"label": "Display",
               "pattern": r"\b(screen|display|resolution|brightness|pixel|touch)"},
    "build": {"label": "Build Quality",
             "pattern": r"\b(build|material|plastic|sturdy|durab|flimsy)"},
    "price": {"label": "Price",
             "pattern": r"\b(price|value for money|worth|expensive|cheap|budget|cost)"},
    "connectivity": {"label": "Connectivity",
                     "pattern": r"\b(bluetooth|wi-?fi|connect|pair|range|latency)"},
    "comfort": {"label": "Comfort",
               "pattern": r"\b(comfort|fit\b|ear|wear|light ?weight|heavy)"},
    "performance": {"label": "Performance",
                    "pattern": r"\b(perform|speed|fast|slow|lag|smooth|responsive)"},
}

# Every pattern below follows UNIVERSAL_ASPECTS' own idiom, not a stricter
# one: a leading `\b` only, so a stem like "comfort" still matches
# "comfortable" and "batter" still matches "battery"/"batteries" -- ADDING a
# trailing `\b(...)`  after the whole group (an early draft of this file
# did) breaks exactly that, since it then requires a word boundary right
# after WHATEVER alternative matched, silently rejecting "controls" against
# a "touch control" alternative and "comfortable" against "comfort" alike.
# An internal `\bshort\b` is added only to individual tokens short/generic
# enough to risk a false substring match elsewhere (mah, anc, mic, ram, ui,
# ios, app, gps, pd, aux, ipx, fit, pen, band, tap, cpu, gpu) -- the same
# selective judgement absa.py's own ASPECT_PATTERNS already applies to
# "mah\b"/"anc\b"/"mic\b"/"fit\b".
CATEGORIES: dict[str, Taxonomy] = {

    "phone": {
        "display": {"label": "Display",
                   "pattern": r"\b(display|screen|resolution|brightness|amoled|oled|refresh rate|pixel)"},
        "camera": {"label": "Camera",
                  "pattern": r"\b(camera|photo|picture|selfie|zoom|megapixel|\d+ ?mp\b|low.?light|video quality)"},
        "performance": {"label": "Performance",
                       "pattern": r"\b(perform|processor|chipset|snapdragon|mediatek|multitask|ram\b|heat(ing)?|throttl|lag|smooth|fast|slow)"},
        "battery": {"label": "Battery",
                   "pattern": r"\b(batter|backup|mah\b|drains?)"},
        "charging": {"label": "Charging",
                    "pattern": r"\b(charg|adapter|charging cable)"},
        "software": {"label": "Software",
                    "pattern": r"\b(software|ui\b|update|bloatware|android|ios\b|bug)"},
        "build": {"label": "Build Quality",
                 "pattern": r"\b(build|material|glass|sturdy|durab|flimsy|design)"},
    },

    "laptop": {
        "performance": {"label": "Performance",
                       "pattern": r"\b(perform|processor|cpu\b|gpu\b|ram\b|multitask|lag|smooth|fast|slow|graphics)"},
        "display": {"label": "Display",
                   "pattern": r"\b(display|screen|resolution|brightness|panel|color accuracy|bezel)"},
        "battery": {"label": "Battery",
                   "pattern": r"\b(batter|backup|charg)"},
        "keyboard": {"label": "Keyboard",
                    "pattern": r"\b(keyboard|keys?\b|typing|backlit|trackpad|touchpad)"},
        "thermals": {"label": "Thermals",
                    "pattern": r"\b(therm|heat(ing)?|fan noise|throttl|cooling)"},
        "build": {"label": "Build Quality",
                 "pattern": r"\b(build|hinge|chassis|material|sturdy|flimsy|aluminum|aluminium)"},
        "portability": {"label": "Portability",
                       "pattern": r"\b(portab|light ?weight|heavy|thin|slim|carry)"},
    },

    "tablet": {
        "display": {"label": "Display",
                   "pattern": r"\b(display|screen|resolution|brightness|panel|touch response)"},
        "performance": {"label": "Performance",
                       "pattern": r"\b(perform|processor|chipset|multitask|lag|smooth|fast|slow)"},
        "battery": {"label": "Battery",
                   "pattern": r"\b(batter|backup|charg)"},
        "stylus": {"label": "Stylus",
                  "pattern": r"\b(stylus|pen\b|pencil|s ?pen|writing)"},
        "speakers": {"label": "Speakers",
                    "pattern": r"\b(speaker|sound|audio|loud|bass)"},
        "software": {"label": "Software",
                    "pattern": r"\b(software|ui\b|update|app support|android|ios\b)"},
        "build": {"label": "Build Quality",
                 "pattern": r"\b(build|material|sturdy|durab|flimsy)"},
    },

    # Earbuds, headphones, neckbands and TWS -- one category (see module
    # docstring on why these are not split further).
    "audio": {
        "sound": {"label": "Sound Quality",
                 "pattern": r"\b(sound|audio|bass|treble|vocal|music|clarity|loud(ness)?)"},
        "battery": {"label": "Battery Life",
                   "pattern": r"\b(batter|backup|playback|hours? of (music|playback|use)|charg|mah\b)"},
        "comfort": {"label": "Comfort & Fit",
                   "pattern": r"\b(comfort|fit\b|ear ?tip|wear|light ?weight|heavy|ergonom)"},
        "call_quality": {"label": "Call Quality",
                        "pattern": r"\b(call quality|microphone|mic\b|voice clarity|calling experience)"},
        "anc": {"label": "ANC / Noise Isolation",
               "pattern": r"\b(anc\b|noise ?cancel|noise isolation|ambient sound|transparency mode)"},
        "connectivity": {"label": "Connectivity",
                        "pattern": r"\b(bluetooth|pair(ing)?|connect|range|latency|dropout|disconnect)"},
        "controls": {"label": "Controls",
                    "pattern": r"\b(touch controls?|buttons?|tap\b|swipe|gesture)"},
    },

    "smartwatch": {
        "display": {"label": "Display",
                   "pattern": r"\b(display|screen|brightness|amoled|always.?on)"},
        "battery": {"label": "Battery",
                   "pattern": r"\b(batter|backup|charg)"},
        "health_tracking": {"label": "Health Tracking",
                           "pattern": r"\b(health|heart rate|spo2|sleep track|step count|fitness track)"},
        "gps": {"label": "GPS",
               "pattern": r"\b(gps\b|location track|route)"},
        "calling": {"label": "Calling",
                   "pattern": r"\b(call(ing)?|bluetooth calling|speaker|mic\b)"},
        "software": {"label": "Software",
                    "pattern": r"\b(software|app\b|ui\b|watch ?face|update)"},
        "comfort": {"label": "Comfort",
                   "pattern": r"\b(comfort|strap|band\b|wear|fit\b)"},
    },

    "speaker": {
        "sound": {"label": "Sound Quality",
                 "pattern": r"\b(sound|audio|clarity|vocal|treble)"},
        "bass": {"label": "Bass",
                "pattern": r"\b(bass|thump|boomy)"},
        "loudness": {"label": "Loudness",
                    "pattern": r"\b(loud(ness)?|volume|room.?filling)"},
        "battery": {"label": "Battery",
                   "pattern": r"\b(batter|backup|charg)"},
        "connectivity": {"label": "Connectivity",
                        "pattern": r"\b(bluetooth|pair(ing)?|connect|range|aux\b)"},
        "portability": {"label": "Portability",
                       "pattern": r"\b(portab|light ?weight|carry|compact|size)"},
        "durability": {"label": "Durability",
                      "pattern": r"\b(durab|water ?proof|water ?resist|ipx\d?\b|drop(ped)?|sturdy)"},
    },

    "powerbank": {
        "capacity": {"label": "Capacity",
                    "pattern": r"\b(capacity|mah\b|charge cycles)"},
        "charging_speed": {"label": "Charging Speed",
                          "pattern": r"\b(charg(e|ing) speed|fast charg|quick charg|hours? to (fully )?charge)"},
        "output": {"label": "Output",
                  "pattern": r"\b(output|watt|power delivery|pd\b|usb.?c output)"},
        "portability": {"label": "Portability",
                       "pattern": r"\b(portab|light ?weight|compact|size\b|carry)"},
        "heat": {"label": "Heat",
                "pattern": r"\b(heat(ing)?|warm|overheat)"},
        "build": {"label": "Build Quality",
                 "pattern": r"\b(build|material|sturdy|durab|flimsy)"},
        "price": {"label": "Price",
                 "pattern": r"\b(price|value for money|worth|expensive|cheap|budget|cost)"},
    },
}

# Checked in this order, first match wins -- more distinctive keywords
# first so a title naming several product-ish words resolves to the one it
# actually is (a "Bluetooth speaker" should not fall through to "audio" on
# the word "sound", so speaker is checked before audio).
_TABLET_RE = re.compile(r"\b(tablet|ipad|galaxy tab|tab s\d)\b", re.I)
_LAPTOP_RE = re.compile(r"\b(laptop|notebook|macbook|chromebook|ultrabook|thinkpad|ideapad|zenbook|vivobook)\b", re.I)
_SMARTWATCH_RE = re.compile(r"\b(smart ?watch|fitness (band|tracker)|galaxy watch|apple watch)\b", re.I)
_POWERBANK_RE = re.compile(r"\bpower ?bank\b", re.I)
_SPEAKER_RE = re.compile(r"\b(bluetooth speaker|portable speaker|party speaker|smart speaker|soundbar)\b", re.I)
_AUDIO_RE = re.compile(
    r"\b(earbuds?|earphones?|headphones?|headset|neckband|true wireless|\btws\b|airdopes|airpods|\bbuds\b)\b",
    re.I)

_DETECTORS: tuple[tuple[str, re.Pattern], ...] = (
    ("tablet", _TABLET_RE),
    ("laptop", _LAPTOP_RE),
    ("smartwatch", _SMARTWATCH_RE),
    ("powerbank", _POWERBANK_RE),
    ("speaker", _SPEAKER_RE),
    ("audio", _AUDIO_RE),
)


def detect_category(title: Optional[str]) -> str:
    """The taxonomy key for this product title, or "universal" when none of
    the covered categories match. Phone detection is delegated to
    src.collect.web_specs.is_phone_title -- the same phone/not-phone call
    the spec-fallback chain already makes, so the two features can never
    disagree about what counts as a phone."""
    title = title or ""
    for key, pattern in _DETECTORS:
        if pattern.search(title):
            return key
    from src.collect.web_specs import is_phone_title

    if is_phone_title(title):
        return "phone"
    return "universal"


def taxonomy_for(category: str) -> Taxonomy:
    return CATEGORIES.get(category, UNIVERSAL_ASPECTS)


def patterns_for(category: str) -> dict[str, str]:
    """key -> regex pattern string, the shape absa.apply_absa's `patterns`
    argument expects."""
    return {k: v["pattern"] for k, v in taxonomy_for(category).items()}
