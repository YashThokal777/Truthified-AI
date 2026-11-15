"""
The link-preview image for one product page (WhatsApp, X, LinkedIn...):
1200x630, the product's name and its two scores, drawn with Pillow.

Only ever drawn from an assessment already in the server's cache -- a
crawler fetching a shared link must never start a live scrape (the same
reason product pages are noindex, see src.api.main._NOINDEX_PREFIXES). With
nothing cached the caller serves the site-wide og-image.png instead.
"""
from __future__ import annotations

import io
import textwrap
from functools import lru_cache
from typing import Optional

W, H = 1200, 630
BG = (245, 245, 247)
CARD = (255, 255, 255)
INK = (29, 29, 31)
MUTED = (110, 110, 115)
BLUE = (0, 122, 255)
# Same wording as the product page (App.jsx BAND_EVIDENCE_PHRASE).
BAND_PHRASE = {
    "Strong": "Strong evidence",
    "Reasonably trustworthy": "Reasonably strong evidence",
    "Mixed": "Mixed evidence",
    "Low - treat with caution": "Weak evidence",
}
BAND_COLOUR = {
    "Strong": (52, 199, 89),
    "Reasonably trustworthy": (0, 122, 255),
    "Mixed": (255, 149, 0),
    "Low - treat with caution": (255, 59, 48),
}

# Bold/regular pairs, first one found wins: Linux servers, then Windows dev
# machines, then macOS. Pillow's own scalable default is the last resort.
_FONT_CANDIDATES = {
    True: ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "C:/Windows/Fonts/segoeuib.ttf",
           "C:/Windows/Fonts/arialbd.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"],
    False: ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"],
}


@lru_cache(maxsize=16)
def _font(size: int, bold: bool = False):
    from PIL import ImageFont

    for path in _FONT_CANDIDATES[bold]:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _score_block(draw, x: int, y: int, label: str, value: Optional[int], sub: str,
                 colour) -> None:
    draw.rounded_rectangle((x, y, x + 500, y + 230), radius=28, fill=CARD)
    draw.text((x + 36, y + 30), label.upper(), font=_font(24, True), fill=MUTED)
    num = str(value) if value is not None else "–"
    draw.text((x + 36, y + 66), num, font=_font(96, True), fill=INK)
    num_w = draw.textlength(num, font=_font(96, True))
    if value is not None:
        draw.text((x + 48 + num_w, y + 120), "/ 100", font=_font(30), fill=MUTED)
    draw.ellipse((x + 36, y + 193, x + 52, y + 209), fill=colour)
    draw.text((x + 64, y + 178), sub, font=_font(28), fill=INK)


def render_share_png(title: str, payload: dict) -> bytes:
    """PNG bytes for `payload` (src.api.services._product_payload)."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    draw.rounded_rectangle((64, 52, 104, 92), radius=10, fill=INK)
    draw.line((74, 72, 82, 80, 95, 64), fill=CARD, width=4)
    draw.text((118, 54), "Truthified", font=_font(32, True), fill=INK)

    lines = textwrap.wrap(title, width=38)[:2]
    if len(textwrap.wrap(title, width=38)) > 2:
        lines[-1] = lines[-1].rstrip(" ,") + "…"
    for i, line in enumerate(lines):
        draw.text((64, 128 + i * 62), line, font=_font(52, True), fill=INK)

    top = 330
    if payload.get("refused"):
        draw.rounded_rectangle((64, top, W - 64, top + 230), radius=28, fill=CARD)
        draw.text((100, top + 60), "Not enough credible reviews to score",
                  font=_font(44, True), fill=INK)
        draw.text((100, top + 130), "Truthified declines to guess when the evidence is thin.",
                  font=_font(30), fill=MUTED)
    else:
        band = payload.get("band") or ""
        trust = round(payload["trust_score"]) if payload.get("display_number") else None
        _score_block(draw, 64, top, "Review trust", trust, BAND_PHRASE.get(band, band),
                     BAND_COLOUR.get(band, MUTED))
        ps = payload.get("product_score") or {}
        if ps.get("available"):
            _score_block(draw, 636, top, "Product score", ps.get("score"), ps.get("band") or "", BLUE)
        else:
            _score_block(draw, 636, top, "Product score", None, "Not rated yet", MUTED)

    n = payload.get("n_total")
    foot = "Reviews from Amazon.in, Reddit and YouTube, with likely fakes set aside"
    if n:
        foot = f"{n} reviews from Amazon.in, Reddit and YouTube, with likely fakes set aside"
    draw.text((64, H - 52), foot, font=_font(24), fill=MUTED)

    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=True)
    return buf.getvalue()
