"""
Regenerate frontend/public's brand images from the logo drawing
(src/Shader.jsx: a speech bubble with a check, on a near-black tile): favicon.svg, apple-touch-icon.png (180x180) and
og-image.png (1200x630, the preview shown when a link is shared).

    .venv/Scripts/python.exe frontend/scripts/make_brand_images.py
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PUBLIC = Path(__file__).resolve().parents[1] / "public"
INK, WHITE, BG, MUTED, BLUE, GREEN = "#1D1D1F", "#FFFFFF", "#F2F2F7", "#6E6E73", "#007AFF", "#248A3D"

FAVICON = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 28 28">
  <rect width="28" height="28" rx="7.5" fill="#1D1D1F"/>
  <path d="M8.6 6.2h10.8a3.6 3.6 0 0 1 3.6 3.6v6.2a3.6 3.6 0 0 1-3.6 3.6h-6.3l-3.9 3.1a.6.6 0 0 1-1-.5v-2.7a3.6 3.6 0 0 1-3.2-3.5V9.8a3.6 3.6 0 0 1 3.6-3.6Z" fill="#FFFFFF"/>
  <path d="M10.6 13.1l2.4 2.4 4.6-4.7" stroke="#1D1D1F" stroke-width="2.1" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""


def font(bold: bool, size: int):
    for name in (("segoeuib.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf")):
        try:
            return ImageFont.truetype(f"C:/Windows/Fonts/{name}", size)
        except OSError:
            continue
    return ImageFont.load_default()


def shield(draw: ImageDraw.ImageDraw, x: float, y: float, s: float) -> None:
    """The 28-unit logo (Shader.jsx MARK_PATHS) drawn at (x, y), scale s px per unit.
    Pillow has no SVG paths, so the bubble is a rounded rectangle plus a tail."""
    p = lambda px, py: (x + px * s, y + py * s)
    draw.rounded_rectangle([p(0, 0), p(28, 28)], radius=7.5 * s, fill=INK)
    draw.rounded_rectangle([p(5, 6.2), p(23, 19.6)], radius=3.6 * s, fill=WHITE)
    draw.polygon([p(8.4, 18.5), p(13.4, 19.6), p(8.6, 23.4), p(7.9, 22.9)], fill=WHITE)
    draw.line([p(10.6, 13.1), p(13.0, 15.5), p(17.6, 10.8)], fill=INK,
              width=max(2, round(2.1 * s)), joint="curve")


def main() -> None:
    PUBLIC.mkdir(parents=True, exist_ok=True)
    (PUBLIC / "favicon.svg").write_text(FAVICON, encoding="utf-8")

    icon = Image.new("RGB", (180, 180), WHITE)
    shield(ImageDraw.Draw(icon), 0, 0, 180 / 28)
    icon.save(PUBLIC / "apple-touch-icon.png")

    og = Image.new("RGB", (1200, 630), BG)
    d = ImageDraw.Draw(og)
    shield(d, 80, 80, 3.4)
    d.text((196, 88), "Truthified", font=font(True, 44), fill=INK)
    d.text((80, 220), "Can you trust", font=font(True, 76), fill=INK)
    d.text((80, 312), "the reviews?", font=font(True, 76), fill=INK)
    d.text((80, 432), "We read Amazon.in, Reddit and YouTube, set aside likely fakes,",
           font=font(False, 30), fill=MUTED)
    d.text((80, 472), "and give you two scores.", font=font(False, 30), fill=MUTED)
    for i, (label, colour) in enumerate((("Review Trust", GREEN), ("Product Score", BLUE))):
        x0 = 80 + i * 300
        d.rounded_rectangle([x0, 538, x0 + 272, 590], radius=26, fill=WHITE)
        d.ellipse([x0 + 22, 556, x0 + 38, 572], fill=colour)
        d.text((x0 + 52, 546), label, font=font(True, 28), fill=INK)
    og.save(PUBLIC / "og-image.png", optimize=True)
    print("wrote", ", ".join(p.name for p in sorted(PUBLIC.iterdir())))


if __name__ == "__main__":
    main()
