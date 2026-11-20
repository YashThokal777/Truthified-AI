"""
Applies two factual corrections to the workflow diagram (Fig. 1), in place on
the raster, because the source image is AI-generated art with no editable
project source to regenerate from.

WHAT IS CHANGED, AND WHY -- both were flagged in the 2026-09-06 paper audit as
figure claims the system does not support:

1. "Fake Review Detection" -> "Fabrication Detection". The supervised
   fake-review classifier is PERMANENTLY DISABLED (docs/methodology.md 3.1:
   0.508 cross-domain ROC-AUC, CI containing chance). What ships is five
   label-free suspicion heuristics. The system never claims a review IS fake,
   so the figure must not either.

2. "Recommendations" (purple star + label) REMOVED from Output. There is no
   recommendation engine, deliberately: OBJECTIVES.md O5 and ABSTRACT.md both
   state the system has no product catalogue to rank against, so the feature
   was replaced by session-local comparison. A figure advertising it invites a
   reviewer to ask for a component that does not exist.

Geometry below is measured from the image, not guessed -- see the audit run
that produced these bounds (text-line band scan + non-white bbox scan).
Re-running this script on an already-fixed image is harmless (it repaints the
same regions with the same content).
"""
from PIL import Image, ImageDraw, ImageFont

SRC = "paper/figures/fig_workflow.png"

# Measured from the source raster.
BG = (254, 254, 254)          # page background around both edit regions
INK = (16, 20, 40)            # modal stroke colour of the list text
FONT = r"C:\Windows\Fonts\segoeui.ttf"
FONT_SIZE = 21                # cap height 15px, matching the neighbouring lines

# "Fake Review Detection": cap band y543-557, x763-961, centred x=862.
OLD_LINE_BOX = (750, 536, 978, 563)
LINE_CENTRE_X = 862
LINE_BASELINE_Y = 558

# Star icon y611-656 x1720-1769; "Recommendations" y667-687 x1659-1839.
# The Dashboard / RAG Assistant labels end at y=565, so the top edge stays at
# 600 to leave them untouched.
RECO_BOX = (1645, 600, 1858, 700)


def main() -> None:
    im = Image.open(SRC).convert("RGB")
    d = ImageDraw.Draw(im)

    d.rectangle(OLD_LINE_BOX, fill=BG)
    font = ImageFont.truetype(FONT, FONT_SIZE)
    d.text((LINE_CENTRE_X, LINE_BASELINE_Y), "Fabrication Detection",
           font=font, fill=INK, anchor="ms")

    d.rectangle(RECO_BOX, fill=BG)

    im.save(SRC)
    print(f"rewrote {SRC}  {im.size[0]}x{im.size[1]}")


if __name__ == "__main__":
    main()
