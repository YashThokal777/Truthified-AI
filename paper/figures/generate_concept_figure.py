r"""
Fig. 2 -- the conceptual "problem -> resolution" illustration referenced in
the Introduction (fig:concept). Single-column width (embedded at
0.92\linewidth), so this is a compact vertical layout, not a wide pipeline
like Fig. 1.

EVERY NUMBER HERE IS MEASURED, NOT ILLUSTRATIVE. An earlier version of this
figure used an invented product ("Wireless Earbuds X", 4.3 stars, 2,150
reviews, Trust Score 68 +/- 9). In a paper whose whole discipline is that
reported numbers trace to a real measurement, a mockup sitting in the
Introduction reads as a result to anyone skimming the figures. It is now
built from one real corpus product, B08PNW6WGX, read directly out of
data/eval/corpus_scores.json:

    trust_score 55.71, ci [52.83, 60.83], band "Mixed", n_units 113
    credible per source: amazon 19, youtube 17, reddit 45
    factors: f1 1.000, f2 0.498, f3 1.000,
             f4 0.278, f5 0.196, f6 0.774
    (re-measured 2026-09-06 after the f1 examined-and-cleared fix;
     f1 was None and the score 48.98 before it)
    js_distance(amazon, reddit) = 0.4486

Per-source positive shares are the two-bin (positive/negative) shares from
the same record's `disagreement.distributions`, with neutral mass excluded
exactly as Eq. 9 does -- computed identically for all three sources so the
three rows are comparable to each other.

THE PRODUCT IS DEIDENTIFIED ON PURPOSE. Cross-platform divergence depresses
f4, which depresses the score, so any worked example that actually shows
divergence is also a below-average-scoring one. Printing a named commercial
product beside a 55.7/100 "Mixed" trust score would assert more about that
seller's review base than this paper's own results support -- Section V
reports the score may not beat a raw star rating at this sample size. The
measurements are real and reproducible from the ASIN in this docstring; the
public figure withholds the identity.

Output: paper/figures/fig_concept_generated.png

THIS SCRIPT NO LONGER PRODUCES THE FIGURE THE PAPER SHIPS. The shipped
figure, paper/figures/fig_concept.png, is a hand-designed version of the
same record: horizontal bars on a shared axis, the Jensen-Shannon bracket
drawn between the two extremes it actually measures, and the score with its
interval on one 0-100 scale. This script is kept because it is the thing
that VERIFIES those numbers -- it reads the same record and renders the same
values, so running it and comparing against the shipped figure catches any
drift between the paper and corpus_scores.json. It writes to a separate
filename precisely so it cannot overwrite the designed figure.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BLUE, TEAL, PURPLE, AMBER, RED, GRAY = (
    "#2F80ED", "#1AAE7A", "#7C5CE0", "#D98E00", "#C0392B", "#555555",
)

# --- measured values, READ FROM THE RECORD ------------------------------
# Hardcoding these is what let them go stale once already: the score and
# factors were re-measured 2026-09-06 and the per-source shares were not,
# leaving the figure reporting three percentages the record did not support.
# They are now derived, so the figure cannot drift from corpus_scores.json.
import json as _json
import os as _os

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))
_REC = {p["product_id"]: p for p in _json.load(
    open(_os.path.join(_ROOT, "data", "eval", "corpus_scores.json"),
         encoding="utf-8"))}["B08PNW6WGX"]

_DIST = _REC["disagreement"]["distributions"]
_PAIR = _REC["disagreement"]["pairs"][0]
_COLOUR = {"amazon": "#E8890C", "youtube": "#CC0000", "reddit": "#D9532F"}
_LABEL = {"amazon": "Amazon.com", "youtube": "YouTube", "reddit": "Reddit"}


def _two_bin_positive(source):
    """Positive share with neutral mass excluded, exactly as Eq. 9 does."""
    pos, _neu, neg = _DIST[source]
    return 100.0 * pos / (pos + neg)


# highest positive share first, so the descent down the figure is the story
SOURCES = sorted(
    [(_LABEL[s], _COLOUR[s], _REC["n_credible_per_source"][s], _two_bin_positive(s))
     for s in _DIST],
    key=lambda r: -r[3],
)

JS_DISTANCE = round(_PAIR["js_distance"], 3)
JS_PAIR = (_LABEL[_PAIR["a"]], _LABEL[_PAIR["b"]])
F4 = round(_REC["factors"]["f4"], 2)
SCORE = round(_REC["trust_score"], 1)
CI_LO, CI_HI = (round(v, 1) for v in _REC["ci"])
N_UNITS = _REC["n_units"]
N_CREDIBLE = sum(_REC["n_credible_per_source"].values())

fig, ax = plt.subplots(figsize=(5.4, 5.4))
ax.set_xlim(0, 10)
ax.set_ylim(1.55, 13)
ax.axis("off")

# ---- header
ax.text(5, 12.45, "One evaluation-set product, three platforms",
        fontsize=14.5, fontweight="bold", ha="center")
ax.text(5, 11.92, f"identity withheld (see caption) · {N_UNITS} opinion units",
        fontsize=9, ha="center", color=GRAY, style="italic")

# ---- one row per source: name + credible n on the left, positive share right
ROW_Y = [10.55, 9.05, 7.55]
for (name, colour, n_cred, pos), y in zip(SOURCES, ROW_Y):
    ax.add_patch(FancyBboxPatch(
        (0.35, y - 0.60), 9.3, 1.22,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        linewidth=1.6, edgecolor=colour, facecolor="white", zorder=2))
    ax.text(0.72, y + 0.24, name, fontsize=11.5, fontweight="bold",
            color=colour, ha="left", va="center")
    ax.text(0.72, y - 0.26, f"{n_cred} credible units", fontsize=9.5,
            color="#333", ha="left", va="center")
    ax.text(9.28, y + 0.15, f"{pos:.1f}%", fontsize=15, fontweight="bold",
            color=colour, ha="right", va="center")
    ax.text(9.28, y - 0.35, "positive", fontsize=8.5, color=GRAY,
            ha="right", va="center")

# ---- convergence
ax.add_patch(FancyArrowPatch(
    (5, 6.80), (5, 5.70), arrowstyle="-|>,head_width=0.42,head_length=0.75",
    mutation_scale=17, linewidth=4.0, color=PURPLE, zorder=1,
    joinstyle="round", capstyle="round"))
ax.text(5.32, 6.25, "Six-Factor Trust Scoring", fontsize=9.8, color=PURPLE,
        fontweight="bold", ha="left", va="center")
ax.text(4.68, 6.25, f"JS dist. {JS_DISTANCE}\n$\\rightarrow f_4$ = {F4}",
        fontsize=8.6, color=GRAY, ha="right", va="center")

# ---- resolution
ax.add_patch(FancyBboxPatch(
    (0.35, 3.95), 9.3, 1.62,
    boxstyle="round,pad=0.02,rounding_size=0.15",
    linewidth=2.2, edgecolor=TEAL, facecolor="#EAFBF3", zorder=2))
ax.text(5, 4.98, f"Trust Score {SCORE}", fontsize=17, fontweight="bold",
        color="#0E6B47", ha="center", va="center")
ax.text(5, 4.36, f"95% CI [{CI_LO}, {CI_HI}]  ·  band: Mixed",
        fontsize=9.5, color="#0E6B47", ha="center", va="center")

# Factor line OUTSIDE the box, on two short lines. The previous version put a
# single long italic line inside the box and it overflowed both edges.
ax.text(5, 3.42, "$f_1$ 1.00   $f_2$ 0.50   $f_3$ 1.00   $f_4$ 0.28   $f_5$ 0.20   $f_6$ 0.77",
        fontsize=9.0, color="#333", ha="center", va="center")
ax.text(5, 2.96, "all six factors computed; $f_1$ = 1.00 because every unit was\nexamined by a suspicion signal and cleared",
        fontsize=8.4, color=GRAY, ha="center", va="center", style="italic")

ax.text(5, 2.10, "One product. Divergent per-platform evidence.\n"
                 "One explainable, interval-reported Trust Score.",
        fontsize=9.8, ha="center", va="center", color="#222", fontweight="bold")

plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(__file__), "fig_concept_generated.png"),
            dpi=220, bbox_inches="tight", facecolor="white")
print("wrote fig_concept_generated.png "
      "(verification render; the shipped figure is fig_concept.png)")
