"""
Generates every data figure used in the IEEE paper (paper/truthified_ai_paper.tex)
directly from the numbers reported in docs/methodology.md (E5, E6, E15, E16, §3.1,
§3.8) and today's live cache counts. No numbers are invented here; each function
docstring names the methodology.md section it reproduces.

Run: .venv/Scripts/python.exe paper/figures/generate_figures.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 9,
    "font.family": "serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

OUT = "paper/figures"

# Last verified live snapshot, used ONLY when Postgres is unreachable. Kept so
# the figure can still be built offline, never so a stale number can pass
# silently -- _live_unit_counts() prints a warning whenever it falls back here.
_FALLBACK_LIVE_COUNTS = [85, 571, 523, 37]
_FALLBACK_ASOF = "2026-09-06"


def _live_unit_counts():
    """
    (counts, as-of-string) for [Amazon.in, Reddit, YouTube comments, YouTube
    transcripts]. The first three are real
    `SELECT source, COUNT(*) FROM opinion_units GROUP BY source` rows; the
    fourth is the transcript fetch cache's usable-row count, which is NOT an
    opinion_units row (see fig_corpus_composition's docstring).
    """
    import datetime
    import os
    import sys

    # This script lives in paper/figures/, so Python puts THAT on sys.path, not
    # the project root -- without this, `import src.db` fails even when run
    # from the root and the figure silently falls back to the snapshot.
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if root not in sys.path:
        sys.path.insert(0, root)

    try:
        from sqlalchemy import func

        from src.db.models import OpinionUnitRecord, SessionLocal

        session = SessionLocal()
        try:
            rows = dict(
                session.query(OpinionUnitRecord.source, func.count(OpinionUnitRecord.id))
                .group_by(OpinionUnitRecord.source)
                .all()
            )
        finally:
            session.close()
        live = [rows.get("amazon", 0), rows.get("reddit", 0), rows.get("youtube", 0)]
    except Exception as exc:  # noqa: BLE001 -- any DB failure, see docstring
        print(f"  WARNING: live count query failed ({exc.__class__.__name__}); "
              f"falling back to the {_FALLBACK_ASOF} snapshot {_FALLBACK_LIVE_COUNTS}. "
              f"Fig. 1 may be stale.")
        return _FALLBACK_LIVE_COUNTS, _FALLBACK_ASOF

    path = "data/youtube_transcript_cache.jsonl"
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            transcripts = sum(1 for line in fh if line.strip())
    else:
        transcripts = _FALLBACK_LIVE_COUNTS[3]
    return live + [transcripts], datetime.date.today().isoformat()


def fig_corpus_composition():
    """
    LIVE production path only (methodology.md §2.1) -- fetched fresh the
    first time a specific product is viewed through the deployed
    CLI/API/dashboard, then persisted to Postgres (opinion_units) so later
    views are a fast read. Counts are actual
    `SELECT source, COUNT(*) FROM opinion_units GROUP BY source` rows,
    queried 2026-09-04 -- i.e. units that have actually been served to a
    live assessment, not a raw fetch-response cache size.

    Deliberately excludes the separate, static historical research corpus
    (Amazon.com/Flipkart/YouTube, 330 products, 66,689 units) that backs
    the offline validation in Sections V-VI -- that corpus is never
    re-fetched per query and reporting it alongside this live count in one
    chart previously invited exactly the "is this all live?" confusion this
    figure now avoids by only showing the live path. The historical corpus
    numbers are stated in text (Section III-A, Conclusion) instead.

    YouTube transcripts have no rows in opinion_units yet (transcript
    scoring is not wired into the live path as of this writing, methodology.md
    §2.2a); its bar instead shows data/youtube_transcript_cache.jsonl's
    usable transcript units (71 of 452 known videos fetched, 37 usable, before
    a fetch attempt was stopped by an IP block and not forced through)
    awaiting that integration, labelled accordingly so it is not mistaken for
    a served assessment.

    COUNTS ARE QUERIED LIVE, not hardcoded. An earlier version pinned them to
    a "queried 2026-09-04" snapshot and silently went stale as the live path
    kept serving assessments (YouTube drifted 468 -> 523 before this was
    caught). If Postgres is unreachable the last verified snapshot is used and
    a loud warning is printed, so a figure built without a database is never
    mistaken for a current one.
    """
    counts, asof = _live_unit_counts()
    labels = ["Amazon", "Reddit", "YouTube\n(comments)", "YouTube\ntranscripts*"]
    colors = ["#C44E52", "#C44E52", "#C44E52", "#B0B0B0"]

    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    bars = ax.bar(labels, counts, color=colors)
    ax.set_ylabel("Opinion units served")
    ax.set_ylim(0, max(counts) * 1.25)
    ax.set_title(f"Live production path: opinion units served\nto a real assessment (as of {asof})",
                 fontsize=10)
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(counts) * 0.02, f"{c:,}",
                 ha="center", va="bottom", fontsize=8)
    fig.text(0.5, -0.03,
              "*YouTube-transcript figure is a raw fetch cache awaiting live scoring, not yet a served opinion_units row -- see caption.",
              ha="center", fontsize=6.5, style="italic")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_corpus_composition.png", bbox_inches="tight")
    plt.close(fig)


def _ci_bar(ax, labels, rhos, los, his, highlight=None, xlabel="Spearman ρ"):
    y = np.arange(len(labels))
    rhos, los, his = np.array(rhos), np.array(los), np.array(his)
    xerr = np.vstack([rhos - los, his - rhos])
    colors = ["#4C72B0"] * len(labels)
    if highlight is not None:
        colors[highlight] = "#C44E52"
    ax.barh(y, rhos, xerr=xerr, color=colors, capsize=3, height=0.6,
            error_kw={"elinewidth": 1.2})
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel(xlabel)
    ax.invert_yaxis()


def fig_e6_baselines():
    """E6 naive-baseline comparison, methodology.md §6.2 table, n=58-60."""
    # Named, not id-labelled: the paper's baseline table uses these exact
    # strings, and "B5" had been reused for all three single-factor rows.
    labels = ["Evidence Sufficiency alone", "Review count",
              "Equal-weighted factors", "Temporal Consistency alone",
              "Trust Score (composite)", "Positive-sentiment share",
              "Average star rating", "Reviewer Credibility alone"]
    rhos = [0.713, 0.596, 0.532, 0.476, 0.419, 0.285, 0.169, -0.227]
    los = [0.558, 0.378, 0.324, 0.244, 0.188, 0.016, -0.149, -0.485]
    his = [0.832, 0.765, 0.692, 0.671, 0.606, 0.522, 0.478, 0.064]
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    _ci_bar(ax, labels, rhos, los, his, highlight=4)
    ax.set_title("Trust Score vs. naive baselines (95% CI), n=58–60")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_e6_baselines.png")
    plt.close(fig)


def fig_per_factor_validity():
    """Per-factor validity against human judgement, methodology.md §5.4."""
    labels = ["f6 Evidence Sufficiency (n=58)", "f5 Temporal Consistency (n=58)",
              "f3 Sponsorship Independence (n=20)", "f4 Cross-Platform Agreement (n=41)",
              "f2 Reviewer Credibility (n=58)", "f1 Authenticity (n=58)"]
    rhos = [0.713, 0.476, 0.142, 0.043, -0.227, -0.421]
    los = [0.558, 0.244, 0.000, -0.241, -0.485, -0.620]
    his = [0.832, 0.671, 0.391, 0.307, 0.064, -0.183]
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    _ci_bar(ax, labels, rhos, los, his, highlight=None)
    for i in (0, 1):
        ax.get_children()[i]
    ax.set_title("Per-factor validity vs. human judgement")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig3_per_factor_validity.png")
    plt.close(fig)


def fig_e15_e16_refit():
    """E15 grid-search and E16a ridge weight-refit results, §6.3-§6.4."""
    groups = ["E15: grid search\n(f1+f2+f4+f5+f6, n=58)", "E16a: ridge regression\n(f2+f5+f6, n=58)"]
    baseline = [0.4582, 0.5793]
    baseline_lo = [0.2384, 0.3875]
    baseline_hi = [0.6271, 0.7345]
    refit = [0.7622, 0.7259]
    refit_lo = [0.6346, 0.5813]
    refit_hi = [0.8524, 0.8290]
    x = np.arange(len(groups))
    w = 0.32
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    ax.bar(x - w / 2, baseline, w, yerr=[np.array(baseline) - baseline_lo, np.array(baseline_hi) - baseline], capsize=3, label="DEFAULT_WEIGHTS baseline", color="#4C72B0")
    ax.bar(x + w / 2, refit, w, yerr=[np.array(refit) - refit_lo, np.array(refit_hi) - refit], capsize=3, label="Out-of-fold refit", color="#C44E52")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel("Spearman ρ")
    # Explicit headroom + a pinned legend slot. loc="best" put the legend on
    # top of the E15 baseline bar; moving it outside the axes then put it
    # under the title. The tallest drawn element is E16a's upper error bar at
    # 0.830, so reserving everything above 1.0 keeps the legend clear of both.
    ax.set_ylim(0, 1.28)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", ncol=2)
    ax.set_title("Weight refit beats shipped weights, out-of-fold")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig4_e15_e16_refit.png", bbox_inches="tight")
    plt.close(fig)


def fig_tercile_discrimination():
    """E16b Mann-Whitney tercile separation, §6.4 (16b)."""
    groups = ["Bottom third\n(human rating 1.67–3.67)\nn=19", "Top third\n(human rating 5.00–6.33)\nn=19"]
    medians = [54.2, 69.8]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    bars = ax.bar(groups, medians, color=["#4C72B0", "#C44E52"], width=0.5)
    ax.set_ylabel("Median Trust Score")
    ax.set_ylim(0, 85)
    for b, m in zip(bars, medians):
        ax.text(b.get_x() + b.get_width() / 2, m + 1.5, f"{m}", ha="center", fontsize=9)
    ax.set_title("Top/bottom-third separation\n(Mann-Whitney U=318.0, p=0.0001)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig5_tercile_discrimination.png")
    plt.close(fig)


def fig_sentiment_fabrication():
    """Sentiment classifier and fabrication classifier, §1 item 3, §3.1."""
    labels = ["Sentiment accuracy\n(n=17,466)", "Fabrication AUC,\nin-domain (Ott, n=1,600)",
              "Fabrication AUC,\ncross-domain\n(human-replicated, n=100)"]
    values = [0.9402, 0.905, 0.508]
    colors = ["#55A868", "#4C72B0", "#C44E52"]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    bars = ax.bar(labels, values, color=colors)
    ax.axhline(0.5, color="black", linewidth=0.8, linestyle="--", label="chance (AUC/acc.=0.5)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=7)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)
    plt.setp(ax.get_xticklabels(), fontsize=7.5)
    ax.set_title("Sentiment vs. fabrication classifier\n(the latter disabled: CI contains chance)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig6_sentiment_fabrication.png")
    plt.close(fig)


def fig_absa_finetuning():
    """ABSA baseline vs. fine-tuned, benchmarked on SemEval-2014, §3.8."""
    labels = ["Overall\n(baseline)", "Overall\n(fine-tuned)",
              "Mixed-polarity\n(baseline)", "Mixed-polarity\n(fine-tuned)"]
    values = [0.7586, 0.7770, 0.5385, 0.6026]
    colors = ["#4C72B0", "#C44E52", "#4C72B0", "#C44E52"]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    bars = ax.bar(labels, values, color=colors)
    ax.set_ylabel("Accuracy (SemEval-2014 laptop clauses)")
    ax.set_ylim(0, 1.0)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.4f}", ha="center", fontsize=8)
    ax.set_title("ABSA fine-tuning (+6.4 pt mixed-polarity,\nsign test p=0.227 — shipped as opt-in)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig7_absa_finetuning.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_corpus_composition()
    fig_e6_baselines()
    fig_per_factor_validity()
    fig_e15_e16_refit()
    fig_tercile_discrimination()
    fig_sentiment_fabrication()
    fig_absa_finetuning()
    print("done")
