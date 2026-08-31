"""
Dawid-Skene label model: learn how much to trust each f1 signal, WITHOUT
ground-truth labels.

WHY THIS EXISTS -- THE ONE THING max() STRUCTURALLY CANNOT DO
    heuristic_fabrication.apply_heuristic_fabrication combines its five
    signals as max(available sub-scores). That rule is documented, honest,
    and explainable -- and it has a shape problem no amount of tuning
    fixes: max() can only ever ADD suspicion. A signal that ran, applied
    cleanly, and found nothing contributes exactly as much as a signal
    that never applied at all: nothing. There is no channel through which
    evidence OF GENUINENESS can reach the score.

    That asymmetry is why f1 "UNDER-counts overall" (that module's own
    words) in one direction while having no way to be confident in the
    other. A unit that five signals all examined and all cleared is
    materially better evidenced than a unit no signal could evaluate, and
    max() scores them identically at None.

    Dawid-Skene fixes this by modelling each signal as a NOISY JUDGE with
    its own error rates, then asking: given what these five judges said
    about this unit, and given how reliable each judge has proven to be,
    what is the probability the unit is fabricated? A clean vote from a
    judge with a low false-negative rate is real evidence. A firing from a
    judge that fires on everything is not.

WHY DAWID-SKENE SPECIFICALLY, AND NOT A SUPERVISED MODEL
    Because it needs no labels. That is not a convenience, it is the
    entire constraint this project operates under: fake_detect.py's
    supervised classifier is disabled precisely because the labels
    available (Ott et al. hotel-review deception) do not describe this
    corpus, and the in-domain labels needed to retrain it do not exist.

    Dawid & Skene (1979) solved the structurally identical problem for
    medical diagnosis -- several imperfect observers, no gold standard,
    recover both the latent truth AND each observer's reliability by EM.
    Snorkel's data programming (Ratner et al., 2016) is the modern
    labelling-function form of the same idea. Either way the input is
    exactly what this project already has: several noisy opinions per
    item, and nothing to check them against.

THREE-WAY VOTES, NOT BINARY -- AND WHY THE DISTINCTION IS LOAD-BEARING
    Each signal votes one of:
        VOTE_FIRED   (1) -- applied, and found something suspicious
        VOTE_CLEAN   (0) -- applied, and found nothing
        ABSTAIN   (None) -- could not apply to this unit at all

    ABSTAIN is not the same as VOTE_CLEAN and collapsing them would be a
    real modelling error. "This Reddit unit has no star rating, so the
    rating/sentiment mismatch signal cannot run" carries no information
    about the unit. "This Amazon unit has a rating and a sentiment label,
    they were compared, and they agree" carries real information. The
    likelihood below simply skips abstentions, which is the standard
    Dawid-Skene treatment of missing observations.

    This is also why the vote extraction lives in heuristic_fabrication.py
    rather than here: deciding whether a signal APPLIED is a fact about
    that signal's own preconditions, and belongs next to the signal.

LABEL SWITCHING, AND HOW IT IS PINNED
    EM on a latent class model has no inherent notion of which class is
    "fabricated" -- the likelihood is identical if both class labels swap.
    Left unpinned, the same corpus could produce inverted probabilities
    run to run, which would silently invert f1.

    Pinned by INITIALISATION, not by a post-hoc correction: the E-step is
    seeded from the observed fire rate per unit, so class 1 starts as
    "the class the signals fire on" and EM refines rather than relabels
    it. `_assert_class_orientation` re-checks the result and raises if
    convergence somehow crossed over, rather than returning a plausible-
    looking inverted score.

RUN IT
    python -m src.intelligence.label_model --self-test
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

# A signal's three possible votes. ABSTAIN is None so a signal that
# already returns None for "does not apply" needs no translation.
VOTE_CLEAN = 0
VOTE_FIRED = 1
ABSTAIN = None

N_CLASSES = 2          # 0 = genuine, 1 = fabricated
# EM here converges LINEARLY and the tail is long: measured on the 4000-unit
# synthetic set, the likelihood is visually flat by iteration 70 while the
# posteriors are still moving in the third decimal place. Budget accordingly
# -- 1e-10 needs ~233 iterations, so 500 leaves real headroom rather than
# silently returning a half-converged model.
MAX_ITER = 500

# RELATIVE, not absolute. The log-likelihood is a sum over every unit, so its
# magnitude scales with corpus size (~-7e3 for 4000 units) and a fixed
# absolute threshold silently gets stricter the more data you have.
#
# 1e-10 is NOT arbitrary precision-chasing. Measured posterior drift against a
# tol=1e-14 reference on that same synthetic set:
#     1e-8  -> 2.5e-2     1e-9  -> 6e-5     1e-10 -> 6e-6
# A 2.5e-2 drift is disqualifying HERE specifically, because these posteriors
# feed hard cutoffs -- TAU_RET at 0.30 and TAU_FAB at 0.50 (constants.py) --
# so a unit sitting near a threshold could flip its retrievability purely on
# where EM was stopped. 1e-6-scale drift cannot do that.
TOL = 1e-10

# Laplace-style pseudocounts. Without them a signal that never fires on
# the corpus gets an estimated 0.0 probability of firing, which makes the
# log-likelihood -inf the first time it DOES fire on new data -- a real
# failure mode on a corpus this size, where several signals are rare by
# construction (see heuristic_fabrication's own notes on how narrow
# signals (c) and (e) deliberately are).
PRIOR_STRENGTH = 1.0       # on the class prior
CONFUSION_STRENGTH = 1.0   # on each confusion matrix cell


def _logsumexp(a: np.ndarray, axis: int) -> np.ndarray:
    """Implemented rather than imported: scipy is not a declared
    dependency of this project and one function does not justify making
    it one."""
    amax = np.max(a, axis=axis, keepdims=True)
    amax = np.where(np.isfinite(amax), amax, 0.0)
    return np.squeeze(amax, axis=axis) + np.log(
        np.sum(np.exp(a - amax), axis=axis))


def _seed_posteriors(votes: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Initial P(class | unit), from the raw fire rate among signals that did
    not abstain. This is what pins class 1 to "fabricated" -- see the
    module docstring on label switching.

    A unit every signal abstained on starts at the uninformative 0.5/0.5
    and is carried entirely by the class prior, which is correct: nothing
    was observed about it.
    """
    n_items = votes.shape[0]
    mu = np.full((n_items, N_CLASSES), 0.5)
    n_voted = mask.sum(axis=1)
    voted = n_voted > 0
    fire_rate = np.zeros(n_items)
    fire_rate[voted] = (
        np.where(mask, votes, 0).sum(axis=1)[voted] / n_voted[voted])
    # Pulled off the 0/1 extremes so the first M-step sees soft counts for
    # both classes rather than a degenerate hard assignment.
    mu[voted, 1] = 0.1 + 0.8 * fire_rate[voted]
    mu[voted, 0] = 1.0 - mu[voted, 1]
    return mu


def _assert_class_orientation(confusion: np.ndarray) -> None:
    """
    Class 1 must remain the one signals fire on. See the module docstring:
    an inverted result is not a smaller error than a crash, it is a worse
    one, because it looks like a working score.
    """
    fires_given_fab = confusion[:, 1, VOTE_FIRED].mean()
    fires_given_genuine = confusion[:, 0, VOTE_FIRED].mean()
    if fires_given_fab <= fires_given_genuine:
        raise RuntimeError(
            "Dawid-Skene converged with inverted classes: signals fire more "
            f"on class 0 ({fires_given_genuine:.3f}) than class 1 "
            f"({fires_given_fab:.3f}). Refusing to return an inverted "
            "fabrication probability.")


def fit(votes: Sequence[Sequence[Optional[int]]],
        max_iter: int = MAX_ITER, tol: float = TOL) -> dict:
    """
    Fit the label model by EM. `votes[i][m]` is signal m's vote on unit i,
    one of VOTE_CLEAN / VOTE_FIRED / ABSTAIN.

    `tol` is RELATIVE to the log-likelihood's own magnitude -- see TOL.

    Returns {"class_prior", "confusion", "posteriors", "n_iter",
    "log_likelihood", "converged"}. `confusion[m][j][k]` is the estimated
    P(signal m votes k | true class j), which is the interpretable output
    this whole exercise is for: it says, in numbers, how much each signal
    has earned the right to be believed.
    """
    raw = np.array([[np.nan if v is None else float(v) for v in row]
                    for row in votes], dtype=float)
    if raw.ndim != 2 or raw.size == 0:
        raise ValueError("votes must be a non-empty 2-D array of items x signals")
    mask = ~np.isnan(raw)                    # True where the signal voted
    obs = np.nan_to_num(raw, nan=0.0).astype(int)
    n_items, n_signals = raw.shape

    mu = _seed_posteriors(obs, mask)
    class_prior = np.full(N_CLASSES, 1.0 / N_CLASSES)
    confusion = np.full((n_signals, N_CLASSES, N_CLASSES), 0.5)
    prev_ll = -np.inf
    n_iter = 0
    converged = False

    for n_iter in range(1, max_iter + 1):
        # ---- M-step (the seeded mu makes an M-step-first loop valid, and
        # means the very first E-step already has meaningful parameters).
        counts = mu.sum(axis=0)
        class_prior = ((counts + PRIOR_STRENGTH)
                       / (n_items + N_CLASSES * PRIOR_STRENGTH))
        for m in range(n_signals):
            voted = mask[:, m]
            denom = mu[voted].sum(axis=0) + N_CLASSES * CONFUSION_STRENGTH
            for k in (VOTE_CLEAN, VOTE_FIRED):
                sel = voted & (obs[:, m] == k)
                confusion[m, :, k] = (mu[sel].sum(axis=0) + CONFUSION_STRENGTH) / denom

        # ---- E-step
        log_p = np.tile(np.log(class_prior), (n_items, 1))
        for m in range(n_signals):
            voted = mask[:, m]
            if not voted.any():
                continue
            k = obs[voted, m]
            # confusion[m][:, k], NOT confusion[m, :, k] -- when an advanced
            # index is separated from another by a slice, numpy moves the
            # advanced axis to the front, giving (n_voted, 2) instead of the
            # (2, n_voted) this transpose expects.
            log_p[voted] += np.log(confusion[m][:, k]).T
        ll = float(_logsumexp(log_p, axis=1).sum())
        mu = np.exp(log_p - _logsumexp(log_p, axis=1)[:, None])

        if abs(ll - prev_ll) < tol * max(1.0, abs(ll)):
            converged = True
            prev_ll = ll
            break
        prev_ll = ll

    _assert_class_orientation(confusion)
    return {"class_prior": class_prior, "confusion": confusion,
            "posteriors": mu[:, 1], "n_iter": n_iter,
            "log_likelihood": prev_ll, "converged": converged}


def predict_proba(votes: Sequence[Sequence[Optional[int]]],
                  class_prior: np.ndarray, confusion: np.ndarray) -> np.ndarray:
    """
    P(fabricated | votes) for new units under an already-fitted model --
    the same E-step as `fit`, with the parameters held fixed. Kept
    separate so a model fitted on the whole corpus can score one product's
    units without refitting (and without one product's units influencing
    the reliability estimates used to judge them).
    """
    raw = np.array([[np.nan if v is None else float(v) for v in row]
                    for row in votes], dtype=float)
    mask = ~np.isnan(raw)
    obs = np.nan_to_num(raw, nan=0.0).astype(int)
    log_p = np.tile(np.log(class_prior), (raw.shape[0], 1))
    for m in range(raw.shape[1]):
        voted = mask[:, m]
        if not voted.any():
            continue
        k = obs[voted, m]
        log_p[voted] += np.log(confusion[m][:, k]).T   # see fit() on the indexing
    return np.exp(log_p - _logsumexp(log_p, axis=1)[:, None])[:, 1]


# ------------------------------------------------------------------ self-test

def _self_test() -> None:
    """
    Synthetic, known-answer check -- the only place in this project where
    f1's combiner can be measured against real ground truth, because here
    the ground truth is constructed rather than assumed (the human
    annotation sheet carries text and a label only, so four of the five
    live signals cannot be scored against it; see
    heuristic_fabrication._validate's own docstring).

    Five synthetic signals deliberately modelled on the real ones' known
    behaviour: one near-perfect but rare (duplicate clustering), one
    decent, one trigger-happy with a high false-positive rate (the
    templated-language trap fake_detect.py documents), one weak, one that
    abstains most of the time.

    The claim under test is NOT "Dawid-Skene is more accurate", which any
    combiner can be made to look good at on friendly synthetic data. It is
    the specific structural claim in the module docstring: that max()
    cannot use a clean vote as evidence, and therefore cannot separate
    "every signal checked this and cleared it" from "no signal could
    check it" -- while the label model can.
    """
    rng = np.random.default_rng(20260827)
    n = 4000
    true = (rng.random(n) < 0.25).astype(int)

    # (P(fire | genuine), P(fire | fabricated), P(abstain))
    specs = [
        (0.01, 0.55, 0.55),   # rare, near-perfect  -- duplicate clusters
        (0.10, 0.70, 0.20),   # decent              -- rating/sentiment
        (0.45, 0.80, 0.10),   # trigger-happy       -- templated language
        (0.25, 0.45, 0.30),   # weak                -- timing burst
        (0.05, 0.60, 0.75),   # rare, mostly absent -- new account
    ]
    votes = []
    for i in range(n):
        row = []
        for p_fp, p_tp, p_abstain in specs:
            if rng.random() < p_abstain:
                row.append(ABSTAIN)
            else:
                p = p_tp if true[i] else p_fp
                row.append(VOTE_FIRED if rng.random() < p else VOTE_CLEAN)
        votes.append(row)

    out = fit(votes)
    ds = out["posteriors"]
    # max() as this project actually applies it: a unit any signal fired on
    # is suspicious; a unit no signal fired on scores nothing at all.
    mx = np.array([1.0 if any(v == VOTE_FIRED for v in row) else 0.0
                   for row in votes])

    ok = True

    def check(name, condition, detail=""):
        nonlocal ok
        if not condition:
            ok = False
        print(f"  {'OK' if condition else 'FAIL'}: {name}{detail}")

    check("EM converged", out["converged"], f" (iter {out['n_iter']})")

    # Ranking quality, since these are probabilities not hard labels.
    def auc(score):
        order = np.argsort(score)
        ranks = np.empty(n, dtype=float)
        ranks[order] = np.arange(1, n + 1)
        n_pos, n_neg = true.sum(), n - true.sum()
        return (ranks[true == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)

    ds_auc, mx_auc = auc(ds), auc(mx)
    check("label model ranks fabricated units above genuine ones",
          ds_auc > 0.75, f" (AUC {ds_auc:.3f})")
    check("label model beats max() at ranking",
          ds_auc > mx_auc + 0.05, f" (DS {ds_auc:.3f} vs max {mx_auc:.3f})")

    # THE STRUCTURAL CLAIM. Units no signal fired on, split by whether the
    # signals actually looked. max() scores both 0.0 and cannot tell them
    # apart; the label model must.
    all_clear = np.array([
        all(v == VOTE_CLEAN for v in row) and len(row) > 0 for row in votes])
    all_abstain = np.array([all(v is ABSTAIN for v in row) for row in votes])
    check("some units were fully examined and cleared", all_clear.sum() > 20,
          f" (n={int(all_clear.sum())})")
    if all_clear.sum() > 20 and all_abstain.sum() > 5:
        check("fully-cleared units score LOWER than never-examined ones "
              "(max() rates both identically at 0)",
              ds[all_clear].mean() < ds[all_abstain].mean(),
              f" ({ds[all_clear].mean():.3f} vs {ds[all_abstain].mean():.3f})")

    # Recovering each signal's reliability without ever seeing a label is
    # the interpretable payoff -- the paper's actual claim.
    est = out["confusion"][:, 1, VOTE_FIRED] / (
        out["confusion"][:, 1, VOTE_FIRED] + out["confusion"][:, 0, VOTE_FIRED])
    truth = np.array([p_tp / (p_tp + p_fp) for p_fp, p_tp, _ in specs])
    check("recovers the RANKING of signal reliability without labels",
          bool(np.all(np.argsort(est) == np.argsort(truth))),
          f" (est {np.round(est, 2).tolist()})")

    print("\nSELF-TEST", "PASSED" if ok else "FAILED")
    if not ok:
        raise SystemExit(1)


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        _self_test()
        return 0
    print("Pass --self-test.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
