"""
Verifies every number quoted in docs/trust_score_spec.md.

Run:  python docs/verify_trust_math.py
Requires only numpy. Exits non-zero if any assertion fails.

This is a reference implementation of the Trust Score maths, kept deliberately
dependency-free and separate from src/ so it can be run and read on its own.
"""
import math
from collections import defaultdict

import numpy as np

# ---------------------------------------------------------------- constants
SEED = 20260726
LAMBDA = {"amazon": 0.500, "youtube": 0.563, "reddit": 1.000}
TAU_FAB, TAU_RET, TAU_PROMO = 0.50, 0.30, 0.50
N_MIN, N_SRC = 20, 10
D0, KAPPA, K_SHRINK = 0.35, 50.0, 5
W_FLOOR, W_CEIL, W6_FIXED = 0.10, 0.25, 0.12
B_BOOT, SIGMA_CAL, CI_MAX = 2000, 0.68, 25.0   # SIGMA_CAL fitted E10

FACTORS = ["f1 Authenticity", "f2 Reviewer credibility", "f3 Sponsorship independence",
           "f4 Cross-platform agreement", "f5 Temporal consistency", "f6 Evidence sufficiency"]

failures = []


def check(label, got, want, tol=5e-3):
    ok = abs(got - want) <= tol
    print(f"  {'OK ' if ok else 'FAIL'}  {label:52s} got {got:8.4f}  want {want:8.4f}")
    if not ok:
        failures.append(label)


# ---------------------------------------------------------------- primitives
def entropy(p, base=2.0):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(base))


def jsd(P, Q):
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    M = 0.5 * (P + Q)
    return entropy(M) - 0.5 * (entropy(P) + entropy(Q))


def js_distance(P, Q):
    return math.sqrt(max(0.0, jsd(P, Q)))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def shrink(c_raw, n_signals, k=K_SHRINK, prior=0.5):
    return (n_signals * c_raw + k * prior) / (n_signals + k)


def kish_neff(w):
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / (w ** 2).sum())


def burstiness(times_days):
    """Finite-size corrected burstiness, Kim & Jo 2016. None if < 4 gaps."""
    t = np.sort(np.asarray(times_days, float))
    gaps = np.diff(t)
    n = len(gaps)
    if n < 4:
        return None
    mu, sd = gaps.mean(), gaps.std(ddof=1)
    if mu == 0:
        return 1.0
    r = sd / mu
    num = math.sqrt(n + 1) * r - math.sqrt(n - 1)
    den = (math.sqrt(n + 1) - 2) * r + math.sqrt(n - 1)
    return num / den


def _busiest(times_days, window):
    t = np.sort(np.asarray(times_days, float))
    return max(int(((t >= s) & (t < s + window)).sum()) for s in t)


def spike_ratio(times_days, window=7.0):
    """
    SUPERSEDED 2026-08-02 (E7). Kept because the spec records what it did.

    Divides an observed MAXIMUM window count by the MEAN expected count, and a
    maximum over overlapping windows exceeds a mean by construction -- so this
    reads ~7.7 for a random stream on a scale where 1.0 means "nothing unusual".
    """
    t = np.sort(np.asarray(times_days, float))
    N, T = len(t), t[-1] - t[0]
    if T <= window:
        return None
    return _busiest(t, window) / (N * window / T)


def spike_excess(times_days, window=7.0, n_sim=200, seed=SEED):
    """
    The statistic f5 actually uses: busiest window against the EXPECTED busiest
    window under uniform arrival, so a maximum is compared with a maximum.

    Reimplemented here rather than imported, like everything else in this file --
    the point of an independent check is that it is independent.
    """
    t = np.sort(np.asarray(times_days, float))
    N, T = len(t), t[-1] - t[0]
    if T <= window:
        return None
    rng = np.random.default_rng(seed)
    expected = float(np.mean([_busiest(rng.uniform(0.0, T, N), window)
                              for _ in range(n_sim)]))
    return None if expected <= 0 else _busiest(t, window) / expected


# ---------------------------------------------------------------- factors
def f1_authenticity(units):
    """Computed over ALL units, not the credible subset."""
    lam = np.array([LAMBDA[u["source"]] for u in units])
    phi = np.array([u["phi"] for u in units])
    return 1.0 - float((lam * phi).sum() / lam.sum())


def f4_agreement(dists):
    """dists: {source: (p_pos, p_neu, p_neg)} for sources with >= N_SRC units."""
    keys = sorted(dists)
    if len(keys) < 2:
        return None
    ds = [js_distance(dists[a], dists[b])
          for i, a in enumerate(keys) for b in keys[i + 1:]]
    return math.exp(-float(np.mean(ds)) / D0)


def f5_temporal(times_days):
    B = burstiness(times_days)
    if B is None:
        return None
    ex = spike_excess(times_days)
    s = 0.0 if ex is None else min(1.0, max(0.0, (ex - 1) / 3))
    return 1.0 - min(1.0, max(0.0, 0.6 * max(0.0, B) + 0.4 * s))


def f6_evidence(omega_credible):
    return 1.0 - math.exp(-kish_neff(omega_credible) / KAPPA)


def factor_weights(X, w6=W6_FIXED, floor=W_FLOOR, ceil=W_CEIL):
    """Entropy weighting over f1..f5 only; w6 fixed; all bounded to [floor, ceil]."""
    Xc = X[:, :5]
    Q = Xc / Xc.sum(axis=0, keepdims=True)
    E = -(Q * np.log(Q)).sum(axis=0) / math.log(Xc.shape[0])
    w = (1 - E) / (1 - E).sum()
    budget = 1 - w6
    lo, hi = floor / budget, ceil / budget
    for _ in range(200):
        w = np.clip(w, lo, hi)
        w = w / w.sum()
    return np.concatenate([w * budget, [w6]])


def compute(units, W, f4, f5, phi=None, sig=None):
    lam = np.array([LAMBDA[u["source"]] for u in units])
    phi = np.array([u["phi"] for u in units]) if phi is None else phi
    sig = np.array([u["sigma"] for u in units]) if sig is None else sig
    c = np.array([u["c"] for u in units])

    f1 = 1.0 - float((lam * phi).sum() / lam.sum())
    keep = (phi <= TAU_FAB) & (sig <= TAU_PROMO)
    if keep.sum() == 0:
        return None
    om = lam * (1 - phi)
    f2 = float((om[keep] * c[keep]).sum() / om[keep].sum())
    f3 = 1.0 - float((om[keep] * sig[keep]).sum() / om[keep].sum())
    f6 = f6_evidence(om[keep])
    f = np.array([f1, f2, f3, f4, f5, f6])
    avail = ~np.isnan(f)
    return {"ts": 100.0 * weighted_score(f, avail, W),
            "factors": f, "n_credible": int(keep.sum()), "n_eff": kish_neff(om[keep])}


def weighted_score(f, avail, W):
    """
    Score over the available factors, with w6 HELD at its rubric value.

    Renormalising w6 proportionally with the derived weights would treat it as
    though it had been derived too. It is fixed at 0.12 precisely because
    entropy weighting gives f6 44% and the score then mostly measures how many
    reviews exist -- so letting its share grow as other factors drop out
    reinstates that trap. With f4 absent it reached 19.1%; with f1 and f4 both
    absent, 23.7%.
    """
    idx6 = 5
    others = [i for i in range(len(f)) if avail[i] and i != idx6]
    if not others:
        return float(f[idx6]) if avail[idx6] else 0.0
    w6 = W6_FIXED if avail[idx6] else 0.0
    tot = sum(W[i] for i in others)
    body = sum(W[i] / tot * float(f[i]) for i in others) if tot > 0 else \
        sum(float(f[i]) for i in others) / len(others)
    return (1.0 - w6) * body + (w6 * float(f[idx6]) if avail[idx6] else 0.0)


def bootstrap_ci(units, W, f4, f5, B=B_BOOT, sigma_cal=SIGMA_CAL, seed=SEED):
    """Two-level: stratified unit resampling + ONE shared logit offset per iteration."""
    rng = np.random.default_rng(seed)
    strata = defaultdict(list)
    for i, u in enumerate(units):
        strata[u["source"]].append(i)
    strata = {k: np.array(v) for k, v in strata.items()}

    phi0 = np.array([u["phi"] for u in units])      # computed ONCE, never redrawn
    sig0 = np.array([u["sigma"] for u in units])

    out = []
    for _ in range(B):
        idx = np.concatenate([rng.choice(v, len(v), replace=True) for v in strata.values()])
        delta = rng.normal(0, sigma_cal)            # ONE shared offset
        res = compute([units[i] for i in idx], W, f4, f5,
                      sigmoid(logit(phi0[idx]) + delta),
                      sigmoid(logit(sig0[idx]) + delta))
        if res:
            out.append(res["ts"])
    return tuple(np.percentile(out, [2.5, 97.5]))


# ================================================================ checks
print("\n[1] lambda_s from the M/V/T rubric")
rubric = {"amazon": (1.0, 0.7, 0.3), "youtube": (0.7, 0.4, 0.5), "reddit": (0.3, 0.9, 1.0)}
raw = {k: ((1 - M) + V + T) / 3 for k, (M, V, T) in rubric.items()}
lo, hi = min(raw.values()), max(raw.values())
for k in ("amazon", "youtube", "reddit"):
    check(f"lambda_{k}", 0.5 + 0.5 * (raw[k] - lo) / (hi - lo), LAMBDA[k])

print("\n[2] JSD is too compressed -- the reason f4 needed fixing")
cases = {
    "identical":  ((.70, .20, .10), (.70, .20, .10)),
    "mild":       ((.70, .20, .10), (.55, .25, .20)),
    "moderate":   ((.70, .20, .10), (.40, .30, .30)),
    "strong":     ((.85, .10, .05), (.30, .25, .45)),
    "opposite":   ((.90, .05, .05), (.05, .05, .90)),
    "disjoint":   ((1, 0, 0),       (0, 0, 1)),
}
want_d = {"identical": 0.0000, "mild": 0.1441, "moderate": 0.2737,
          "strong": 0.5055, "opposite": 0.8169, "disjoint": 1.0000}
want_f4 = {"identical": 1.0000, "mild": 0.6625, "moderate": 0.4575,
           "strong": 0.2359, "opposite": 0.0969, "disjoint": 0.0574}
for name, (P, Q) in cases.items():
    d = js_distance(P, Q)
    check(f"d_JS {name}", d, want_d[name])
    check(f"f4=exp(-d/0.35) {name}", math.exp(-d / D0), want_f4[name])
    if name == "moderate":
        assert 1 - jsd(P, Q) > 0.92, "1-JSD should be uselessly high here"
        print(f"        note: 1-JSD = {1 - jsd(P, Q):.4f} for obvious disagreement -> unusable")

print("\n[3] f4 worked example, three sources")
dists = {"amazon": (.82, .12, .06), "reddit": (.45, .25, .30), "youtube": (.60, .22, .18)}
check("d_JS amazon-reddit", js_distance(dists["amazon"], dists["reddit"]), 0.3454)
check("d_JS amazon-youtube", js_distance(dists["amazon"], dists["youtube"]), 0.2139)
check("d_JS reddit-youtube", js_distance(dists["reddit"], dists["youtube"]), 0.1392)
F4 = f4_agreement(dists)
check("f4", F4, 0.5142)
assert f4_agreement({"amazon": (.8, .1, .1)}) is None, "single source must return None"
print("        OK   single source -> None (drop and renormalise)")

print("\n[4] f5 burstiness and spike")
rng = np.random.default_rng(7)
regular = np.arange(0, 60, 2.0)
poisson = np.cumsum(rng.exponential(2.0, 30))
campaign = np.concatenate([rng.uniform(10, 12, 20), rng.uniform(0, 120, 10)])
check("B_n regular", burstiness(regular), -1.0000)
check("B_n poisson", burstiness(poisson), 0.0136)
check("B_n campaign", burstiness(campaign), 0.4350)
check("spike OLD regular", spike_ratio(regular), 1.10)
check("spike OLD poisson", spike_ratio(poisson), 1.79)
check("spike OLD campaign", spike_ratio(campaign), 10.23, tol=0.05)
# The old statistic reads ABOVE 1.0 even for a metronome and for a random
# stream, which is what capped f5 at 0.6 for 98.7% of real sources. The
# corrected form is below 1.0 for both and only a campaign clears it.
check("excess regular", spike_excess(regular), 0.51, tol=0.05)
check("excess poisson", spike_excess(poisson), 0.87, tol=0.05)
check("excess campaign", spike_excess(campaign), 3.55, tol=0.10)
check("f5 regular", f5_temporal(regular), 1.0000)
check("f5 poisson", f5_temporal(poisson), 0.9918, tol=0.01)
check("f5 campaign", f5_temporal(campaign), 0.3987, tol=0.01)
assert f5_temporal([0, 1, 2]) is None, "fewer than 4 gaps must return None"
print("        OK   < 5 units -> None (drop and renormalise)")
F5 = f5_temporal(poisson)

print("\n[5] f6 saturation, kappa = 50")
for n, want in [(5, 0.0952), (10, 0.1813), (20, 0.3297), (35, 0.5034),
                (50, 0.6321), (100, 0.8647), (200, 0.9817)]:
    check(f"f6 at N_eff={n}", 1 - math.exp(-n / KAPPA), want)
check("kappa = 35/ln2", 35 / math.log(2), 50.49, tol=0.01)

print("\n[6] Kish effective sample size")
check("100 amazon only", kish_neff([LAMBDA["amazon"] * 0.85] * 100), 100.00, tol=0.01)
mix = [LAMBDA["amazon"] * .85] * 60 + [LAMBDA["reddit"] * .85] * 30 + [LAMBDA["youtube"] * .85] * 10
check("60 am + 30 rd + 10 yt", kish_neff(mix), 89.30, tol=0.5)

print("\n[7] Credibility shrinkage, k = 5")
for n, cr, want in [(1, 0.95, 0.5750), (2, 0.90, 0.6143), (5, 0.90, 0.7000),
                    (10, 0.90, 0.7667), (30, 0.90, 0.8429), (1, 0.10, 0.4333),
                    (20, 0.10, 0.1800)]:
    check(f"c_raw={cr} n={n}", shrink(cr, n), want)

print("\n[8] Entropy weighting -- the f6 trap and the fix")
m = 300
g = np.random.default_rng(7)
X = np.column_stack([np.clip(g.normal(mu, sd, m), 0.01, 1) for mu, sd in
                     [(.80, .10), (.62, .14), (.88, .08), (.70, .18), (.85, .12), (.66, .22)]])
Q6 = X / X.sum(axis=0, keepdims=True)
E6_ = -(Q6 * np.log(Q6)).sum(axis=0) / math.log(m)
w_all6 = (1 - E6_) / (1 - E6_).sum()
print(f"        naive 6-factor entropy weights: {np.round(w_all6, 4)}")
check("f6 share if entropy-weighted (the trap)", w_all6[5], 0.4405, tol=0.02)
assert w_all6[5] > 0.35, "the f6 trap should be reproducible"
print("        -> f6 would take ~44% of the score: it would mostly measure review COUNT")

W = factor_weights(X)
want_W = [0.1215, 0.2500, 0.1215, 0.2500, 0.1370, 0.1200]
for i, name in enumerate(FACTORS):
    check(f"w {name}", W[i], want_W[i])
check("weights sum to 1", W.sum(), 1.0, tol=1e-9)
assert W.min() >= W_FLOOR - 1e-9 and W.max() <= W_CEIL + 1e-9, "weights must obey the box"
print(f"        OK   all weights within [{W_FLOOR}, {W_CEIL}]")

print("\n[9] Single-source renormalisation")
Wd = W.copy(); Wd[3] = 0.0; Wd = Wd / Wd.sum()
for i, want in [(0, 0.1620), (1, 0.3333), (2, 0.1620), (4, 0.1827), (5, 0.1600)]:
    check(f"w {FACTORS[i]} (f4 dropped)", Wd[i], want)

print("\n[10] Worked example 1 -- 10 units, must be REFUSED")
small = [dict(source=s, phi=p, sigma=g_, c=c) for s, p, g_, c in [
    ("amazon", .08, .02, .72), ("amazon", .12, .05, .65), ("amazon", .71, .60, .30),
    ("amazon", .15, .03, .58), ("amazon", .22, .08, .50), ("reddit", .06, .01, .88),
    ("reddit", .09, .02, .79), ("reddit", .11, .04, .66), ("youtube", .18, .12, .44),
    ("youtube", .55, .35, .38)]]
check("f1 (hand-checked)", f1_authenticity(small), 0.8023)
r = compute(small, W, F4, F5)
check("f2", r["factors"][1], 0.6907)
check("f3", r["factors"][2], 0.9606)
check("N_eff", r["n_eff"], 6.99, tol=0.02)
check("f6", r["factors"][5], 0.1305)
check("TS if it were scored", r["ts"], 66.7, tol=0.15)
assert r["n_credible"] == 8, r["n_credible"]
assert r["n_credible"] < N_MIN
print(f"        OK   n_credible = {r['n_credible']} < N_MIN = {N_MIN} -> INSUFFICIENT EVIDENCE")

print("\n[11] Worked example 2 -- realistic 140-unit product")
b = np.random.default_rng(3)
big = []
for _ in range(90):
    big.append(dict(source="amazon", phi=float(np.clip(b.beta(2, 9), 0, 1)),
                    sigma=float(np.clip(b.beta(1.5, 20), 0, 1)),
                    c=float(np.clip(b.normal(.58, .15), 0, 1))))
for _ in range(32):
    big.append(dict(source="reddit", phi=float(np.clip(b.beta(1.5, 12), 0, 1)),
                    sigma=float(np.clip(b.beta(1, 30), 0, 1)),
                    c=float(np.clip(b.normal(.74, .13), 0, 1))))
for _ in range(18):
    big.append(dict(source="youtube", phi=float(np.clip(b.beta(2.5, 7), 0, 1)),
                    sigma=float(np.clip(b.beta(2, 12), 0, 1)),
                    c=float(np.clip(b.normal(.46, .16), 0, 1))))
R = compute(big, W, F4, F5)
for i, want in enumerate([0.8433, 0.6495, 0.9425, 0.5142, 0.9918, 0.9087]):
    check(FACTORS[i], R["factors"][i], want)
check("N_eff", R["n_eff"], 119.64, tol=0.05)
check("TRUST SCORE", R["ts"], 75.3, tol=0.15)
check("equal-weight baseline", 100 * R["factors"].mean(), 80.8, tol=0.3)
assert R["n_credible"] == 139
print(f"        OK   n_credible = {R['n_credible']} >= N_MIN -> scored")
print("\n        contribution breakdown:")
tot = float((W * R["factors"]).sum())
for i, name in enumerate(FACTORS):
    print(f"          {name:30s} w={W[i]:.4f}  f={R['factors'][i]:.4f}"
          f"  w*f={W[i]*R['factors'][i]:.4f}  {100*W[i]*R['factors'][i]/tot:5.1f}%")

print("\n[12] Two-level bootstrap -- shared bias is what widens the interval")
def ci_with(sig_cal):
    return bootstrap_ci(big, W, F4, F5, B=3000, sigma_cal=sig_cal, seed=99)
l0, h0 = ci_with(0.0)
print(f"        units only              [{l0:5.1f}, {h0:5.1f}]  width {h0-l0:5.2f}")
assert h0 - l0 < 2.0, "unit-only interval should be implausibly narrow"
for s, want_w in [(0.25, 2.49), (0.50, 4.71), (SIGMA_CAL, None)]:
    l, h = ci_with(s)
    tag = "  <- FITTED (E10)" if want_w is None else ""
    print(f"        + shared bias sd={s:.2f}   [{l:5.1f}, {h:5.1f}]  "
          f"width {h-l:5.2f}{tag}")
    if want_w is not None:
        check(f"CI width at sigma_cal={s}", h - l, want_w, tol=0.25)
print("        -> independent per-unit error averages away; systematic bias does not")

print("\n[13] Band rule")
for ts, width, expect in [(75.3, 4.9, "number + CI"), (66.7, 28.0, "band only")]:
    got = "number + CI" if width <= CI_MAX else "band only"
    ok = got == expect
    print(f"  {'OK ' if ok else 'FAIL'}  TS={ts:5.1f} CI width={width:5.1f} -> {got}")
    if not ok:
        failures.append("band rule")

print("\n[14] Sanity checks -- does the score move the right way?")
def synth(na, nr, ny, phi_m, sig_m, c_m, seed=1):
    q = np.random.default_rng(seed)
    out = []
    for src, n in (("amazon", na), ("reddit", nr), ("youtube", ny)):
        for _ in range(n):
            out.append(dict(source=src,
                            phi=float(np.clip(q.normal(phi_m, .06), .01, .99)),
                            sigma=float(np.clip(q.normal(sig_m, .04), 0., .99)),
                            c=float(np.clip(q.normal(c_m, .10), .01, .99))))
    return out

scenarios = [
    ("clean, 3 sources agree",      synth(90, 30, 20, .08, .02, .70), 0.95, 0.95, W,  87.5),
    ("clean, sources DISAGREE",     synth(90, 30, 20, .08, .02, .70), 0.35, 0.95, W,  72.5),
    ("low-credibility authors",     synth(90, 30, 20, .08, .02, .25), 0.95, 0.95, W,  76.3),
    ("fake-heavy + bursty",         synth(90, 30, 20, .45, .30, .35), 0.60, 0.45, W,  54.8),
    ("amazon-only (f4 dropped)",    synth(140, 0, 0, .08, .02, .55),  0.00, 0.95, Wd, 79.7),
]
for name, us, f4v, f5v, weights, want in scenarios:
    check(name, compute(us, weights, f4v, f5v)["ts"], want, tol=0.25)
a = compute(scenarios[0][1], W, 0.95, 0.95)["ts"]
d = compute(scenarios[1][1], W, 0.35, 0.95)["ts"]
assert a - d > 12, "cross-platform disagreement must cost real points"
print(f"        OK   disagreement alone costs {a-d:.1f} points -- the project's thesis")

print("\n[15] tau_ret: precision of the retrievable set")
q = np.random.default_rng(11)
n = 20000
y = q.random(n) < 0.18
phi_sim = np.where(y, np.clip(q.beta(6, 3, n), 0, 1), np.clip(q.beta(2, 8, n), 0, 1))
chosen = None
for t in (0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60):
    k = phi_sim <= t
    prec = float((~y[k]).mean())
    rec = float((k & ~y).sum() / (~y).sum())
    flag = ""
    if prec >= 0.95 and chosen is None:
        pass
    print(f"        tau={t:.2f}  kept={100*k.mean():5.1f}%  precision(genuine)={prec:.4f}"
          f"  recall={rec:.4f}{flag}")
k = phi_sim <= TAU_RET
assert float((~y[k]).mean()) >= 0.95, "tau_ret must give precision(genuine) >= 0.95"
print(f"        OK   at tau_ret={TAU_RET} the retrievable corpus is "
      f"{100*float((~y[k]).mean()):.2f}% genuine")

# ---------------------------------------------------------------- result
print("\n" + "=" * 72)
if failures:
    print(f"FAILED: {len(failures)} check(s)")
    for f_ in failures:
        print("  -", f_)
    raise SystemExit(1)
print("All checks passed. docs/trust_score_spec.md is numerically consistent.")
print("=" * 72)
