#!/usr/bin/env python3
"""Phase 5.4 (reviewer item C).  (1) Size of the pi-weighted correction against n on the real ont_only loci (NOT a validation: no observed truth holds
the uncatalogued loci).  (2) Validation of the pi-weighted estimator by simulation: nested two-stage catalogue (scripts/sim, set-up of R3/R4/C3),
pi(k) = 1-(1-r)^k with r = pi(1) = 0.7, 0.8, 0.9."""
import os, sys, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim"))
from phase5_lib import *
rng = np.random.default_rng(SEED)

def pi_vec(l, p1, p2):
    return np.where(l == 1, p1, np.where(l == 2, p2, 1.0))

def weights_two(n, t, p1, p2):
    """a_l(t)/pi(l), pi(1)=p1, pi(2)=p2, pi(k>=3)=1, pi(0)=0 (closed form, stable for t<=1); l = 1..n, cut at l<=n/2 as plain GT."""
    l = np.arange(1, n + 1).astype(float)
    T1 = l * (1 + t) * (-t) ** (l - 1)
    T2 = l * (l - 1) / 2 * (1 + t) ** 2 * (-t) ** np.maximum(l - 2, 0)
    pil = pi_vec(l, p1, p2)
    a = 1 - (-t) ** l - (1 - p1) * T1 - (1 - p2) * T2 - pil
    w = a / pil; w[(n // 2):] = 0.0
    return w

def weights_nested(n, t, r):
    l = np.arange(1, n + 1).astype(float); w = ((1 - r) ** l - (1 - (1 + t) * r) ** l) / (1 - (1 - r) ** l); w[(n // 2):] = 0.0
    return w

def gt_w(n, t):
    l = np.arange(1, n + 1).astype(float); w = -((-t) ** l); w[(n // 2):] = 0.0; return w

def yield_w(n, p1, p2):
    """weights for the yield: l [pi(l)-pi(l-1)]/pi(l) / n, pi(l>=3)=1"""
    l = np.arange(1, n + 1); pl = pi_vec(l, p1, p2); pm = np.concatenate([[0.0], pl[:-1]]); return l * (pl - pm) / pl / n

# ------------------------------------------------ (1) correction size vs n on real data
S = pd.read_csv(os.path.join(ROOT, "results/phase4g/summary_by_family.tsv"), sep="\t").set_index("family")
def rng_of(s):
    a = re.findall(r"[0-9.]+", s); return float(a[0]), float(a[1])
rows = []
for fam in FAM:
    p1r = [rng_of(S.loc[fam, c]) for c in ("pi1_K_identification_range", "pi1_Delly_K_range", "pi1_parent_corrected_a_range")]
    rcols = ["ratio_K_identification", "ratio_Delly_K"] + ([] if fam == "SVA" else ["ratio_parent_corrected_a"])
    rr = [rng_of(S.loc[fam, c]) for c in rcols]
    p1lo, p1hi = min(a for a, b in p1r), max(b for a, b in p1r); rlo, rhi = min(a for a, b in rr), max(b for a, b in rr)
    M = cell(fam, "ont_only"); N = 908
    for n0, tgt in ((100, 200), (250, 500), (500, 908)):
        t = tgt / n0 - 1; accs = []
        for _ in range(50):
            cols = rng.choice(N, n0, replace=False); phi = spec_from_K(np.asarray(M[:, cols].sum(1)).ravel().astype(np.int64), n0)[1:]
            naive = float(gt_w(n0, t) @ phi); y_naive = phi[0] / n0
            vals = {}
            for lab, (p1, p2) in {"corner_lo_lo": (p1lo, min(1, p1lo / rlo)), "corner_lo_hi": (p1lo, min(1, p1lo / rhi)), "corner_hi_lo": (p1hi, min(1, p1hi / rlo)), "corner_hi_hi": (p1hi, min(1, p1hi / rhi))}.items():
                vals[lab] = (float(weights_two(n0, t, p1, p2) @ phi), float(yield_w(n0, p1, p2) @ phi))
            for r in (0.7, 0.8, 0.9): vals[f"nested_r{r}"] = (float(weights_nested(n0, t, r) @ phi), float(yield_w(n0, r, 1 - (1 - r) ** 2) @ phi))
            accs.append((naive, y_naive, vals))
        for lab in accs[0][2]:
            g = np.mean([a[2][lab][0] for a in accs]); yv = np.mean([a[2][lab][1] for a in accs]); nv = np.mean([a[0] for a in accs]); yn = np.mean([a[1] for a in accs])
            rows.append(dict(family=fam, origin="ont_only", n0=n0, target=tgt, t=t, pi_scenario=lab, naive_GT_new_loci=nv, pi_weighted_new_loci=g, correction_pct=100 * (g / nv - 1),
                             naive_yield=yn, pi_weighted_yield=yv, yield_correction_pct=100 * (yv / yn - 1), pi1_range=f"{p1lo}-{p1hi}", ratio_range=f"{rlo}-{rhi}"))
pd.DataFrame(rows).to_csv(os.path.join(OUT5, "pi_correction_size_vs_n.tsv"), sep="\t", index=False)

# ------------------------------------------------ (2) simulation validation of the pi-weighted estimator
import run_checks as RC, models as MM
TH, W, THS = RC.TH, RC.W_GRID, RC.THS
N, g = 908, 0.99; srows = []
for r in (0.7, 0.8, 0.9):
    d = r * g; truth = MM.exp_catalogue(TH, W, N, d)
    for n0 in (454, 500):
        t = N / n0 - 1; res = {"naive": [], "pi_true": [], "pi_r_minus": [], "pi_r_plus": []}
        for rep in range(300):
            KG, KD, _ = MM.sample_nested(rng, THS, n0, d, g)
            sp_ = MM.spectrum(np.where(KD > 0, KG, 10 ** 6), n0)       # genotype spectrum of the catalogue of this n0-study
            phi = sp_[1:n0 + 1]; so = phi.sum()
            res["naive"].append(so + gt_w(n0, t) @ phi); res["pi_true"].append(so + weights_nested(n0, t, r) @ phi)
            res["pi_r_minus"].append(so + weights_nested(n0, t, r - 0.1) @ phi); res["pi_r_plus"].append(so + weights_nested(n0, min(r + 0.1, 0.99), 1.0 and min(r + 0.1, 0.99)) @ phi if False else so + weights_nested(n0, t, min(r + 0.1, 0.99)) @ phi)
        for k, v in res.items():
            v = np.array(v); srows.append(dict(pi1=r, n0=n0, N=N, t=t, estimator=k, truth_expected_catalogue_N=truth, mean_prediction=v.mean(), rel_bias_pct=100 * (v.mean() / truth - 1),
                                              sd_pct=100 * v.std(ddof=1) / truth, rmse_pct=100 * np.sqrt(((v - truth) ** 2).mean()) / truth, reps=len(v)))
pd.DataFrame(srows).to_csv(os.path.join(OUT5, "pi_weighted_simulation.tsv"), sep="\t", index=False)
print(pd.DataFrame(srows).round(3).to_string())
print(pd.DataFrame(rows)[lambda x: x.n0 == 500].round(2).to_string())
