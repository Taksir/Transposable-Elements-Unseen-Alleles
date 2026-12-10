#!/usr/bin/env python3
"""Phase 4d task 2: (a) internal lower bound on the uncatalogued share of rare ont_only sites; (b) k=2 two-stage model check.
(a) Per family, origin ont_only, class k in {1,2,3-5}: Poisson GLM count ~ continental group + depth bins (1-5, 6-9, 10-14; plateau = 15+ pooled).
Expected incidences if every sample were at plateau depth = sum_i exp(beta_group(i)); observed = sum_i y_i. Shortfall = 1 - obs/exp.
Bootstrap over samples (1000 draws, refit). Site equivalents: incidences / mean k of the class (singleton: 1; k2: 2; k3-5: observed mean k).
(b) Alu/L1/SVA k=2 observed ratio vs model, see README for assumptions; bootstrap over samples (500 draws)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4d_lib import *
m, sa, Da = load()
X = design(sa); Xv = X.values; plateau = (sa.pbin == "15+").values
gi = sa.super_pop.map({g: i for i, g in enumerate(GROUPS)}).values
ng = np.bincount(gi, minlength=5).astype(float)
rng = np.random.default_rng(4242)
n = len(sa)

def expected_total(y, Xm, gidx):
    r = pois(y, Xm)
    if r is None: return np.nan
    b = np.asarray(r.params)[:5]
    return float((np.bincount(gidx, minlength=5) * np.exp(b)).sum())

rows = []
for fam in ["Alu", "L1", "SVA"]:
    for kc in ["k1", "k2", "k3-5"]:
        y, nsites = count_matrix(Da, m, fam, "ont_only", kc, "any")
        obs = y.sum(); meank = obs / nsites
        e = expected_total(y, Xv, gi); sf = 1 - obs / e
        bs = []
        for _ in range(1000):
            ib = rng.integers(0, n, n)
            if len(np.unique(gi[ib])) < 5: continue
            eb = expected_total(y[ib], Xv[ib], gi[ib])
            if np.isfinite(eb): bs.append(1 - y[ib].sum() / eb)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        unadj_mean = y[plateau].mean(); unadj_exp = unadj_mean * n
        rows.append(dict(family=fam, origin="ont_only", k_class=kc, n_sites_observed=nsites, observed_incidences=int(obs), mean_k_observed=meank,
                         expected_incidences_all_at_plateau=e, shortfall_incidences=e - obs, shortfall_share=sf, shortfall_lo=lo, shortfall_hi=hi,
                         expected_sites_all_at_plateau=e / meank, shortfall_sites=(e - obs) / meank, shortfall_sites_lo=(1 * (e - obs) / meank) * lo / sf if sf else np.nan,
                         shortfall_sites_hi=(e - obs) / meank * hi / sf if sf else np.nan,
                         unadjusted_plateau_mean_per_sample=unadj_mean, unadjusted_expected_incidences=unadj_exp, unadjusted_shortfall_share=1 - obs / unadj_exp,
                         n_boot=len(bs)))
S = pd.DataFrame(rows); S.to_csv(f"{OUT}/shortfall_ont_only.tsv", sep="\t", index=False, float_format="%.5g")
print(S.T.to_string())

# (b) k=2 model check. relative scale. g_b = rate ratio of panel_seeded k>20 at bin b (genotyping), r1_b = ont_only k1 ratio -> d_b/d_hi = r1_b/g_b.
BB = ["1-5", "6-9", "10-14"]
wb = {b: (sa.pbin == b).mean() for b in BB}; wb["15+"] = plateau.mean()
def ratios(idx, fam):
    out = {}
    for orig, kc, tag in [("ont_only", "k1", "r1"), ("ont_only", "k2", "r2"), ("panel_seeded", "k>20", "g")]:
        y, _ = count_matrix(Da, m, fam, orig, kc, "any")
        r = pois(y[idx], Xv[idx])
        for b in BB:
            out[(tag, b)] = np.exp(r.params[list(X.columns).index(b)]) if r is not None else np.nan
    return out
def predict(o, dhi):
    res = {}
    d = {b: min(1.0, dhi * o[("r1", b)] / o[("g", b)]) for b in BB}; d["15+"] = dhi
    dbar = sum(wb[b] * d[b] for b in d)
    for b in BB:
        res[b] = (1 - (1 - d[b]) * (1 - dbar)) * o[("g", b)] / (1 - (1 - dhi) * (1 - dbar))
    return res, d, dbar
rows = []
allidx = np.arange(n)
for fam in ["Alu", "L1", "SVA"]:
    o = ratios(allidx, fam)
    for dhi in [1.0, 0.9, 0.8]:
        pr, d, dbar = predict(o, dhi)
        bsp = {b: [] for b in pr}; bso = {b: [] for b in pr}
        for _ in range(500):
            ib = rng.integers(0, n, n)
            if len(np.unique(gi[ib])) < 5: continue
            ob = ratios(ib, fam)
            try:
                p2, _, _ = predict(ob, dhi)
            except Exception: continue
            for b in pr:
                if np.isfinite(p2[b]): bsp[b].append(p2[b])
                bso[b].append(ob[("r2", b)])
        for b in BB:
            rows.append(dict(family=fam, depth_bin=b, d_hi_assumed=dhi, g_panel_seeded_k_gt20=o[("g", b)], r1_ont_only_k1=o[("r1", b)], d_bin_rel=d[b], d_bar=dbar,
                             predicted_k2_ratio=pr[b], pred_lo=np.nanpercentile(bsp[b], 2.5), pred_hi=np.nanpercentile(bsp[b], 97.5),
                             observed_k2_ratio=o[("r2", b)], obs_lo=np.nanpercentile(bso[b], 2.5), obs_hi=np.nanpercentile(bso[b], 97.5), n_boot=len(bsp[b])))
K2 = pd.DataFrame(rows); K2.to_csv(f"{OUT}/k2_model_check.tsv", sep="\t", index=False, float_format="%.4g")
print(K2.to_string())

# sensitivity to the plateau definition (Alu/L1/SVA, ont_only, k1/k2/k3-5): plateau = bins from `start` upward pooled, lower bins as separate dummies
order = BINS
rows = []
for start in ["10-14", "15-19", "20-29", "30+"]:   # 15-19 is the primary plateau (identical to the main table)
    low = order[:order.index(start)]
    Xs = pd.get_dummies(sa.super_pop).astype(float)[GROUPS]
    for b in low: Xs[b] = (sa.bin == b).astype(float).values
    Xs = Xs.values; pl = ~sa.bin.isin(low).values
    for fam in ["Alu", "L1", "SVA"]:
        for kc in ["k1", "k2", "k3-5"]:
            y, ns = count_matrix(Da, m, fam, "ont_only", kc, "any")
            e = expected_total(y, Xs, gi); bs = []
            for _ in range(500):
                ib = rng.integers(0, n, n)
                if len(np.unique(gi[ib])) < 5: continue
                eb = expected_total(y[ib], Xs[ib], gi[ib])
                if np.isfinite(eb): bs.append(1 - y[ib].sum() / eb)
            rows.append(dict(plateau_from=start, n_plateau_samples=int(pl.sum()), family=fam, k_class=kc, observed_incidences=int(y.sum()), expected_incidences=e,
                             shortfall_share=1 - y.sum() / e, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), unadjusted_plateau_mean=y[pl].mean(), unadjusted_shortfall_share=1 - y.sum() / (y[pl].mean() * n)))
P = pd.DataFrame(rows); P.to_csv(f"{OUT}/shortfall_plateau_sensitivity.tsv", sep="\t", index=False, float_format="%.4g")
print(P[P.k_class == "k1"].to_string())
