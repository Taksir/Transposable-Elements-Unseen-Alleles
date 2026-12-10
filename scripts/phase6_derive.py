#!/usr/bin/env python3
"""Phase 6 tables and figures from the curve replicates (phase6_curves.py) and the leave-one-out table (phase5_yield.py).
6.1 stopping, 6.2 allocation, 6.3 depth vs number, 6.4 genome equivalents of caller sensitivity.  Same-pipeline catalogue predictions."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase5_lib import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
CUR = os.path.join(W5, "curves"); TG = None
OI = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9", "#000000"]
rng = np.random.default_rng(SEED)

def load(fam, grp):
    z = np.load(os.path.join(CUR, f"{fam}__{grp}.npz")); nm = list(z["names"]); ix = {k: i for i, k in enumerate(nm)}
    return dict(point=z["point"], reps=z["reps"], ix=ix, tg=z["tg"], n=int(z["n"]), Acar=z["Acar"])
def col(c, name, reps=False):
    j = c["ix"][name]; return c["reps"][:, j] if reps else c["point"][j]
def curve(c, blk, reps=False):
    """array over t = [0] + TG of marginal yield (blk dU_*) with y0 at t=0, or cumulative U (0 at t=0)"""
    tg = c["tg"]; cols = [c["ix"][f"{blk}@{t:g}"] for t in tg]
    if blk.startswith("dU"):
        y0 = c["ix"]["y0"]
        return (np.column_stack([c["reps"][:, y0], c["reps"][:, cols]]) if reps else np.concatenate([[c["point"][y0]], c["point"][cols]]))
    return (np.column_stack([np.zeros(len(c["reps"])), c["reps"][:, cols]]) if reps else np.concatenate([[0.0], c["point"][cols]]))
def margcurve(c, est, reps=False):
    """Marginal yield (new loci per added genome) as the chord slope of the cumulative curve U between consecutive grid points
    (the one-genome difference of plain GT is unstable at t near 1); point at t = 0 is Phi1/n.  Chord midpoints; the chord that
    would join GT (t<=1) to SGT (t>1) is dropped for the SGT estimators (nan)."""
    tg = np.concatenate([[0], c["tg"]]); n = c["n"]; U = curve(c, EST[est][1], reps); y0 = col(c, "y0", reps)
    dt = np.diff(tg); tm = (tg[1:] + tg[:-1]) / 2
    Y = (U[..., 1:] - U[..., :-1]) / (dt * n)
    if est != "zou": Y[..., (tg[:-1] <= 1.0) & (tg[1:] > 1.0)] = np.nan
    y0 = np.asarray(y0)[..., None]
    return np.concatenate([[0.0], tm]), np.concatenate([y0, Y], axis=-1)
def yat(tm, y, t):
    ok = np.isfinite(y); return float(np.exp(np.interp(t, tm[ok], np.log(np.maximum(y[ok], 1e-9)))))

def cross(tt, y, thr, n):
    ok = np.isfinite(y); tt = tt[ok]; y = y[ok]
    """cohort size n(1+t) at which y first falls below thr; (value, status)"""
    if y[0] < thr: return n, "below at n"
    for i in range(1, len(y)):
        if np.isfinite(y[i]) and y[i] < thr:
            f = (np.log(thr) - np.log(y[i - 1])) / (np.log(y[i]) - np.log(y[i - 1])) if y[i] > 0 and y[i - 1] > 0 else 1.0
            return n * (1 + tt[i - 1] + f * (tt[i] - tt[i - 1])), "crossed"
    return np.inf, "not reached by 9n"

EST = {"sgt_b": ("dU_sgtb", "U_sgtb"), "zou": ("dU_zou", "U_zou"), "sgt_p": ("dU_sgtp", "U_sgtp")}
# ------------------------------------------------------------------ 6.1
rows_pred, rows_thr, rows_cls, rows_obs = [], [], [], []
THR = [5, 2, 1, 0.5]
for fam in FAM:
    for grp in ["ALL"] + GROUPS5:
        c = load(fam, grp); n = c["n"]
        A = c["Acar"]
        ns = np.unique(np.round(np.linspace(20, n, 60)).astype(int))
        for x in ns: rows_obs.append(dict(family=fam, group=grp, n=int(x), marginal_yield=rarefy(A, n, int(x)) - rarefy(A, n, int(x) - 1)))
        for est, (dk, uk) in EST.items():
            tt, y = margcurve(c, est); _, Y = margcurve(c, est, True)
            for t in (0.5, 1.0, 3.0, 7.0):
                v = [yat(tt, Y[b], t) for b in range(len(Y))]
                rows_pred.append(dict(family=fam, group=grp, estimator=est, n_cohort=n, t=t, cohort_size=int(round(n * (1 + t))), marginal_yield=yat(tt, y, t), lo=np.nanpercentile(v, 2.5), hi=np.nanpercentile(v, 97.5),
                                      status="GT (t<=1)" if t <= 1 else "model-dependent extrapolation; interval = sampling only", interval_validated="GT/SGT-binomial: partly; Zou, SGT-Poisson: no"))
            if est == "sgt_p": continue
            for thr in THR:
                v, st = cross(tt, y, thr, n); cr = np.array([cross(tt, Y[b], thr, n)[0] for b in range(len(Y))])
                fin = np.isfinite(cr)
                rows_thr.append(dict(family=fam, group=grp, estimator=est, threshold_new_loci_per_genome=thr, n_cohort=n, cohort_size_at_crossing=v, status=st,
                                     lo=np.percentile(cr, 2.5) if (cr < np.inf).mean() > 0.975 else np.nan, hi=np.percentile(cr[fin], 97.5) if fin.any() else np.nan,
                                     share_reps_not_reached=1 - fin.mean(), extrapolation_beyond_t1=bool(np.isfinite(v) and v > 2 * n)))
        # class composition (Zou only)
        for t in (1.0, 3.0, 7.0):
            nm = lambda b: f"{b}@{t:g}"
            U, Z2, Z6 = [col(c, nm(b), True) for b in ("U_zou", "Z_ge2", "Z_ge6")]; u, z2, z6 = [col(c, nm(b)) for b in ("U_zou", "Z_ge2", "Z_ge6")]
            for lab, pt, rp in (("k=1", u - z2, U - Z2), ("k=2-5", z2 - z6, Z2 - Z6), ("k>=6", z6, Z6), ("all new", u, U)):
                rows_cls.append(dict(family=fam, group=grp, cohort_size=int(round(c["n"] * (1 + t))), t=t, frequency_class_among_added_genomes=lab, new_loci=pt, lo=np.nanpercentile(rp, 2.5), hi=np.nanpercentile(rp, 97.5), estimator="zou_lp (interval not validated)"))
pd.DataFrame(rows_pred).to_csv(os.path.join(OUT6, "marginal_yield_predicted.tsv"), sep="\t", index=False)
pd.DataFrame(rows_thr).to_csv(os.path.join(OUT6, "stopping_thresholds.tsv"), sep="\t", index=False)
pd.DataFrame(rows_cls).to_csv(os.path.join(OUT6, "new_loci_by_frequency_class.tsv"), sep="\t", index=False)
pd.DataFrame(rows_obs).to_csv(os.path.join(OUT6, "marginal_yield_observed_rarefaction.tsv"), sep="\t", index=False)

# figure
fig, ax = plt.subplots(1, 3, figsize=(10, 3.4), sharey=False)
for a, fam in zip(ax, FAM):
    c = load(fam, "ALL"); n = c["n"]
    o = pd.DataFrame(rows_obs); o = o[(o.family == fam) & (o.group == "ALL")]; a.plot(o.n, o.marginal_yield, color=OI[6], lw=1.5, label="observed (rarefaction)")
    for est, col_, lab in (("sgt_b", OI[0], "GT / SGT-binomial"), ("zou", OI[1], "Zou LP")):
        tt2, y = margcurve(c, est); _, Y = margcurve(c, est, True); nc = n * (1 + tt2)
        a.plot(nc, y, color=col_, lw=1.5, ls="-", label=lab); ok = np.isfinite(y); a.fill_between(nc[ok], np.nanpercentile(Y, 2.5, 0)[ok], np.nanpercentile(Y, 97.5, 0)[ok], color=col_, alpha=0.18, lw=0)
    for thr in THR: a.axhline(thr, color="0.7", lw=0.6, ls=":")
    a.axvline(2 * n, color="0.5", lw=0.8, ls="--"); a.set_xscale("log"); a.set_yscale("log"); a.set_title(fam); a.set_xlabel("cohort size n"); a.set_ylim(0.1, 15)
ax[0].set_ylabel("new loci per added genome"); ax[0].legend(fontsize=7, frameon=False)
fig.text(0.5, 0.0, "dashed line: 2n. Beyond it (t>1) the curves are model dependent; bands are sampling intervals only.", ha="center", fontsize=7)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(os.path.join(OUT6, "marginal_yield_curve.png"), dpi=200); plt.close(fig)

# ------------------------------------------------------------------ 6.4 genome equivalents
rows = []
for fam in FAM:
    c = load(fam, "ALL"); n = c["n"]; tt = np.concatenate([[0], c["tg"]])
    for est in ("sgt_b", "zou"):
        U = curve(c, EST[est][1]); Ur = curve(c, EST[est][1], True)
        def extra(Uc, m0, d):
            Uc = np.maximum.accumulate(np.nan_to_num(Uc)); u0 = np.interp(m0 / n, tt, Uc); tgt = (1 + d) * u0
            if tgt > Uc[-1]: return np.nan
            return np.interp(tgt, Uc, tt) * n - m0
        for m0 in (100, 250, 500, 908):
            for d in (0.02, 0.05, 0.10, 0.20):
                pt = extra(U, m0, d); rr = np.array([extra(Ur[b], m0, d) for b in range(len(Ur))])
                rows.append(dict(family=fam, estimator=est, n_cohort=n, study_size_m0=m0, delta=d, extra_genomes_equivalent=pt, lo=np.nanpercentile(rr, 2.5), hi=np.nanpercentile(rr, 97.5),
                                 linear_limit_delta_x_m0=d * m0, cohort_recall_identity_delta_x_n=d * n, new_loci_at_m0=np.interp(m0 / n, tt, U), label="same-pipeline catalogue; t>1 model dependent" if m0 + pt > n else "t<=1 range"))
pd.DataFrame(rows).to_csv(os.path.join(OUT6, "genome_equivalents.tsv"), sep="\t", index=False)

# ------------------------------------------------------------------ 6.2 allocation
PG = pd.read_csv(os.path.join(OUT5, "loo_per_genome.tsv.gz"), sep="\t"); PG = PG[PG.origin == "all"]
B = len(load("Alu", "ALL")["reps"]); XM = 1000
def group_curves(fam, est, bi=None):
    """y_g(x) for x=1..XM (per genome added of group g), point (bi=None) or replicate bi; Y0 from cohort singleton yield of group g (leave-one-out)."""
    out = []
    for g in GROUPS5:
        c = load(fam, g); n = c["n"]
        u = PG[(PG.family == fam) & (PG.group == g)].realised.values
        tm, yp = margcurve(c, est); _, Yr = margcurve(c, est, True)
        if bi is None: shp = yp / c["point"][c["ix"]["y0"]]; y0 = u.mean()
        else: shp = Yr[bi] / c["reps"][bi, c["ix"]["y0"]]; y0 = u[rng.integers(0, len(u), len(u))].mean()
        ok = np.isfinite(shp); x = (np.arange(1, XM + 1) - 0.5) / n
        sh = np.interp(x, tm[ok], np.minimum.accumulate(np.clip(shp[ok], 0, None)), right=np.clip(shp[ok], 0, None).min()); out.append(y0 * sh)
    return np.array(out)       # (5, XM)
def greedy(Y, m, blk=5):
    cnt = np.zeros(5, int); tot = 0.0
    for _ in range(m // blk):
        g = int(np.argmax([Y[j, cnt[j]:cnt[j] + blk].mean() if cnt[j] + blk <= XM else -1 for j in range(5)])); tot += Y[g, cnt[g]:cnt[g] + blk].sum(); cnt[g] += blk
    return cnt, tot
def total(Y, cnt): return sum(Y[j, :cnt[j]].sum() for j in range(5))
ng = np.array([load("Alu", g)["n"] for g in GROUPS5]); prop = ng / ng.sum()
rows = []; allocs = {}
for est in ("sgt_b", "zou"):
    Fcur = {f: group_curves(f, est) for f in FAM}; Fcur["Alu+L1+SVA"] = sum(Fcur[f] for f in FAM)
    reps = {f: [group_curves(f, est, b) for b in range(0, B, 5)] for f in FAM} if est == "sgt_b" else None
    if reps: reps["Alu+L1+SVA"] = [sum(reps[f][i] for f in FAM) for i in range(len(reps["Alu"]))]
    for fam, Y in Fcur.items():
        for m in (100, 500, 1000):
            cnt, tot = greedy(Y, m); eq = np.full(5, m // 5); pr = np.round(prop * m).astype(int); pr[0] += m - pr.sum()
            d = dict(family=fam, estimator=est, budget=m, greedy_total_new_loci=tot, proportional_total=total(Y, pr), equal_split_total=total(Y, eq))
            for j, g in enumerate(GROUPS5): d[f"alloc_{g}"] = int(cnt[j])
            if reps:
                R = [greedy(Yb, m) for Yb in reps[fam]]; tots = np.array([r[1] for r in R]); C = np.array([r[0] for r in R])
                tp = np.array([total(Yb, pr) for Yb in reps[fam]]); te = np.array([total(Yb, eq) for Yb in reps[fam]])
                d.update(greedy_total_lo=np.percentile(tots, 2.5), greedy_total_hi=np.percentile(tots, 97.5), proportional_lo=np.percentile(tp, 2.5), proportional_hi=np.percentile(tp, 97.5),
                         equal_lo=np.percentile(te, 2.5), equal_hi=np.percentile(te, 97.5), gain_over_proportional_pct=100 * (tot / total(Y, pr) - 1),
                         gain_over_proportional_lo=np.percentile(100 * (tots / tp - 1), 2.5), gain_over_proportional_hi=np.percentile(100 * (tots / tp - 1), 97.5))
                for j, g in enumerate(GROUPS5): d[f"alloc_{g}_lo"] = int(np.percentile(C[:, j], 2.5)); d[f"alloc_{g}_hi"] = int(np.percentile(C[:, j], 97.5))
            rows.append(d); allocs[(est, fam, m)] = d
A = pd.DataFrame(rows); A.to_csv(os.path.join(OUT6, "allocation.tsv"), sep="\t", index=False)
y0tab = PG.groupby(["family", "group"]).realised.agg(["mean", "count"]).reset_index().rename(columns={"mean": "cohort_yield_group_genome", "count": "n_group"}); y0tab.to_csv(os.path.join(OUT6, "allocation_inputs_cohort_yield.tsv"), sep="\t", index=False)
fig, ax = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True)
for a, m in zip(ax, (100, 500, 1000)):
    d = allocs[("sgt_b", "Alu+L1+SVA", m)]; x = np.arange(5)
    lo = [d[f"alloc_{g}"] - d[f"alloc_{g}_lo"] for g in GROUPS5]; hi = [d[f"alloc_{g}_hi"] - d[f"alloc_{g}"] for g in GROUPS5]
    a.bar(x - 0.2, [d[f"alloc_{g}"] for g in GROUPS5], 0.4, yerr=[np.maximum(lo, 0), np.maximum(hi, 0)], color=OI[0], label="greedy by yield", error_kw=dict(lw=0.8))
    pr = np.round(prop * m); a.bar(x + 0.2, pr, 0.4, color=OI[3], label="proportional to n")
    a.set_xticks(x); a.set_xticklabels(GROUPS5); a.set_title(f"budget {m}"); a.set_xlabel("continental group")
ax[0].set_ylabel("genomes allocated"); ax[0].legend(fontsize=7, frameon=False)
fig.text(0.5, 0.0, "Alu+L1+SVA summed; SGT-binomial shapes; bars: 95% genome-bootstrap range of the greedy allocation", ha="center", fontsize=7)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(os.path.join(OUT6, "allocation.png"), dpi=200); plt.close(fig)

# ------------------------------------------------------------------ 6.3 depth vs number
fit = pd.read_csv(os.path.join(ROOT, "results/phase2b/optimal_depth_fit.tsv"), sep="\t"); fit = fit[fit.model == "weibull"].set_index("family")
FIN = pd.read_csv(os.path.join(OUT5, "yield_Y1_Y2_Y3_final.tsv"), sep="\t")
rows = []
for fam in FAM:
    Yp = FIN[(FIN.family == fam) & (FIN.depth_base == "plateau>=15")].Y1.iloc[0]
    for rho in (0, 5, 10):
        vals = {}
        for x in (5, 10, 15, 20, 30):
            f, lo, hi = [fit.loc[fam, f"f_at_{x}x{s}"] for s in ("", "_lo", "_hi")]; vals[x] = (f, lo, hi)
        best = max(vals[x][0] / (rho + x) for x in vals)
        for x, (f, lo, hi) in vals.items():
            rows.append(dict(family=fam, source="phase2b Weibull fraction of plateau (ONT-only singleton count per genome) x plateau Y1 (locus, main)", coverage_x=x, fixed_cost_rho=rho, f_fraction_of_plateau=f, f_lo=lo, f_hi=hi,
                             yield_per_genome=f * Yp, yield_per_cost_unit=f * Yp / (rho + x), yield_per_cost_lo=lo * Yp / (rho + x), yield_per_cost_hi=hi * Yp / (rho + x), relative_to_best_of_five=f / (rho + x) / best))
pd.DataFrame(rows).to_csv(os.path.join(OUT6, "depth_vs_number.tsv"), sep="\t", index=False)
bn = pd.read_csv(os.path.join(OUT5, "loo_yield_by_depth_bin.tsv"), sep="\t"); bn = bn[(bn.origin == "all") & (bn.depth_bin != "plateau>=15")]
rows = []
for r in bn.itertuples():
    for rho in (0, 5, 10): rows.append(dict(family=r.family, depth_bin=r.depth_bin, median_coverage=r.median_coverage, fixed_cost_rho=rho, realised_yield_per_genome=r.realised_mean, lo=r.realised_lo, hi=r.realised_hi,
                                            yield_per_cost_unit=r.realised_mean / (rho + r.median_coverage), yield_per_cost_lo=r.realised_lo / (rho + r.median_coverage), yield_per_cost_hi=r.realised_hi / (rho + r.median_coverage)))
pd.DataFrame(rows).to_csv(os.path.join(OUT6, "depth_vs_number_empirical_bins.tsv"), sep="\t", index=False)
print("done")
