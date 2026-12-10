#!/usr/bin/env python3
"""Phase 4d task 1: depth effect by k class. Per-sample counts of carried sites in k classes (k = carriers among the 908; autosomal sites),
by family x origin x genotype. Poisson GLM (HC1 robust SE) count ~ continental group + depth bin; plateau = bins 15-19..30+ pooled
(reference), bins 1-5 and 6-9 get rate ratios. Also 6-bin model (reference 30+) for the flatness check, a saturating curve 1-exp(-a x),
and the figure results/phase4d/depth_by_k.png."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4d_lib import *
from scipy.optimize import minimize_scalar
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

m, sa, Da = load()
FAMS = ["Alu", "L1", "SVA"]; ORIGS = ["ont_only", "panel_seeded", "all"]; GENOS = ["any", "het", "hom"]
X2 = design(sa)
X6 = pd.get_dummies(sa.super_pop).astype(float)[GROUPS]
for b in ["1-5", "6-9", "10-14", "15-19", "20-29"]: X6[b] = (sa.bin == b).astype(float).values
gidx = sa.super_pop.map({g: i for i, g in enumerate(GROUPS)}).values
x = sa.depth.values.astype(float)
nbin = sa.bin.value_counts().to_dict(); npb = sa.pbin.value_counts().to_dict()

def sat_fit(y, x, gi):
    """y ~ Poisson(mu_g * (1-exp(-a x))); mu_g closed form given a; profile over log a."""
    def nll(la):
        f = 1 - np.exp(-np.exp(la) * x); mu = np.bincount(gi, y, 5) / np.bincount(gi, f, 5)
        lam = mu[gi] * f
        return -(y * np.log(np.maximum(lam, 1e-300)) - lam).sum()
    r = minimize_scalar(nll, bounds=(np.log(0.003), np.log(5)), method="bounded", options={"xatol": 1e-4})
    return float(np.exp(r.x))

rows6 = []; rows = []; rowsat = []; long = []
rng = np.random.default_rng(20261210)
NB = 200
for fam in FAMS:
    for orig in ORIGS:
        for geno in GENOS:
            for kc in KCLASSES:
                y, nsites = count_matrix(Da, m, fam, orig, kc, geno)
                long.append(pd.DataFrame(dict(sample=sa["sample"], group=sa.super_pop, depth_proxy=sa.depth, depth_bin=sa.bin, family=fam, origin=orig,
                                              genotype=geno, k_class=kc, count=y.astype(int))))
                base = dict(family=fam, origin=orig, genotype=geno, k_class=kc, n_sites=nsites, total_count=int(y.sum()))
                r = pois(y, X2)
                for b in ["1-5", "6-9", "10-14"]:
                    if r is None:
                        rows.append(dict(base, depth_bin=b, n_samples=npb[b], rate_ratio=np.nan, ci_lo=np.nan, ci_hi=np.nan, plateau_mean_per_sample=np.nan)); continue
                    c, s = r.params[b], r.bse[b]
                    plateau_mean = float(y[(sa.pbin == "15+").values].mean())
                    rows.append(dict(base, depth_bin=b, n_samples=npb[b], rate_ratio=np.exp(c), ci_lo=np.exp(c - 1.96 * s), ci_hi=np.exp(c + 1.96 * s), plateau_mean_per_sample=plateau_mean))
                r6 = pois(y, X6)
                if r6 is not None:
                    for b in ["1-5", "6-9", "10-14", "15-19", "20-29"]:
                        c, s = r6.params[b], r6.bse[b]
                        rows6.append(dict(base, depth_bin=b, ref="30+", n_samples=nbin[b], rate_ratio=np.exp(c), ci_lo=np.exp(c - 1.96 * s), ci_hi=np.exp(c + 1.96 * s)))
                # saturating curve
                if y.sum() >= 20:
                    a = sat_fit(y, x, gidx); n = len(y); ab = []
                    for _ in range(NB):
                        ib = rng.integers(0, n, n)
                        if len(np.unique(gidx[ib])) < 5: continue
                        ab.append(sat_fit(y[ib], x[ib], gidx[ib]))
                    lo, hi = np.percentile(ab, [2.5, 97.5])
                    f = lambda a_, d: 1 - np.exp(-a_ * d)
                    rowsat.append(dict(base, a=a, a_lo=lo, a_hi=hi, depth_at_half_plateau=np.log(2) / a, depth_at_half_lo=np.log(2) / hi, depth_at_half_hi=np.log(2) / lo,
                                       frac_of_plateau_at_depth3=f(a, 3), frac_at_3_lo=f(lo, 3), frac_at_3_hi=f(hi, 3), frac_of_plateau_at_depth7=f(a, 7), frac_at_7_lo=f(lo, 7), frac_at_7_hi=f(hi, 7)))
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/depth_by_k_rate_ratios.tsv", sep="\t", index=False, float_format="%.5g")
pd.DataFrame(rows6).to_csv(f"{OUT}/depth_by_k_rate_ratios_6bin_ref30plus.tsv", sep="\t", index=False, float_format="%.5g")
pd.DataFrame(rowsat).to_csv(f"{OUT}/depth_by_k_saturating_curve.tsv", sep="\t", index=False, float_format="%.5g")
pd.concat(long).to_csv(f"{OUT}/per_sample_counts_by_k.tsv.gz", sep="\t", index=False)
print(R[(R.genotype == "any") & (R.family == "Alu")].to_string())

# NB sensitivity (Alu, any): ML dispersion, bins 1-5 and 6-9 vs plateau
import statsmodels.discrete.discrete_model as dm
nbr = []
for orig in ["ont_only", "panel_seeded", "all"]:
    for kc in KCLASSES:
        y, ns = count_matrix(Da, m, "Alu", orig, kc, "any")
        try:
            res = dm.NegativeBinomial(y, X2.values).fit(disp=0, maxiter=300)
            al = float(res.params[-1]); names = list(X2.columns)
            ok = al > 1e-5 and np.isfinite(res.bse).all()
            for b in ["1-5", "6-9"]:
                i = names.index(b)
                nbr.append(dict(family="Alu", origin=orig, genotype="any", k_class=kc, depth_bin=b, nb_alpha=al, nb_valid=bool(ok), rate_ratio=np.exp(res.params[i]),
                                ci_lo=np.exp(res.params[i] - 1.96 * res.bse[i]), ci_hi=np.exp(res.params[i] + 1.96 * res.bse[i])))
        except Exception as e:
            nbr.append(dict(family="Alu", origin=orig, k_class=kc, nb_valid=False, error=str(e)[:60]))
pd.DataFrame(nbr).to_csv(f"{OUT}/depth_by_k_nb_sensitivity_alu.tsv", sep="\t", index=False, float_format="%.5g")

# figure: any genotype; rows families, cols origin
COL = {"1-5": "#D55E00", "6-9": "#0072B2", "10-14": "#7F7F7F"}
fig, axes = plt.subplots(3, 2, figsize=(11, 10.5), sharey=True)
kcs = list(KCLASSES)
for i, fam in enumerate(FAMS):
    for j, orig in enumerate(["ont_only", "panel_seeded"]):
        ax = axes[i, j]
        for bi, b in enumerate(["1-5", "6-9", "10-14"]):
            d = R[(R.family == fam) & (R.origin == orig) & (R.genotype == "any") & (R.depth_bin == b)].set_index("k_class").reindex(kcs)
            d.loc[d.rate_ratio < 0.01, ["rate_ratio", "ci_lo", "ci_hi"]] = np.nan   # zero-count cells (no sites carried in that depth bin): not plotted
            xs = np.arange(5) + (bi - 1) * 0.12
            ok = d.rate_ratio.notna().values
            lo = np.clip(d.ci_lo.values, 0.05, None); hi = np.clip(d.ci_hi.values, None, 8)
            ax.errorbar(xs[ok], d.rate_ratio.values[ok], yerr=[np.maximum(d.rate_ratio.values - lo, 0)[ok], np.maximum(hi - d.rate_ratio.values, 0)[ok]], fmt="o-", color=COL[b], lw=1.6, ms=6,
                        capsize=3, label=f"depth {b} (n={npb[b]} samples)", mec="white", mew=0.8)
        ax.axhline(1, color="0.35", ls="--", lw=1)
        ax.set_yscale("log"); ax.set_ylim(0.05, 8)
        ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 5]); ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "5"])
        ns = [int(R[(R.family == fam) & (R.origin == orig) & (R.k_class == k) & (R.genotype == "any")].n_sites.iloc[0]) for k in kcs]
        ax.set_xticks(range(5)); ax.set_xticklabels([f"{k}\n({n:,} sites)" for k, n in zip(kcs, ns)], fontsize=8.5)
        ax.set_title(f"{fam}, {'ont_only (needed discovery in cohort reads)' if orig == 'ont_only' else 'panel_seeded (in assembly panel)'}", fontsize=10.5)
        ax.grid(alpha=0.25, which="both"); ax.spines[["top", "right"]].set_visible(False)
        if j == 0: ax.set_ylabel("rate ratio vs plateau depth (15+)", fontsize=10)
        if i == 2: ax.set_xlabel("k class (carriers among 908 samples)", fontsize=10)
        if i == 0 and j == 0: ax.legend(fontsize=9, loc="lower right", frameon=False)
fig.suptitle("Depth effect on carried MEI sites per sample, by number of carriers (k)\n"
             "group-adjusted Poisson GLM, 95% CI (robust); dashed line = plateau; CIs clipped to [0.05, 8]; cells with zero counts not drawn", fontsize=11.5)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f"{OUT}/depth_by_k.png", dpi=200)
