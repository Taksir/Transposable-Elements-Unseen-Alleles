#!/usr/bin/env python3
"""Phase 1b task F: per-sample MEI counts versus the depth proxy (median DR+DV from Sniffles), 908 unrelated, autosomal sites.
Classes: het (dosage==1), hom (dosage==2), singleton (autosomal site carried by exactly one of the 908, this sample).
Models per family x class: (A) NB GLM (log link) count ~ continental group + depth bin (reference bin 30+);
(B) NB GLM count ~ continental group + log(depth). NB dispersion alpha by ML (statsmodels NegativeBinomial), then GLM with that alpha
for the coefficient table; if ML fails, Poisson with HC1-robust SE is reported (model column says which)."""
import os, sys, warnings
import numpy as np, pandas as pd
from scipy import sparse, stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R1B = os.path.join(REPO, "results", "phase1b")
ms = pd.read_csv(os.path.join(WORK, "mei_matrix_sites.tsv"), sep="\t", dtype={"chrom": str})
sm_ = pd.read_csv(os.path.join(WORK, "mei_matrix_samples.tsv"), sep="\t")
D = sparse.load_npz(os.path.join(WORK, "mei_dosage_sites_x_samples.npz")).toarray()
dep = pd.read_csv(os.path.join(RES, "vienna_sample_depth.tsv"), sep="\t").set_index("sample")
auto = ms["autosome"].values == 1
k = (D[auto] >= 1).sum(1)
Da = D[auto]; fam = ms["family"].values[auto]
rows = []
for j, s in enumerate(sm_["sample"]):
    for f in FAMILIES:
        fm = fam == f
        col = Da[fm, j]
        sing = ((col >= 1) & (k[fm] == 1)).sum()
        rows.append((s, sm_["super_pop"][j], f, int((col == 1).sum()), int((col == 2).sum()), int((col >= 1).sum()), int(sing)))
c = pd.DataFrame(rows, columns=["sample", "group", "family", "het", "hom", "carried", "singleton"])
c["depth_proxy"] = c["sample"].map(dep["median_dr_dv"])
print("samples without depth:", c[c.depth_proxy.isna()]["sample"].nunique())
edges = [0, 6, 10, 15, 20, 30, np.inf]; labels = ["1-5", "6-9", "10-14", "15-19", "20-29", "30+"]
c["depth_bin"] = pd.cut(c["depth_proxy"], edges, right=False, labels=labels)
q = pd.read_csv(os.path.join(WORK, "per_sample_gt_quality.tsv"), sep="\t").set_index("sample")
c["gt_missing_rate"] = c["sample"].map(q["gt_missing_rate"]); c["mean_gq_called"] = c["sample"].map(q["mean_gq_called"])
c.to_csv(os.path.join(R1B, "per_sample_mei_counts.tsv"), sep="\t", index=False)

long = c.melt(id_vars=["sample", "group", "family", "depth_proxy", "depth_bin"], value_vars=["het", "hom", "singleton"], var_name="class", value_name="count")
bm = long.groupby(["family", "class", "group", "depth_bin"], observed=True)["count"].agg(n_samples="size", mean_count="mean", sd_count="std").reset_index()
bm.to_csv(os.path.join(R1B, "depth_binned_means.tsv"), sep="\t", index=False, float_format="%.4f")
bm_all = long.assign(group="ALL").groupby(["family", "class", "group", "depth_bin"], observed=True)["count"].agg(n_samples="size", mean_count="mean", sd_count="std").reset_index()
pd.concat([bm_all, bm]).to_csv(os.path.join(R1B, "depth_binned_means.tsv"), sep="\t", index=False, float_format="%.4f")

coefs = []
for f in FAMILIES:
    for cl in ["het", "hom", "singleton"]:
        d = long[(long.family == f) & (long["class"] == cl)].dropna(subset=["depth_proxy"]).copy()
        d["ld"] = np.log(d["depth_proxy"])
        d["depth_bin"] = pd.Categorical(d["depth_bin"].astype(str), categories=["30+", "20-29", "15-19", "10-14", "6-9", "1-5"])
        for mname, formula in [("A_bins", "count ~ C(group) + C(depth_bin)"), ("B_logdepth", "count ~ C(group) + ld")]:
            try:
                nb = smf.negativebinomial(formula, d).fit(disp=0, maxiter=200)
                alpha = float(nb.params["alpha"]); res = nb; fam_used = "NB_ML"
                if alpha < 1e-5 or not np.isfinite(nb.bse).all():
                    raise ValueError("alpha at boundary (%.2g): Poisson" % alpha)
                names = [n for n in nb.params.index if n != "alpha"]
                for n in names:
                    coefs.append((f, cl, mname, fam_used, n, nb.params[n], nb.bse[n], nb.pvalues[n], alpha, len(d), float(nb.llf)))
            except Exception as e:
                po = smf.glm(formula, d, family=sm.families.Poisson()).fit(cov_type="HC1")
                for n in po.params.index:
                    coefs.append((f, cl, mname, "Poisson_robust (%s)" % str(e)[:60], n, po.params[n], po.bse[n], po.pvalues[n], np.nan, len(d), float(po.llf)))
cf = pd.DataFrame(coefs, columns=["family", "class", "model", "fit", "term", "coef_log_scale", "se", "p", "nb_alpha", "n_samples", "loglik"])
cf["rate_ratio"] = np.exp(cf["coef_log_scale"])
cf.to_csv(os.path.join(R1B, "depth_glm_coefficients.tsv"), sep="\t", index=False, float_format="%.5g")
print(cf[cf.term.str.contains("depth_bin|ld")].to_string())

# low-depth samples vs group median
low = ["HG01308", "HG01600", "NA19676"]
lr = []
for s in low:
    for f in FAMILIES:
        r = c[(c["sample"] == s) & (c.family == f)].iloc[0]
        gm = c[(c.group == r.group) & (c.family == f)]
        for cl in ["het", "hom", "carried", "singleton"]:
            lr.append((s, r.group, f, cl, int(r[cl]), float(gm[cl].median()), float(r[cl] / gm[cl].median()) if gm[cl].median() else np.nan,
                       float(gm[cl].min()), float(r.depth_proxy), r.gt_missing_rate, r.mean_gq_called, len(gm)))
pd.DataFrame(lr, columns=["sample", "group", "family", "class", "count", "group_median", "ratio_to_group_median", "group_min", "depth_proxy",
                          "gt_missing_rate", "mean_gq_called", "n_in_group"]).to_csv(os.path.join(R1B, "low_depth_samples.tsv"), sep="\t", index=False, float_format="%.4f")

# depth proxy vs genotyping quality
qd = c[c.family == "Alu"][["sample", "depth_proxy", "gt_missing_rate", "mean_gq_called"]].dropna()
cr = []
for v in ["gt_missing_rate", "mean_gq_called"]:
    for nm, sub in [("all_908", qd), ("excluding_3_low_depth_samples", qd[~qd["sample"].isin(low)])]:
        sr = stats.spearmanr(sub.depth_proxy, sub[v]); pr = stats.pearsonr(sub.depth_proxy, sub[v])
        cr.append((v, nm, len(sub), sr.statistic, sr.pvalue, pr.statistic, pr.pvalue))
pd.DataFrame(cr, columns=["quality_metric", "subset", "n", "spearman_rho", "spearman_p", "pearson_r", "pearson_p"]).to_csv(
    os.path.join(R1B, "depth_proxy_vs_genotype_quality.tsv"), sep="\t", index=False, float_format="%.4g")
print(pd.read_csv(os.path.join(R1B, "depth_proxy_vs_genotype_quality.tsv"), sep="\t"))

# figure
pal = {"AFR": "#E69F00", "AMR": "#009E73", "EAS": "#0072B2", "EUR": "#CC79A7", "SAS": "#D55E00"}
fig, axes = plt.subplots(3, 3, figsize=(13, 10), sharex=True)
rng = np.random.default_rng(1)
for i, f in enumerate(FAMILIES):
    for j, cl in enumerate(["het", "hom", "singleton"]):
        ax = axes[i, j]
        d = long[(long.family == f) & (long["class"] == cl)].dropna(subset=["depth_proxy"])
        for g in SUPERPOPS:
            x = d[d.group == g]
            ax.scatter(x.depth_proxy * np.exp(rng.normal(0, 0.03, len(x))), x["count"], s=7, alpha=0.55, color=pal[g], label=g, linewidths=0)
        for s in low:
            x = d[d["sample"] == s]
            ax.scatter(x.depth_proxy, x["count"], s=45, facecolors="none", edgecolors="k", linewidths=1.0)
        ax.set_xscale("log"); ax.set_title(f"{f}, {cl}", fontsize=11)
        ax.grid(alpha=0.25)
        if j == 0: ax.set_ylabel("MEIs per sample (count)", fontsize=10)
        if i == 2: ax.set_xlabel("depth proxy (median DR+DV, log scale)", fontsize=10)
axes[0, 0].legend(title="group", fontsize=8, markerscale=2, loc="best")
fig.suptitle("MEI counts per sample vs depth proxy (908 unrelated, autosomes); circled: HG01308, HG01600, NA19676", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(R1B, "depth_vs_counts.png"), dpi=130)
