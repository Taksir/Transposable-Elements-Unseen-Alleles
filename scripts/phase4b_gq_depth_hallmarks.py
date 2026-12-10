#!/usr/bin/env python3
"""Phase 4b test c (part 2) and d.
 1. gq_summary.tsv   : GQ of carrier genotypes (final unphased VCF) at singleton sites vs common sites (needs phase4b_extract_gq.py).
 2. depth_singleton_binned_means.tsv, depth_singleton_glm.tsv : per-sample singleton counts (k908==1, autosomal, among the 908) by family vs the depth proxy
    (results/phase1/vienna_sample_depth.tsv median_dr_dv), within continental group.
 3. hallmarks_summary.tsv : insertion length, TSD and poly-A annotation of Alu/L1/SVA singleton vs common sites (site table columns ins_len, tsd_len, polya_len).
Singleton = autosomal site with exactly one carrier among the 908 ('k1_908'); 'k1_967' = one carrier among 967. Common = k908 >= 20 (carriers in the 908)."""
import os, sys, warnings
import numpy as np, pandas as pd, statsmodels.api as sm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4b_lib import *
warnings.filterwarnings("ignore")
sites, s967, in908, G = load_all()
aut = sites.autosome.values == 1
fam = sites.family.values; org = sites.origin.values
GQ = np.load(os.path.join(W4B, "gq967.npy"))   # VAF/VAF1 are "." in every record of the final VCF, so they are not used
# ---- 1. GQ
carr = G >= 1
cls = {"k1_908": aut & (sites.k908.values == 1), "k1_967": aut & (sites.k967.values == 1), "k2_908": aut & (sites.k908.values == 2),
       "k3-5_908": aut & sites.k908.between(3, 5).values, "common_k908>=20": aut & (sites.k908.values >= 20)}
rows = []
for cn, cm in cls.items():
    cc = carr.copy()
    if cn.endswith("908") or "k908" in cn: cc[:, ~in908] = False
    for f in FAMILIES + ["all"]:
        for o in ["ont_only", "panel_seeded", "all"]:
            sm_ = cm & ((fam == f) if f != "all" else True) & ((org == o) if o != "all" else True)
            for gname, gv in (("any", None), ("het", 1), ("hom", 2)):
                mm = cc & sm_[:, None] & ((G == gv) if gv else True)
                gq = GQ[mm].astype(float); gq = gq[gq >= 0]
                if len(gq) == 0: continue
                rows.append(dict(group=cn, family=f, origin=o, genotype=gname, n_sites=int(sm_.sum()), n_carrier_genotypes=int(mm.sum()), n_with_gq=len(gq),
                                 gq_mean=gq.mean(), gq_q05=np.percentile(gq, 5), gq_q25=np.percentile(gq, 25), gq_median=np.median(gq), gq_q75=np.percentile(gq, 75), gq_q95=np.percentile(gq, 95),
                                 share_gq_lt20=(gq < 20).mean(), share_gq_lt30=(gq < 30).mean(), share_gq_lt50=(gq < 50).mean(), share_gq_ge99=(gq >= 99).mean()))
pd.DataFrame(rows).to_csv(os.path.join(OUT4B, "gq_summary.tsv"), sep="\t", index=False)
# ---- 2. depth
dep = pd.read_csv(os.path.join(RES, "vienna_sample_depth.tsv"), sep="\t").set_index("sample")
sg = pd.read_csv(os.path.join(WORK, "mei_matrix_samples.tsv"), sep="\t").set_index("sample")
s908 = [s for s, k in zip(s967, in908) if k]
cols = np.where(in908)[0]
k1 = aut & (sites.k908.values == 1)
bins = [0, 5, 9, 14, 19, 29, 1e9]; blabs = ["1-5", "6-9", "10-14", "15-19", "20-29", "30+"]
rows = []; glm = []
for f in FAMILIES + ["all"]:
    for o in ["all", "ont_only", "panel_seeded"]:
        sm_ = k1 & ((fam == f) if f != "all" else True) & ((org == o) if o != "all" else True)
        cnt = (carr[sm_][:, cols]).sum(0)
        df = pd.DataFrame(dict(sample=s908, n_singletons=cnt)); df["depth"] = dep.loc[s908, "median_dr_dv"].values.astype(float); df["group"] = sg.loc[s908, "super_pop"].values
        df["bin"] = pd.cut(df.depth, bins, labels=blabs)
        for gname, g in [("ALL", df)] + [(k, v) for k, v in df.groupby("group")]:
            for b, gb in g.groupby("bin", observed=True):
                rows.append(dict(family=f, origin=o, group=gname, depth_bin=b, n_samples=len(gb), mean_singletons=gb.n_singletons.mean(), sd=gb.n_singletons.std(), median_depth=gb.depth.median()))
        X = pd.get_dummies(df.group, drop_first=True).astype(float); X["log_depth"] = np.log(df.depth); X = sm.add_constant(X)
        Xb = pd.get_dummies(df.group, drop_first=True).astype(float)
        for b in blabs[:-1]: Xb["bin_" + b] = (df.bin == b).astype(float)
        Xb = sm.add_constant(Xb)
        for mname, XX, keep in (("log_depth", X, ["log_depth"]), ("depth_bins_ref30+", Xb, [c for c in Xb.columns if c.startswith("bin_")])):
            y = df.n_singletons.values
            pf = sm.GLM(y, XX, family=sm.families.Poisson()).fit(cov_type="HC1")
            pdisp = ((y - pf.mu) ** 2 / pf.mu).sum() / (len(y) - XX.shape[1])
            for k in keep:
                glm.append(dict(family=f, origin=o, model=mname, fit="poisson_robustHC1", term=k, coef=pf.params[k], se=pf.bse[k], ci_lo=pf.conf_int().loc[k, 0], ci_hi=pf.conf_int().loc[k, 1],
                                rate_ratio=np.exp(pf.params[k]), rr_lo=np.exp(pf.conf_int().loc[k, 0]), rr_hi=np.exp(pf.conf_int().loc[k, 1]), pvalue=pf.pvalues[k], pearson_dispersion=pdisp, n=len(y)))
            try:
                nb = sm.NegativeBinomial(y, XX).fit(disp=0, maxiter=200)
                ok = np.isfinite(nb.bse).all() and nb.params["alpha"] > 1e-5
                if ok:
                    for k in keep:
                        glm.append(dict(family=f, origin=o, model=mname, fit="negbin_ML", term=k, coef=nb.params[k], se=nb.bse[k], ci_lo=nb.conf_int().loc[k, 0], ci_hi=nb.conf_int().loc[k, 1],
                                        rate_ratio=np.exp(nb.params[k]), rr_lo=np.exp(nb.conf_int().loc[k, 0]), rr_hi=np.exp(nb.conf_int().loc[k, 1]), pvalue=nb.pvalues[k], pearson_dispersion=nb.params["alpha"], n=len(y)))
            except Exception as e:
                print("NB failed", f, o, mname, e)
pd.DataFrame(rows).to_csv(os.path.join(OUT4B, "depth_singleton_binned_means.tsv"), sep="\t", index=False)
pd.DataFrame(glm).to_csv(os.path.join(OUT4B, "depth_singleton_glm.tsv"), sep="\t", index=False)
# ---- 3. hallmarks
sites["tsd"] = pd.to_numeric(sites.tsd_len, errors="coerce"); sites["polya"] = pd.to_numeric(sites.polya_len, errors="coerce")
rows = []
for cn in ("k1_908", "k1_967", "k2_908", "k3-5_908", "common_k908>=20"):
    for f in FAMILIES:
        for o in ["ont_only", "panel_seeded", "all"]:
            sm_ = cls[cn] & (fam == f) & ((org == o) if o != "all" else True)
            d = sites[sm_]
            if len(d) == 0: continue
            r = dict(group=cn, family=f, origin=o, n_sites=len(d))
            for q in (5, 25, 50, 75, 95): r[f"ins_len_q{q:02d}"] = float(np.percentile(d.ins_len, q))
            if f == "Alu":
                for lo, hi in ((250, 350),): r["share_ins_len_250_350"] = ((d.ins_len >= lo) & (d.ins_len <= hi)).mean()
                r["share_ins_len_lt200"] = (d.ins_len < 200).mean(); r["share_ins_len_gt400"] = (d.ins_len > 400).mean()
            r["share_tsd_annotated"] = d.tsd.notna().mean(); r["tsd_len_median"] = d.tsd.median(); r["share_tsd_ge10"] = (d.tsd >= 10).mean()
            r["share_polya_annotated"] = d.polya.notna().mean(); r["polya_len_median"] = d.polya.median(); r["share_polya_ge10"] = (d.polya >= 10).mean()
            r["share_tsd_and_polya"] = (d.tsd.notna() & d.polya.notna()).mean(); r["share_not_canonical"] = d.not_canonical.astype(float).mean()
            r["share_strand_plus_or_minus"] = d.strand.isin(["+", "-"]).mean(); r["perc_resolved_median"] = d.perc_resolved.median()
            rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(OUT4B, "hallmarks_summary.tsv"), sep="\t", index=False)
print("done")
