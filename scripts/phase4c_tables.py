#!/usr/bin/env python3
"""Phase 4c task 4: tables from work/phase4c/threeway_cells.tsv.gz.
Outputs (results/phase4c): three_way_per_sample.tsv (clean rows: sample, depth proxy, family, ac_class, hethom, counts), three_way_pooled.tsv
(pooled by stratum with sample-bootstrap 95% intervals), private_strict.tsv, family_concordance.tsv.
Depth groups: plateau_ge10 (samples with depth proxy >= 10, the pooled estimate for plateau depth), low_lt10 (the 3 samples with proxy < 10, pooled only for information),
all41 (NOT a cohort value: the 41 shared samples are depth-biased against the cohort). Bootstrap: 2,000 resamples of samples (with replacement) within the depth group,
ratio of summed counts; percentile interval; seed 20261210. Shares: A/B/C over N=A+B+C; g = A/(A+B); ascertainment = 1 - C/(A+B+C)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4c_lib import *
T = pd.read_csv(os.path.join(W4C, "threeway_cells.tsv.gz"), sep="\t", dtype={"site_origin": str, "site_family": str}, keep_default_na=False)
T["depth_bin"] = pd.cut(T.depth_proxy, [0, 5.5, 9.5, 14.5, 19.5, 29.5, 1e9], labels=["1-5", "6-9", "10-14", "15-19", "20-29", "30+"]).astype(str)
T["depth_group"] = np.where(T.depth_proxy >= 10, "plateau_ge10", "low_lt10")
ST = ["A", "B_missing", "B_ref", "C1", "C2"]
samples = pd.read_csv(os.path.join(REPO, "results", "phase4b", "hprc_samples.tsv"), sep="\t")["sample"].tolist()
dep = pd.read_csv(os.path.join(REPO, "results", "phase1", "vienna_sample_depth.tsv"), sep="\t").set_index("sample")["median_dr_dv"]
sdg = {s: ("plateau_ge10" if dep[s] >= 10 else "low_lt10") for s in samples}
sbin = dict(zip(*[pd.cut(dep[samples], [0, 5.5, 9.5, 14.5, 19.5, 29.5, 1e9], labels=["1-5", "6-9", "10-14", "15-19", "20-29", "30+"]).astype(str).index, pd.cut(dep[samples], [0, 5.5, 9.5, 14.5, 19.5, 29.5, 1e9], labels=["1-5", "6-9", "10-14", "15-19", "20-29", "30+"]).astype(str)]))
# ---- per-sample clean table
key = ["config", "sample", "depth_proxy", "depth_bin", "in_908", "family", "ac_class", "hethom", "ambiguous"]
ps = T.groupby(key + ["status"]).size().unstack(fill_value=0).reindex(columns=ST, fill_value=0).reset_index()
ps.columns = [c if c not in ST else "n_" + c for c in ps.columns]
ps = ps.rename(columns={"n_A": "nA", "n_B_missing": "nB_missing", "n_B_ref": "nB_ref", "n_C1": "nC1", "n_C2": "nC2"}).sort_values(["config", "family", "sample", "ac_class", "hethom"])
ps.to_csv(os.path.join(OUT4C, "three_way_per_sample.tsv"), sep="\t", index=False)
# ---- pooled with bootstrap
rng = np.random.default_rng(20261210); NB = 2000
def est(M):
    """M: (..., 5) counts [A,Bm,Br,C1,C2] -> dict of A_share, C_share, g, asc."""
    A, Bm, Br, C1, C2 = [M[..., i] for i in range(5)]
    N = M.sum(-1); AB = A + Bm + Br
    with np.errstate(divide="ignore", invalid="ignore"):
        return dict(A=A / N, C=(C1 + C2) / N, g=A / AB, asc=AB / N)
def pooled(cells, samp, strata, cfg, flt, dg):
    """cells: DataFrame subset (already filtered). samp: list of samples in the depth group. strata: list of columns."""
    S = len(samp); sidx = {s: i for i, s in enumerate(samp)}
    if S == 0 or len(cells) == 0: return []
    g = cells.groupby(strata + ["sample", "status"]).size().unstack(fill_value=0).reindex(columns=ST, fill_value=0)
    draws = rng.integers(0, S, size=(NB, S)); Wm = np.zeros((NB, S))
    for b in range(NB): Wm[b] = np.bincount(draws[b], minlength=S)
    rows = []
    for k, gg in g.groupby(level=list(range(len(strata)))):
        k = k if isinstance(k, tuple) else (k,)
        M = np.zeros((S, 5))
        for (ix, row) in gg.iterrows():
            M[sidx[ix[-1]]] = row.values
        tot = M.sum(0); point = est(tot)
        bt = est(Wm @ M)
        r = dict(config=cfg, filter=flt, depth_group=dg, stratum="x".join(strata), **{c: v for c, v in zip(strata, k)}, n_samples=S, nA=int(tot[0]), nB_missing=int(tot[1]), nB_ref=int(tot[2]), nC1=int(tot[3]), nC2=int(tot[4]), N=int(tot.sum()))
        for nm, lab in [("A", "A_share"), ("C", "C_share"), ("g", "g"), ("asc", "ascertainment")]:
            r[lab] = point[nm]
            ok = np.isfinite(bt[nm])
            r[lab + "_lo"], r[lab + "_hi"] = (np.percentile(bt[nm][ok], [2.5, 97.5]) if ok.sum() > 100 else (np.nan, np.nan))
        r["B_share"] = (tot[1] + tot[2]) / tot.sum(); r["C1_share"] = tot[3] / tot.sum(); r["C2_share"] = tot[4] / tot.sum()
        r["B_missing_share_of_B"] = tot[1] / (tot[1] + tot[2]) if tot[1] + tot[2] else np.nan
        rows.append(r)
    return rows
STRATA = [["family"], ["family", "ac_class"], ["family", "hethom"], ["family", "site_origin"], ["family", "depth_bin"]]
rows = []
for cfg in T.config.unique():
    Tc = T[T.config == cfg]
    for flt in ["all", "excl_ambiguous"]:
        Tf = Tc if flt == "all" else Tc[Tc.ambiguous == 0]
        for dg, samp in [("plateau_ge10", [s for s in samples if sdg[s] == "plateau_ge10"]), ("low_lt10", [s for s in samples if sdg[s] == "low_lt10"]), ("all41", samples)]:
            Td = Tf[Tf["sample"].isin(samp)]
            for st in STRATA:
                if st == ["family", "depth_bin"]:
                    if dg != "all41": continue
                    for b in ["1-5", "6-9", "10-14", "15-19", "20-29", "30+"]:
                        sb = [s for s in samples if sbin[s] == b]
                        rows += [dict(r, depth_group="bin_" + b) for r in pooled(Td[Td["sample"].isin(sb)], sb, ["family"], cfg, flt, dg)]
                    continue
                c = Td
                if "site_origin" in st: c = Td[Td.status.isin(["A", "B_missing", "B_ref"])]
                rows += pooled(c, samp, st, cfg, flt, dg)
            # family x ac_class x hethom for plateau only primary
            if cfg == "W200_R0.7" and dg == "plateau_ge10":
                rows += pooled(Td, samp, ["family", "ac_class", "hethom"], cfg, flt, dg)
    print(cfg, len(rows), flush=True)
P = pd.DataFrame(rows)
P["stratum"] = P["stratum"].replace({"familyxdepth_bin": "family"})
lead = ["config", "filter", "depth_group", "stratum", "family", "ac_class", "hethom", "site_origin", "depth_bin"]
P = P[[c for c in lead if c in P.columns] + [c for c in P.columns if c not in lead]]
P.to_csv(os.path.join(OUT4C, "three_way_pooled.tsv"), sep="\t", index=False)
# ---- strict private cell: HPRC allele count 1 and (no catalogue site, or matched site k967 == 1)
rows = []
for cfg in T.config.unique():
    Tc = T[(T.config == cfg) & (T.ac231 == 1)]
    for flt in ["all", "excl_ambiguous"]:
        Tf = Tc if flt == "all" else Tc[Tc.ambiguous == 0]
        for dg, samp in [("plateau_ge10", [s for s in samples if sdg[s] == "plateau_ge10"]), ("low_lt10", [s for s in samples if sdg[s] == "low_lt10"])]:
            Td = Tf[Tf["sample"].isin(samp)]
            strict = Td[Td.status.isin(["C1", "C2"]) | (Td.site_k967 == 1)]
            for lab, c in [("hprc_ac1_all", Td), ("hprc_ac1_and_site_k967_eq1_or_no_site", strict)]:
                rows += [dict(r, cell=lab) for r in pooled(c, samp, ["family"], cfg, flt, dg)]
PS = pd.DataFrame(rows); PS = PS[["cell"] + [c for c in PS.columns if c != "cell"]]
PS.to_csv(os.path.join(OUT4C, "private_strict.tsv"), sep="\t", index=False)
# ---- family concordance of matched site (A/B cells)
fc = T[(T.config == "W200_R0.7") & T.status.isin(["A", "B_missing", "B_ref"])].groupby(["family", "site_family"]).size().unstack(fill_value=0)
fc.to_csv(os.path.join(OUT4C, "family_concordance.tsv"), sep="\t")
print(P[(P.config == "W200_R0.7") & (P["filter"] == "all") & (P.depth_group == "plateau_ge10") & (P.stratum == "family")].round(3).T)
