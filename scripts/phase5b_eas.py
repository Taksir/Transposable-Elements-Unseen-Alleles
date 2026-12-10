"""Reviewer item 4: technical causes of the high EAS cohort yield for L1 and SVA (a: N50/read mass, b: flowcells, c: HPRC precision by group, d: feature comparison EAS vs AFR singletons).
Outputs results/phase5/eas_check_*.tsv. Run: python3 -I scripts/phase5b_eas.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase5_lib import *
import phase4b_lib as P4
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
SUPP = "/home/user/tp2/work/phase4d/epmc_supp/41586_2025_9290_MOESM3_ESM.xlsx"
sa = samples(); x = pd.read_excel(SUPP, sheet_name="1").rename(columns={"SAMPLE": "sample"})
sa = sa.merge(x[["sample", "FLOWCELLS", "READMASS", "N50", "COVERAGE"]], on="sample", how="left")
assert sa.N50.notna().all()
sa["n_flow"] = sa.FLOWCELLS.astype(str).str.split().str.len()
sa["fc_prefix"] = sa.FLOWCELLS.astype(str).str.split().str[0].str[:3]
sp = sa.super_pop.values
# per-genome singleton counts (cohort K = 1, all origins) per family
u = {}
for fam in FAM:
    M = cell(fam, "all"); K = np.asarray(M.sum(1)).ravel().astype(int)
    u[fam] = np.asarray(M[np.nonzero(K == 1)[0]].sum(0)).ravel()
    sa["u_" + fam] = u[fam]
out = []
# (a) read length and depth by group
for g in GROUPS5:
    s = sa[sa.super_pop == g]
    out.append(dict(part="a_group_summary", group=g, n=len(s), N50_median=s.N50.median(), N50_q25=s.N50.quantile(.25), N50_q75=s.N50.quantile(.75),
                    coverage_median=s.COVERAGE.median(), proxy_median=s.depth.median(), n_flowcells_mean=s.n_flow.mean(),
                    **{f"u_{f}_mean": s["u_" + f].mean() for f in FAM}))
pd.DataFrame(out).round(3).to_csv(os.path.join(OUT5, "eas_check_a_group_summary.tsv"), sep="\t", index=False)
# Poisson GLM: u ~ group + log(depth proxy) [+ log N50 + n_flow + flowcell prefix]
rows = []
sa["ldepth"] = np.log(sa.depth); sa["lN50"] = np.log(sa.N50); sa["grp"] = pd.Categorical(sa.super_pop, categories=["AFR", "AMR", "EAS", "EUR", "SAS"])
for fam in FAM:
    for name, rhs in (("group", "C(grp)"), ("group+depth", "C(grp)+ldepth"), ("group+depth+N50", "C(grp)+ldepth+lN50"), ("group+depth+N50+nflow", "C(grp)+ldepth+lN50+n_flow"),
                      ("group+depth+N50+flowcell_prefix", "C(grp)+ldepth+lN50+C(fc_prefix)")):
        m = smf.glm(f"u_{fam} ~ {rhs}", data=sa, family=sm.families.Poisson()).fit(cov_type="HC1")
        r = dict(part="a_glm_EAS_vs_AFR", family=fam, model=name)
        for g in ("EAS", "AMR", "EUR", "SAS"):
            r[f"rate_ratio_{g}_vs_AFR"] = float(np.exp(m.params[f"C(grp)[T.{g}]"]))
        lo, hi = np.exp(m.conf_int().loc["C(grp)[T.EAS]"].values); r["EAS_lo"], r["EAS_hi"] = lo, hi
        for t in ("ldepth", "lN50", "n_flow"):
            if t in m.params: r["coef_" + t] = float(m.params[t])
        rows.append(r)
pd.DataFrame(rows).round(3).to_csv(os.path.join(OUT5, "eas_check_a_glm.tsv"), sep="\t", index=False)
# (b) flowcell prefix by group and singleton mean by prefix within EAS / overall
ct = pd.crosstab(sa.super_pop, sa.fc_prefix); chi = stats.chi2_contingency(ct)
ct.to_csv(os.path.join(OUT5, "eas_check_b_flowcell_prefix_by_group.tsv"), sep="\t")
rows = []
for fam in FAM:
    for p, s in sa.groupby("fc_prefix"):
        rows.append(dict(family=fam, fc_prefix=p, n=len(s), n_EAS=int((s.super_pop == "EAS").sum()), mean_u=s["u_" + fam].mean(), mean_u_EAS=s[s.super_pop == "EAS"]["u_" + fam].mean() if (s.super_pop == "EAS").any() else np.nan,
                         mean_u_AFR=s[s.super_pop == "AFR"]["u_" + fam].mean() if (s.super_pop == "AFR").any() else np.nan, chi2_prefix_by_group_p=chi[1]))
pd.DataFrame(rows).round(3).to_csv(os.path.join(OUT5, "eas_check_b_flowcell_prefix_yield.tsv"), sep="\t", index=False)
# (c) HPRC precision of k=1 carrier cells by group (phase 4b cells, W200_R0.7)
cells = pd.read_pickle(os.path.join(P4.W4B, "hprc_cells.pkl"))
cells = cells[(cells.in908 == 1) & (cells.cell_type == "carrier") & (cells.k908 == 1)]
grp = dict(zip(sa["sample"], sa.super_pop)); cells["group"] = cells["sample"].map(grp)
rows = []
for fam in FAM:
    for origin in ("all", "ont_only"):
        c = cells[(cells.family == fam) & ((cells.origin == origin) | (origin == "all"))]
        c = c[~c["miss_W200_R0.7"] | c["hit_W200_R0.7"]]
        for g in GROUPS5 + ["ALL"]:
            s = c if g == "ALL" else c[c.group == g]
            n = len(s); h = int(s["hit_W200_R0.7"].sum()); lo, hi = P4.wilson(h, n) if n else (np.nan, np.nan)
            rows.append(dict(family=fam, origin=origin, group=g, n_hprc_samples=s["sample"].nunique(), n_cells=n, n_hit=h, share=h / n if n else np.nan, wilson_lo=lo, wilson_hi=hi))
pd.DataFrame(rows).round(3).to_csv(os.path.join(OUT5, "eas_check_c_hprc_precision_by_group.tsv"), sep="\t", index=False)
# (d) features of singleton loci (site level, k908 = 1) carried by EAS vs AFR
sites, s967, in908, G = P4.load_all()
ix = {s: i for i, s in enumerate(s967)}
carr = G >= 1
rows = []
for fam in ("L1", "SVA", "Alu"):
    base = (sites.family.values == fam) & (sites.k908.values == 1) & (sites.autosome.values == 1)
    for origin in ("all", "ont_only"):
        sel = base & ((sites.origin.values == origin) | (origin == "all"))
        who = {}
        for g in ("EAS", "AFR"):
            cols = np.array([ix[s] for s in sa["sample"][sa.super_pop == g]])
            who[g] = sel & carr[:, cols].any(1)
        A, B = sites[who["EAS"]], sites[who["AFR"]]
        def q(v, name, f):
            return dict(family=fam, origin=origin, feature=name, EAS=f(A[v]), AFR=f(B[v]), EAS_n=len(A), AFR_n=len(B))
        for col in ("ins_len", "alt_minus_ref", "polya_len", "tsd_len", "perc_resolved"):
            a, b = pd.to_numeric(A[col], errors="coerce").dropna(), pd.to_numeric(B[col], errors="coerce").dropna()
            p = stats.mannwhitneyu(a, b).pvalue if len(a) > 5 and len(b) > 5 else np.nan
            rows.append(dict(family=fam, origin=origin, feature=col + " median (IQR)", EAS=f"{a.median():.0f} ({a.quantile(.25):.0f}-{a.quantile(.75):.0f})", AFR=f"{b.median():.0f} ({b.quantile(.25):.0f}-{b.quantile(.75):.0f})", EAS_n=len(A), AFR_n=len(B), p=p))
        def share(name, fa, fb):
            a, b = fa(A), fb(B); ta = np.array([a.sum(), len(A) - a.sum()]); tb = np.array([b.sum(), len(B) - b.sum()])
            p = stats.fisher_exact([ta, tb])[1] if min(len(A), len(B)) else np.nan
            rows.append(dict(family=fam, origin=origin, feature=name, EAS=f"{a.mean():.3f}", AFR=f"{b.mean():.3f}", EAS_n=len(A), AFR_n=len(B), p=p))
        f = lambda cond: (lambda d: cond(d).values)
        share("share ins_len < 1000 (5' truncated, L1/SVA)", f(lambda d: d.ins_len < 1000), f(lambda d: d.ins_len < 1000))
        share("share ins_len < 300", f(lambda d: d.ins_len < 300), f(lambda d: d.ins_len < 300))
        share("share not_canonical", f(lambda d: d.not_canonical == 1), f(lambda d: d.not_canonical == 1))
        share("share TSD present", f(lambda d: d.tsd_len.notna()), f(lambda d: d.tsd_len.notna()))
        share("share polyA present", f(lambda d: d.polya_len.notna()), f(lambda d: d.polya_len.notna()))
        share("share perc_resolved < 90", f(lambda d: d.perc_resolved < 90), f(lambda d: d.perc_resolved < 90))
        share("share itype != solo", f(lambda d: d.itype != "solo"), f(lambda d: d.itype != "solo"))
        share("share origin ont_only", f(lambda d: d.origin == "ont_only"), f(lambda d: d.origin == "ont_only"))
        share("share f_missing > 0.01", f(lambda d: d.f_missing > 0.01), f(lambda d: d.f_missing > 0.01))
        share("share with hom carrier (ac_hom>0)", f(lambda d: d.ac_hom > 0), f(lambda d: d.ac_hom > 0))
        for col in ("repeat_bkp", "conformation"):
            tops = pd.concat([A[col], B[col]]).astype(str).str.split(",").str[1 if col == "repeat_bkp" else 0].value_counts().index[:6]
            for tname in tops:
                ga = lambda d, t=tname: d[col].astype(str).str.split(",").str[1 if col == "repeat_bkp" else 0] == t
                share(f"{col}: {tname}", f(ga), f(ga))
pd.DataFrame(rows).to_csv(os.path.join(OUT5, "eas_check_d_singleton_features.tsv"), sep="\t", index=False)
print("done")
