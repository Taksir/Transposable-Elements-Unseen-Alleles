#!/usr/bin/env python3
"""Phase 4d task 3: the weak class = ont_only sites with k908 > 5 (HPRC precision Alu 0.79 vs 0.97 at k 1-5; transmission 47/126).
Counts by family and k class, site features (hom share, length, SVAN fields, distance to nearest other catalogue site, f_missing),
per-site HPRC match rate (re-using /home/user/tp2/work/phase4b/hprc_cells.pkl, primary config W200_R0.7, 908 definition) split by feature,
and a site-clustered logistic regression of cell hits on the features."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4d_lib import *
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4b_lib import load_all, wilson, W4B
sites, s967, in908, G = load_all()
aut = sites.autosome.values == 1
carr = G >= 0
cell = pd.read_pickle(os.path.join(W4B, "hprc_cells.pkl"))
# rebuild site index of cells exactly as phase4b_hprc_precision.py did
hs = open(os.path.join(W4B, "hprc_shared_samples.txt")).read().split()
import re
panel44 = {s for s in vcf_samples(os.path.join(VIENNA, "giggles-panel-biallelic.vcf.gz")) if re.fullmatch(r"(HG|NA)\d+", s)}
samp = [s for s in hs if s not in panel44]; ix967 = {s: i for i, s in enumerate(s967)}
sc = np.array([ix967[s] for s in samp])
Dh = G[:, sc]
si, sj = np.where(aut[:, None] & (Dh >= 0))
assert len(si) == len(cell)
assert (sites.family.values[si] == cell.family.values).all() and (sites.k908.values[si] == cell.k908.values).all() and (Dh[si, sj] == cell.dosage.values).all()
cell["site"] = si

for c in ["tsd_len", "polya_len", "perc_resolved", "f_missing", "alt_minus_ref", "not_canonical"]:
    sites[c] = pd.to_numeric(sites[c], errors="coerce")
# per-site features (908 matrix)
from scipy import sparse
Dm = sparse.load_npz(os.path.join(WORK, "mei_dosage_sites_x_samples.npz")).toarray().astype(np.int8)
sites["n_hom908"] = (Dm == 2).sum(1); sites["n_car908"] = (Dm >= 1).sum(1)
sites["hom_share"] = sites.n_hom908 / sites.n_car908.clip(lower=1)
sites["kclass"] = np.select([sites.k908 == 1, sites.k908 == 2, sites.k908.between(3, 5), sites.k908.between(6, 20), sites.k908 > 20], ["k1", "k2", "k3-5", "k6-20", "k>20"], "k0")
# distance to nearest other catalogue site (CHM13 POS, same chromosome, any family) and nearest same-family
sites["dist_any"] = np.nan; sites["dist_same_fam"] = np.nan
for ch, g in sites.groupby("chrom"):
    p = g.pos.values; o = np.argsort(p, kind="stable"); ps = p[o]
    d = np.full(len(p), np.inf)
    if len(p) > 1:
        dl = np.r_[np.inf, np.diff(ps)]; dr = np.r_[np.diff(ps), np.inf]; d[o] = np.minimum(dl, dr)
    sites.loc[g.index, "dist_any"] = d
    for f, gf in g.groupby("family"):
        p = gf.pos.values; o = np.argsort(p, kind="stable"); ps = p[o]; d = np.full(len(p), np.inf)
        if len(p) > 1:
            dl = np.r_[np.inf, np.diff(ps)]; dr = np.r_[np.diff(ps), np.inf]; d[o] = np.minimum(dl, dr)
        sites.loc[gf.index, "dist_same_fam"] = d
# note: identical POS (669 sites share a position with another) give distance 0
for c in ["repeat_bkp", "nested_fam"]:
    sites[c + "_present"] = sites[c].notna() & (sites[c].astype(str).str.strip() != "")
sites["tsd_present"] = sites.tsd_len.notna(); sites["polya_present"] = sites.polya_len.notna()
sites["ins_len_bin"] = np.nan

A = sites[aut & (sites.k908 > 5)]
# 1. counts
cnt = A.groupby(["family", "origin", "kclass"]).size().rename("n_sites").reset_index()
cnt.to_csv(f"{OUT}/weak_class_counts.tsv", sep="\t", index=False)
print(cnt.to_string())

# 2. feature summaries: ont_only vs panel_seeded, k>5, per family, kclass
def q(s): return pd.Series(dict(median=s.median(), q25=s.quantile(.25), q75=s.quantile(.75)))
rows = []
for (fam, org, kc), g in A.groupby(["family", "origin", "kclass"]):
    r = dict(family=fam, origin=org, k_class=kc, n_sites=len(g), hom_share_sites_with_hom=(g.n_hom908 > 0).mean(), mean_hom_share=g.hom_share.mean(),
             ins_len_median=g.alt_minus_ref.median(), ins_len_q25=g.alt_minus_ref.quantile(.25), ins_len_q75=g.alt_minus_ref.quantile(.75),
             share_repeat_bkp=g.repeat_bkp_present.mean(), share_nested_fam=g.nested_fam_present.mean(), share_not_canonical=g.not_canonical.mean(),
             perc_resolved_median=g.perc_resolved.median(), share_perc_resolved_lt90=(g.perc_resolved < 90).mean(), share_tsd_present=g.tsd_present.mean(), tsd_len_median=g.tsd_len.median(),
             share_polya_present=g.polya_present.mean(), polya_len_median=g.polya_len.median(), f_missing_mean=g.f_missing.mean(), f_missing_median=g.f_missing.median(),
             dist_any_median=g.dist_any.median(), share_other_site_within_500bp=(g.dist_any <= 500).mean(), share_other_site_within_50bp=(g.dist_any <= 50).mean(),
             share_same_family_within_500bp=(g.dist_same_fam <= 500).mean(), median_k908=g.k908.median())
    rows.append(r)
F = pd.DataFrame(rows); F.to_csv(f"{OUT}/weak_class_features.tsv", sep="\t", index=False, float_format="%.4g")
print(F.T.to_string())

# 3. per-site match rate split by features
C = cell[(cell.cell_type == "carrier") & cell.in908 & (cell.k908 > 5) & (~cell["miss_W200_R0.7"])].copy()
C["hit"] = C["hit_W200_R0.7"].astype(int)
C = C.merge(sites[["dist_any", "dist_same_fam", "hom_share", "alt_minus_ref", "f_missing", "perc_resolved", "tsd_len", "polya_len", "not_canonical", "repeat_bkp_present",
                   "nested_fam_present", "tsd_present", "polya_present", "kclass"]], left_on="site", right_index=True)
C["is_hom_cell"] = (C.dosage == 2)
persite = C.groupby("site").hit.agg(["sum", "count"]).rename(columns={"sum": "n_hit", "count": "n_cells"})
persite = persite.join(sites[["id", "family", "origin", "k908", "kclass"]])
persite["match_rate"] = persite.n_hit / persite.n_cells
persite.to_csv(f"{OUT}/weak_class_per_site_match.tsv.gz", sep="\t")
def split_defs(d):
    return {
        "genotype_of_cell": d.is_hom_cell.map({True: "hom", False: "het"}),
        "ins_len": pd.cut(d.alt_minus_ref, [0, 250, 300, 330, 400, 1e9], labels=["<=250", "250-300", "300-330", "330-400", ">400"]).astype(str),
        "hom_share_of_site": pd.cut(d.hom_share, [-.01, 0, .1, .3, 1.01], labels=["0", "0-0.1", "0.1-0.3", ">0.3"]).astype(str),
        "f_missing": pd.cut(d.f_missing, [-1, 0, 0.005, 0.02, 1], labels=["0", "0-0.005", "0.005-0.02", ">0.02"]).astype(str),
        "dist_to_nearest_other_site": pd.cut(d.dist_any, [-1, 50, 500, 5000, 50000, np.inf], labels=["<=50", "50-500", "500-5k", "5k-50k", ">50k"]).astype(str),
        "repeat_bkp": d.repeat_bkp_present.map({True: "present", False: "absent"}),
        "nested_fam": d.nested_fam_present.map({True: "present", False: "absent"}),
        "not_canonical": d.not_canonical.map({1: "yes", 0: "no"}),
        "perc_resolved": pd.cut(d.perc_resolved, [-1, 80, 95, 99, 101], labels=["<=80", "80-95", "95-99", ">99"]).astype(str),
        "tsd_len": np.where(d.tsd_len.isna(), "absent", np.where(d.tsd_len < 10, "<10", np.where(d.tsd_len <= 20, "10-20", ">20"))),
        "polya_len": np.where(d.polya_len.isna(), "absent", np.where(d.polya_len < 20, "<20", np.where(d.polya_len <= 30, "20-30", ">30"))),
        "k_class": d.kclass,
    }
rng = np.random.default_rng(77)
out = []
for fam in ["Alu", "L1", "SVA"]:
    for org in ["ont_only", "panel_seeded"]:
        d = C[(C.family == fam) & (C.origin == org)]
        if len(d) == 0: continue
        sd = split_defs(d)
        for feat, lab in sd.items():
            lab = pd.Series(np.asarray(lab), index=d.index).astype(str).fillna("missing")
            for lv in sorted(lab.unique()):
                dd = d[lab == lv]
                if len(dd) < 20: continue
                g = dd.groupby("site").hit.agg(["sum", "count"]); s = g["sum"].values; c = g["count"].values
                est = []
                for _ in range(300):
                    ib = rng.integers(0, len(g), len(g)); est.append(s[ib].sum() / c[ib].sum())
                out.append(dict(family=fam, origin=org, feature=feat, level=lv, n_sites=len(g), n_cells=len(dd), n_hit=int(dd.hit.sum()), match_rate=dd.hit.mean(),
                                site_bootstrap_lo=np.percentile(est, 2.5), site_bootstrap_hi=np.percentile(est, 97.5)))
M = pd.DataFrame(out); M.to_csv(f"{OUT}/weak_class_match_by_feature.tsv", sep="\t", index=False, float_format="%.4g")
print(M[(M.family == "Alu") & (M.origin == "ont_only")].to_string())

# 4. regression: Alu ont_only k>5 cells, hit ~ features, site-clustered SE
import statsmodels.formula.api as smf
reg = []
for fam, org in [("Alu", "ont_only"), ("Alu", "panel_seeded"), ("L1", "ont_only"), ("SVA", "ont_only")]:
    d = C[(C.family == fam) & (C.origin == org)].copy()
    d["log_len"] = np.log(d.alt_minus_ref); d["log_dist"] = np.log10(d.dist_any.clip(lower=1).replace(np.inf, 1e8)); d["log_k"] = np.log10(d.k908)
    d["not_canon"] = d.not_canonical.astype(float); d["repeat_bkp_p"] = d.repeat_bkp_present.astype(float); d["nested_p"] = d.nested_fam_present.astype(float)
    d["tsd_p"] = d.tsd_present.astype(float); d["f_miss_pct"] = d.f_missing * 100; d["perc_res"] = d.perc_resolved / 10; d["hom_cell"] = d.is_hom_cell.astype(float)
    form = "hit ~ log_len + hom_share + hom_cell + f_miss_pct + log_dist + perc_res + not_canon + repeat_bkp_p + tsd_p + log_k"
    try:
        r = smf.logit(form, d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": d.site.values})
        for t in r.params.index:
            reg.append(dict(family=fam, origin=org, term=t, coef_logit=r.params[t], se_site_clustered=r.bse[t], p=r.pvalues[t], odds_ratio=np.exp(r.params[t]), n_cells=int(r.nobs), n_sites=d.site.nunique()))
    except Exception as e:
        reg.append(dict(family=fam, origin=org, term="FAILED " + str(e)[:80]))
pd.DataFrame(reg).to_csv(f"{OUT}/weak_class_match_logit.tsv", sep="\t", index=False, float_format="%.4g")
print(pd.DataFrame(reg).to_string())

# 5. does hom_share (any hom carrier at the site) account for the gap? match rate by site hom status x origin, k>5, all families
C["site_has_hom"] = np.where(C.hom_share > 0, "site has hom carrier(s)", "no hom carrier at site")
G2 = C.groupby(["family", "origin", "site_has_hom", "kclass"]).agg(n_sites=("site", "nunique"), n_cells=("hit", "size"), n_hit=("hit", "sum")).reset_index()
G2["match_rate"] = G2.n_hit / G2.n_cells
G2["wilson_lo"] = [wilson(a, b)[0] for a, b in zip(G2.n_hit, G2.n_cells)]; G2["wilson_hi"] = [wilson(a, b)[1] for a, b in zip(G2.n_hit, G2.n_cells)]
G2.to_csv(f"{OUT}/weak_class_match_by_hom_status.tsv", sep="\t", index=False, float_format="%.4g")
G3 = C.groupby(["family", "origin", "is_hom_cell"]).agg(n_cells=("hit", "size"), n_hit=("hit", "sum")).reset_index(); G3["match_rate"] = G3.n_hit / G3.n_cells
G3.to_csv(f"{OUT}/weak_class_match_by_cell_genotype.tsv", sep="\t", index=False, float_format="%.4g")
print(G2.to_string()); print(G3.to_string())
