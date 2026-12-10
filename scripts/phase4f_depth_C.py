#!/usr/bin/env python3
"""Phase 4f tasks (d) and (e): matching error m, and the uncatalogued share C by depth bin, standardised to the depth distribution of the 908.
Cells: work/phase4c/threeway_cells.tsv.gz, config W200_R0.7, filter 'all' (phase 4c definition: all cells incl. hom and one-haplotype; C = C1 + C2; share C = C/(A+B+C)).
Depth bins (proxy): 1-5, 6-9, 10-14, 15-19, 20-29, 30+. Intervals: bootstrap over samples within bin (2,000).
(d) m_common = C share at HPRC count class > 20 (alleles that are catalogued almost surely, so their C is matching/labelling error; plateau >=15 and >=10; all cells and excluding ambiguous).
    m_rare = 1 - HPRC precision at k=1 (phase 4b, ont_only, 908 definition; point and Wilson-upper). u = (C - m)/(1 - m) with C = C share at count 1 (plateau >=15 / >=10), for both ends of m.
(e) Standardisation: weights = share of the 908 in each bin. 'observed_bins_renormalised': bins with >= 3 shared samples (10-14 and up; 30+ has 4) only, weights renormalised.
    'model_filled' (count class 1 and all-count pooled only for count 1): the sparse bins (n < 3 samples: 1-5 has 2, 6-9 has 1) are filled by C_b = 1 - (1 - C_ref) * d_b, C_ref = C of the samples with proxy >= 15,
    d_b = d_bin_rel of results/phase4d/k2_model_check.tsv (ont_only k=1 rate ratio divided by the genotyping ratio of panel_seeded k>20, d_hi = 1). This fill is MODEL-BASED, not measured."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4f_lib import *
from phase4b_lib import wilson
T = pd.read_csv(os.path.join(WORK, "phase4c", "threeway_cells.tsv.gz"), sep="\t", keep_default_na=False)
T = T[T.config == "W200_R0.7"].copy()
T["C"] = T.status.isin(["C1", "C2"]).astype(int)
BINS = ["1-5", "6-9", "10-14", "15-19", "20-29", "30+"]
T["bin"] = pd.cut(T.depth_proxy, [0, 6, 10, 15, 20, 30, np.inf], right=False, labels=BINS).astype(str)
sa = pd.read_csv(os.path.join(WORK, "mei_matrix_samples.tsv"), sep="\t")
dep = pd.read_csv(os.path.join(RES, "vienna_sample_depth.tsv"), sep="\t").set_index("sample")["median_dr_dv"]
sa["bin"] = pd.cut(sa["sample"].map(dep), [0, 6, 10, 15, 20, 30, np.inf], right=False, labels=BINS).astype(str)
n908 = sa.bin.value_counts().reindex(BINS); w908 = n908 / n908.sum()
print("908 bins", n908.to_dict())
T["cls"] = T.ac_class.astype(str)
rng = np.random.default_rng(RNG_SEED)
d_rel = pd.read_csv(os.path.join(REPO, "results", "phase4d", "k2_model_check.tsv"), sep="\t")
d_rel = d_rel[d_rel.d_hi_assumed == 1.0].drop_duplicates(["family", "depth_bin"]).set_index(["family", "depth_bin"]).d_bin_rel
NB = 2000
classes = ["1", "2-5", "6-20", ">20", "all"]


def sub(fam, cls, amb=False):
    d = T[T.family == fam] if fam != "all" else T
    if cls != "all": d = d[d.cls == cls]
    if amb: d = d[d.ambiguous == 0]
    return d


def per_sample(d):
    g = d.groupby("sample").agg(n=("C", "size"), c=("C", "sum"), bin=("bin", "first"), dep=("depth_proxy", "first"))
    return g


# ---- (e) C by bin
rows = []; std = []
for fam in FAMILIES:
    for cls in classes:
        ps = per_sample(sub(fam, cls))
        allsamples = T.drop_duplicates("sample").set_index("sample")[["bin", "depth_proxy"]]
        ps = ps.reindex(allsamples.index).fillna({"n": 0, "c": 0}); ps["bin"] = allsamples.bin; ps["dep"] = allsamples.depth_proxy
        bins_data = {}
        for b in BINS:
            g = ps[ps.bin == b]
            n, c = g.n.sum(), g.c.sum()
            bs = []
            if len(g) > 0 and n > 0:
                for _ in range(NB):
                    k = rng.integers(0, len(g), len(g)); nn = g.n.values[k].sum()
                    if nn > 0: bs.append(g.c.values[k].sum() / nn)
            lo, hi = pctile(bs) if bs else (np.nan, np.nan); wl, wh = wilson(int(c), int(n))
            rows.append(dict(family=fam, count_class=cls, depth_bin=b, n_samples=len(g), n_cells=int(n), n_C=int(c), C_share=c / n if n else np.nan, boot_lo=lo, boot_hi=hi, wilson_lo=wl, wilson_hi=wh, n_908_in_bin=int(n908[b])))
        # standardisation
        def stdize(ps_, variant):
            Cb = {}
            for b in BINS:
                g = ps_[ps_.bin == b]; n = g.n.sum()
                Cb[b] = (g.c.sum() / n, len(g)) if n > 0 else (np.nan, len(g))
            ref = ps_[ps_.dep >= 15]; Cref = ref.c.sum() / ref.n.sum()
            num = den = 0.0
            for b in BINS:
                c_b, ns = Cb[b]
                if ns >= 3 and np.isfinite(c_b): num += w908[b] * c_b; den += w908[b]
                elif variant == "model_filled" and (fam, b) in d_rel.index:
                    num += w908[b] * (1 - (1 - Cref) * d_rel[(fam, b)]); den += w908[b]
            return num / den if den > 0 else np.nan, Cref
        for variant in ("observed_bins_renormalised",) + (("model_filled",) if cls in ("1", "all") else ()):
            if variant == "model_filled" and cls == "all": continue
            pt, Cref = stdize(ps, variant); bs = []
            for _ in range(NB):
                parts = []
                for b in BINS:
                    g = ps[ps.bin == b]
                    if len(g): parts.append(g.iloc[rng.integers(0, len(g), len(g))])
                pb = pd.concat(parts); bs.append(stdize(pb, variant)[0])
            lo, hi = pctile(bs)
            plat = ps[ps.dep >= 15]; plat10 = ps[ps.dep >= 10]
            std.append(dict(family=fam, count_class=cls, variant=variant, C_standardised=pt, lo=lo, hi=hi, C_plateau_ge15=Cref, C_plateau_ge10=plat10.c.sum() / plat10.n.sum(),
                            weight_share_covered_by_data=float(sum(w908[b] for b in BINS if (ps.bin == b).sum() >= 3)), model_based_bins="1-5,6-9" if variant == "model_filled" else "none"))
D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT4F, "C_by_depth_bin.tsv"), sep="\t", index=False)
S = pd.DataFrame(std); S.to_csv(os.path.join(OUT4F, "C_standardised_908.tsv"), sep="\t", index=False)
# model check: predicted C in bin 10-14 against observed, count 1
chk = []
for fam in FAMILIES:
    r = D[(D.family == fam) & (D.count_class == "1")].set_index("depth_bin"); Cref = S[(S.family == fam) & (S.count_class == "1") & (S.variant == "model_filled")].C_plateau_ge15.iloc[0]
    for b in ("1-5", "6-9", "10-14"):
        chk.append(dict(family=fam, depth_bin=b, d_bin_rel=d_rel[(fam, b)], C_predicted=1 - (1 - Cref) * d_rel[(fam, b)], C_observed=r.loc[b, "C_share"], obs_lo=r.loc[b, "boot_lo"], obs_hi=r.loc[b, "boot_hi"], n_samples=r.loc[b, "n_samples"], n_cells=r.loc[b, "n_cells"]))
pd.DataFrame(chk).to_csv(os.path.join(OUT4F, "C_model_vs_observed_low_depth.tsv"), sep="\t", index=False)
# ---- (d)
pp = pd.read_csv(os.path.join(REPO, "results", "phase4b", "hprc_precision_pooled.tsv"), sep="\t")
pr = pp[(pp.kdef == 908) & (pp.cell_type == "carrier") & (pp.vienna_genotype == "any") & (pp.origin == "ont_only") & (pp.k_class == "k1") & (pp.config == "W200_R0.7")].set_index("family")
dr = []
for fam in FAMILIES:
    m_rare = 1 - pr.loc[fam, "share"]; m_rare_hi = 1 - pr.loc[fam, "wilson_lo"]
    for thr in (15, 10):
        for amb in (False, True):
            d = T[(T.family == fam) & (T.depth_proxy >= thr)]
            if amb: d = d[d.ambiguous == 0]
            def share(dd, bs_=False):
                ps = dd.groupby("sample").agg(n=("C", "size"), c=("C", "sum")); return ps
            pc = share(d[d.cls == ">20"]); p1 = share(d[d.cls == "1"])
            m_c = pc.c.sum() / pc.n.sum(); C1 = p1.c.sum() / p1.n.sum()
            bm, bc, bu1, bu2 = [], [], [], []
            for _ in range(NB):
                k = rng.integers(0, len(pc), len(pc)); mm = pc.c.values[k].sum() / pc.n.values[k].sum()
                k2 = rng.integers(0, len(p1), len(p1)); cc = p1.c.values[k2].sum() / p1.n.values[k2].sum()
                bm.append(mm); bc.append(cc); bu1.append((cc - mm) / (1 - mm)); bu2.append((cc - m_rare) / (1 - m_rare))
            dr.append(dict(family=fam, plateau_ge=thr, excl_ambiguous=amb, n_samples=len(p1), C_count1=C1, C_lo=pctile(bc)[0], C_hi=pctile(bc)[1], m_common=m_c, m_common_lo=pctile(bm)[0], m_common_hi=pctile(bm)[1],
                           m_rare=m_rare, m_rare_upper_wilson=m_rare_hi, u_with_m_common=(C1 - m_c) / (1 - m_c), u_common_lo=pctile(bu1)[0], u_common_hi=pctile(bu1)[1],
                           u_with_m_rare=(C1 - m_rare) / (1 - m_rare), u_rare_lo=pctile(bu2)[0], u_rare_hi=pctile(bu2)[1],
                           u_standardised_common=np.nan))
for r in list(dr):
    r["kind"] = "plateau_cells"
    r.pop("u_standardised_common", None)
    if r["plateau_ge"] == 15 and not r["excl_ambiguous"]:
        for _, q in S[(S.family == r["family"]) & (S.count_class == "1")].iterrows():
            mc, mr = r["m_common"], r["m_rare"]
            dr.append(dict(kind="standardised_" + q.variant, family=r["family"], plateau_ge=15, excl_ambiguous=False, C_count1=q.C_standardised, C_lo=q.lo, C_hi=q.hi, m_common=mc, m_rare=mr,
                           u_with_m_common=(q.C_standardised - mc) / (1 - mc), u_common_lo=(q.lo - mc) / (1 - mc), u_common_hi=(q.hi - mc) / (1 - mc),
                           u_with_m_rare=(q.C_standardised - mr) / (1 - mr), u_rare_lo=(q.lo - mr) / (1 - mr), u_rare_hi=(q.hi - mr) / (1 - mr)))
U = pd.DataFrame(dr)
U.to_csv(os.path.join(OUT4F, "m_range_and_u.tsv"), sep="\t", index=False)
print(D[(D.count_class == "1") & (D.family == "Alu")].to_string()); print(S.to_string()); print(U.to_string())
