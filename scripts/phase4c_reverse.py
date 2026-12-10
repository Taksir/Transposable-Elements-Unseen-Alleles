#!/usr/bin/env python3
"""Phase 4c task 5: reverse direction and two-source estimate of the per-sample MEI count.
Forward (assembly -> catalogue): g = A/(A+B) and uncatalogued share C from phase4c_threeway/tables (primary W200_R0.7).
Reverse (catalogue -> assembly), computed here with the same matching rule: for each shared sample, the autosomal catalogue MEI sites the sample is a genotyped
carrier of (dosage >= 1; family from SVAN); a site is 'confirmed' when the sample carries an HPRC insertion cluster (any classifier family, any LV) within 200 bp with
length ratio >= 0.7. Phase 4b computed the same quantity (hprc_precision_pooled.tsv, W200_R0.7, kdef 967) over matched alleles within +-500 bp of the sites.
Two-source (Lincoln-Petersen, Chapman): N = (n1+1)(n2+1)/(m+1) - 1, n1 = catalogue carried sites (genotyped carrier), n2 = assembly carried insertions classified as the family
(threshold calls), m = A cells (assembly insertions matched to a carried catalogue site) [variants: m = catalogue sites confirmed by any assembly insertion; m = confirmed by an assembly insertion classified as the same family]. The A-based m is smaller than the confirmed counts because assembly insertions below the classifier threshold are not in n2.
Both sources detect MEIs in the same genome, and both are less sensitive in repeat-rich, hard-to-assemble or low-complexity regions, so their errors are positively dependent:
the estimate is a lower bound on the true count (inferred from standard capture-recapture theory, not tested here). Output results/phase4c/reverse_check_per_sample.tsv,
reverse_check_pooled.tsv, lincoln_petersen_per_sample.tsv, lincoln_petersen_pooled.tsv."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4b_lib import load_all
from phase4c_lib import *
sites, s967, in908, G = load_all()
ix967 = {s: i for i, s in enumerate(s967)}
shared = pd.read_csv(os.path.join(REPO, "results", "phase4b", "hprc_samples.tsv"), sep="\t")["sample"].tolist()
dep = pd.read_csv(os.path.join(REPO, "results", "phase1", "vienna_sample_depth.tsv"), sep="\t").set_index("sample")["median_dr_dv"]
H = pd.read_csv(os.path.join(W4C, "hprc_clusters.tsv.gz"), sep="\t", dtype={"chrom": str, "states41": str})
H = H[H.chrom.str.match(r"chr\d+$")].reset_index(drop=True)
st = np.frombuffer("".join(H.states41).encode(), dtype=np.uint8).reshape(len(H), 41, 2)
carry = (st == 49).any(2)
T = pd.read_csv(os.path.join(W4C, "threeway_cells.tsv.gz"), sep="\t", keep_default_na=False)
T = T[(T.config == "W200_R0.7")]
W, R = 200, 0.7
rows = []
byc = {c: g.index.values for c, g in H.groupby("chrom")}
sg = {c: g for c, g in sites[sites.autosome == 1].groupby("chrom")}
for j, s in enumerate(shared):
    d = G[:, ix967[s]]
    for fam in FAMILIES:
        n1 = n_miss = conf = confF = 0
        for ch, g in sg.items():
            gg = g[g.family == fam]
            if not len(gg): continue
            dd = d[gg.index.values]
            n_miss += int((dd < 0).sum())
            gg = gg[dd >= 1]; n1 += len(gg)
            hi = byc.get(ch);
            if hi is None or not len(gg): continue
            hi = hi[carry[hi, j]]
            if not len(hi): continue
            P = H.pos.values[hi]; L = H.d.values[hi].astype(float); F = H.family.values[hi]
            for pos, l in zip(gg.pos.values, gg.alt_minus_ref.values.astype(float)):
                m = (np.abs(P - pos) <= W) & (np.minimum(L, l) / np.maximum(L, l) >= R)
                if m.any():
                    conf += 1; confF += int((F[m] == fam).any())
        Ts = T[(T["sample"] == s) & (T.family == fam)]
        n2 = len(Ts); mA = int((Ts.status == "A").sum())
        lp = lambda a, b, m: (a + 1) * (b + 1) / (m + 1) - 1
        rows.append(dict(sample=s, depth_proxy=dep[s], family=fam, n_catalogue_carried=n1, n_catalogue_missing_gt=n_miss, n_confirmed_by_assembly=conf, n_confirmed_same_family=confF,
                         reverse_share=conf / n1 if n1 else np.nan, n_assembly_mei=n2, nA=mA, forward_A_share=mA / n2 if n2 else np.nan,
                         LP_N_m_is_A=lp(n1, n2, mA), LP_N_m_is_confirmed=lp(n1, n2, conf), LP_N_m_is_confirmed_same_family=lp(n1, n2, confF)))
R_ = pd.DataFrame(rows)
R_.to_csv(os.path.join(OUT4C, "lincoln_petersen_per_sample.tsv"), sep="\t", index=False)
R_[["sample", "depth_proxy", "family", "n_catalogue_carried", "n_confirmed_by_assembly", "n_confirmed_same_family", "reverse_share", "n_assembly_mei", "nA", "forward_A_share"]].to_csv(os.path.join(OUT4C, "reverse_check_per_sample.tsv"), sep="\t", index=False)
rng = np.random.default_rng(20261210)
out = []
for grp, sub in [("plateau_ge10", R_[R_.depth_proxy >= 10]), ("low_lt10", R_[R_.depth_proxy < 10])]:
    for fam in FAMILIES:
        x = sub[sub.family == fam].reset_index(drop=True); S = len(x)
        def agg(ix):
            y = x.iloc[ix]
            return dict(rev=y.n_confirmed_by_assembly.sum() / y.n_catalogue_carried.sum(), fwd=y.nA.sum() / y.n_assembly_mei.sum(),
                        n1=y.n_catalogue_carried.mean(), n2=y.n_assembly_mei.mean(), LPA=y.LP_N_m_is_A.mean(), LPC=y.LP_N_m_is_confirmed.mean(), LPF=y.LP_N_m_is_confirmed_same_family.mean())
        pt = agg(np.arange(S)); bs = pd.DataFrame([agg(rng.integers(0, S, S)) for _ in range(2000)])
        r = dict(depth_group=grp, family=fam, n_samples=S)
        for k, v in pt.items():
            r[k] = v; r[k + "_lo"], r[k + "_hi"] = bs[k].quantile([0.025, 0.975]) if S > 1 else (np.nan, np.nan)
        out.append(r)
pd.DataFrame(out).rename(columns={"rev": "reverse_share_catalogue_to_assembly", "fwd": "forward_share_assembly_in_carried_catalogue", "n1": "mean_catalogue_carried_per_sample", "n2": "mean_assembly_mei_per_sample",
                                  "LPA": "mean_LP_N_m_is_A", "LPC": "mean_LP_N_m_is_confirmed", "LPF": "mean_LP_N_m_is_confirmed_same_family"}).to_csv(os.path.join(OUT4C, "lincoln_petersen_pooled.tsv"), sep="\t", index=False)
print(pd.DataFrame(out).round(3).T)
