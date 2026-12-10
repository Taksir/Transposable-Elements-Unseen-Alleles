#!/usr/bin/env python3
"""Phase 1b task C: position duplicates / near-duplicates among the 31,302 MEI sites (CHM13 coordinates).
Clusters: same family, same chromosome, single linkage with gap <= window (0, 10, 50, 100 bp) on POS.
Locus carrier: sample carries the locus if it carries any member allele (dosage >= 1; missing = non-carrier).
"""
import os, sys
import numpy as np, pandas as pd
from scipy import sparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import sfs_lib

R1B = os.path.join(REPO, "results", "phase1b")
ms = pd.read_csv(os.path.join(WORK, "mei_matrix_sites.tsv"), sep="\t", dtype={"chrom": str})
sm = pd.read_csv(os.path.join(WORK, "mei_matrix_samples.tsv"), sep="\t")
D = sparse.load_npz(os.path.join(WORK, "mei_dosage_sites_x_samples.npz")).tocsr()
carry = (D >= 1).astype(np.int8).tocsr()
sp = sm["super_pop"].values
n = len(ms)

def cluster(window):
    lab = np.full(n, -1, dtype=np.int64)
    nxt = 0
    for fam in FAMILIES:
        idx = np.where(ms["family"].values == fam)[0]
        sub = ms.iloc[idx]
        order = idx[np.lexsort((sub["pos"].values, sub["chrom"].values))]
        prev_c, prev_p = None, None
        for i in order:
            c, p = ms["chrom"].values[i], ms["pos"].values[i]
            if prev_c is None or c != prev_c or p - prev_p > window:
                nxt += 1
            lab[i] = nxt
            prev_c, prev_p = c, p
    return lab

rows = []
labs = {}
for w in [0, 10, 50, 100]:
    lab = cluster(w); labs[w] = lab
    for fam in FAMILIES + ["all"]:
        m = np.ones(n, bool) if fam == "all" else ms["family"].values == fam
        s = pd.Series(lab[m]); sz = s.map(s.value_counts())
        rows.append((w, fam, int(m.sum()), int(s.nunique()), int(s[sz > 1].nunique()), int((sz > 1).sum()), int(s.nunique()), int((sz == 2).sum() // 2), int(s.value_counts().max())))
cnt = pd.DataFrame(rows, columns=["window_bp", "family", "n_sites", "n_clusters_total_incl_singleton", "n_multi_site_clusters", "n_sites_in_multi_site_clusters", "n_loci_after_merge", "n_clusters_of_size2", "max_cluster_size"])
cnt.to_csv(os.path.join(R1B, "locus_merge_counts.tsv"), sep="\t", index=False)
print(cnt.to_string())

# 50 bp map
lab = labs[50]
sz = pd.Series(lab).map(pd.Series(lab).value_counts()).values
mp = pd.DataFrame({"id": ms["id"], "family": ms["family"], "chrom": ms["chrom"], "pos": ms["pos"], "ins_len": ms["ins_len"],
                   "locus_id": ["L%05d" % x for x in lab], "locus_size": sz})
mp.to_csv(os.path.join(R1B, "mei_locus_map_50bp.tsv.gz"), sep="\t", index=False)

# locus-level carrier matrix
auto = ms["autosome"].values == 1
U = np.unique(lab); remap = {u: i for i, u in enumerate(U)}
li = np.array([remap[x] for x in lab])
A = sparse.csr_matrix((np.ones(n, np.int8), (li, np.arange(n))), shape=(len(U), n))
LC = (A @ carry).tocsr(); LC.data[:] = 1
LC = LC.toarray().astype(np.int8)
# locus attributes: family, autosome (all members share chrom)
lfam = np.empty(len(U), object); lauto = np.zeros(len(U), bool)
lfam[li] = ms["family"].values; lauto[li] = auto
inc, summ = [], []
for fam in FAMILIES + ["all"]:
    rm = lauto & ((lfam == fam) if fam != "all" else True)
    for g in ["ALL"] + SUPERPOPS:
        cm = np.ones(len(sp), bool) if g == "ALL" else sp == g
        sub = LC[np.ix_(rm, cm)]
        k = sub.sum(1)
        spec = np.bincount(k, minlength=sub.shape[1] + 1)
        for kk, c in enumerate(spec):
            inc.append((fam, g, int(cm.sum()), kk, int(c)))
        summ.append((fam, g, int(cm.sum()), int(rm.sum()), int((k > 0).sum()), int(spec[1]), int(spec[2]) if len(spec) > 2 else 0,
                     float(sub.sum(0).mean())))
pd.DataFrame(inc, columns=["family", "group", "n_samples", "k", "n_loci"]).to_csv(os.path.join(R1B, "sfs_incidence_locus50.tsv"), sep="\t", index=False)
pd.DataFrame(summ, columns=["family", "group", "n_samples", "n_loci_total", "segregating", "singletons", "doubletons", "mean_loci_carried_per_ind"]).to_csv(
    os.path.join(R1B, "sfs_summary_locus50.tsv"), sep="\t", index=False, float_format="%.4f")

# length differences in multi-site clusters (50 bp window)
qs = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
qrows = []
for w in [0, 50]:
    lw = labs[w]
    df = pd.DataFrame({"fam": ms["family"], "lab": lw, "len": ms["ins_len"].astype(float), "pos": ms["pos"]})
    sz = df.groupby("lab")["len"].transform("size")
    mm = df[sz > 1]
    g = mm.groupby("lab").agg(fam=("fam", "first"), size=("len", "size"), lmin=("len", "min"), lmax=("len", "max"), pmin=("pos", "min"), pmax=("pos", "max"))
    g["abs_len_diff"] = g.lmax - g.lmin
    g["rel_len_diff"] = (g.lmax - g.lmin) / g.lmax
    g["span_bp"] = g.pmax - g.pmin
    for fam in FAMILIES:
        x = g[g.fam == fam]
        if len(x) == 0:
            continue
        for name, col in [("abs_len_diff_bp", "abs_len_diff"), ("rel_len_diff", "rel_len_diff"), ("span_bp", "span_bp")]:
            qrows.append((w, fam, name, len(x), *[float(x[col].quantile(q)) for q in qs]))
        qrows.append((w, fam, "frac_clusters_len_diff_le_10bp", len(x), float((x.abs_len_diff <= 10).mean()), *[np.nan] * 6))
pd.DataFrame(qrows, columns=["window_bp", "family", "statistic", "n_multi_clusters", "q0", "q10", "q25", "q50", "q75", "q90", "q100"]).to_csv(
    os.path.join(R1B, "locus_cluster_length_diff.tsv"), sep="\t", index=False, float_format="%.4g")
print(pd.read_csv(os.path.join(R1B, "locus_cluster_length_diff.tsv"), sep="\t").to_string())
