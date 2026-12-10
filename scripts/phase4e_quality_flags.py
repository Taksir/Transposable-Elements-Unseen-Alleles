#!/usr/bin/env python3
"""Phase 4e task 4: fixed site quality flag (HWE heterozygote deficit stratified by continental group, OR f_missing > 0.005).
Writes results/phase4e/site_quality_flags.tsv.gz and summary tables. Run: python3 -I scripts/phase4e_quality_flags.py (1 core)."""
import os, sys
import numpy as np, pandas as pd
from scipy import sparse
from scipy.special import gammaln
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
OUT = os.path.join(REPO, "results", "phase4e"); os.makedirs(OUT, exist_ok=True)
P_THR = 1e-3; FM_THR = 0.005
GROUPS = ["AFR", "AMR", "EAS", "EUR", "SAS"]

ms = pd.read_csv(os.path.join(WORK, "mei_matrix_sites.tsv"), sep="\t", dtype={"chrom": str})
sa = pd.read_csv(os.path.join(WORK, "mei_matrix_samples.tsv"), sep="\t")
D = sparse.load_npz(os.path.join(WORK, "mei_dosage_sites_x_samples.npz")).tocsr().astype(np.int8)
M = sparse.load_npz(os.path.join(WORK, "mei_missing_sites_x_samples.npz")).tocsr()
org = pd.read_csv(os.path.join(REPO, "results", "phase1b", "mei_site_origin.tsv.gz"), sep="\t")[["id", "origin"]]
ms = ms.merge(org, on="id", how="left"); assert ms.origin.notna().all() and len(ms) == D.shape[0] == M.shape[0] == 31302
gi = sa.super_pop.map({g: i for i, g in enumerate(GROUPS)}).values
G = sparse.csr_matrix((np.ones(len(gi)), (np.arange(len(gi)), gi)), shape=(len(gi), 5))   # samples x groups
Dh = (D == 1).astype(np.float32); Dd = (D == 2).astype(np.float32)
het_g = np.asarray((Dh @ G).todense()).astype(int); hom_g = np.asarray((Dd @ G).todense()).astype(int)
mis_g = np.asarray((M.astype(np.float32) @ G).todense()).astype(int)
N_g = np.bincount(gi, minlength=5)
n_g = N_g[None, :] - mis_g                                # genotyped per group
ms["k908"] = np.asarray((D >= 1).sum(1)).ravel(); ms["n_het"] = het_g.sum(1); ms["n_hom"] = hom_g.sum(1); ms["n_missing908"] = mis_g.sum(1)
assert (ms.k908 == ms.n_het + ms.n_hom).all()

def pmf_het(n, a):
    """P(h hets | n genotyped, a alt alleles among 2n), exact HWE conditional on allele count (Wigginton 2005). Array over h = 0..min(a,2n-a)."""
    b = 2 * n - a; hmax = min(a, b); h = np.arange(hmax + 1)
    ok = ((a - h) % 2 == 0)
    lp = np.full(hmax + 1, -np.inf); hh = h[ok]
    lp[ok] = gammaln(n + 1) + hh * np.log(2) + gammaln(a + 1) + gammaln(b + 1) - gammaln((a - hh) // 2 + 1) - gammaln(hh + 1) - gammaln((b - hh) // 2 + 1) - gammaln(2 * n + 1)
    p = np.exp(lp); return p / p.sum()

hwe_p = np.full(len(ms), np.nan); minp = np.full(len(ms), np.nan)
aut = ms.autosome.values == 1
for i in np.where(aut & (ms.n_hom.values > 0))[0]:
    tot = np.array([1.0])
    for g in range(5):
        n = n_g[i, g]; a = het_g[i, g] + 2 * hom_g[i, g]
        if a == 0 or a == 2 * n: continue
        tot = np.convolve(tot, pmf_het(n, a))
    obs = het_g[i].sum()
    hwe_p[i] = min(1.0, tot[:obs + 1].sum())              # one-sided P(sum of hets <= observed)
    minp[i] = tot[np.nonzero(tot > 0)[0][0]]               # smallest attainable p-value at this site (testability)
ms["hwe_p"] = hwe_p
ms["hwe_min_attainable_p"] = minp
ms["hwe_testable"] = aut & (ms.n_hom.values > 0) & (minp < P_THR)
ms["flag_hwe"] = ms.hwe_testable & (ms.hwe_p < P_THR)
ms["flag_fmissing"] = ms.f_missing > FM_THR
ms["flag_any"] = ms.flag_hwe | ms.flag_fmissing
ms["flag_reasons"] = np.where(ms.flag_hwe & ms.flag_fmissing, "hwe_het_deficit;f_missing", np.where(ms.flag_hwe, "hwe_het_deficit", np.where(ms.flag_fmissing, "f_missing", "")))
cols = ["id", "family", "origin", "autosome", "k908", "n_het", "n_hom", "n_missing908", "f_missing", "hwe_testable", "hwe_min_attainable_p", "hwe_p", "flag_hwe", "flag_fmissing", "flag_any", "flag_reasons"]
ms[cols].to_csv(os.path.join(OUT, "site_quality_flags.tsv.gz"), sep="\t", index=False, compression="gzip", float_format="%.6g")

def kc(k): return pd.cut(k, [-1, 0, 1, 2, 5, 20, 10**9], labels=["k0", "k1", "k2", "k3-5", "k6-20", "k>20"]).astype(str)
ms["k_class"] = kc(ms.k908)
A = ms[aut].copy()
# 1. flag counts
rows = []
for fam in FAMILIES + ["all"]:
    for og in ["ont_only", "panel_seeded", "all"]:
        for c in ["k1", "k2", "k3-5", "k6-20", "k>20", "k0", "all"]:
            s = A[((A.family == fam) | (fam == "all")) & ((A.origin == og) | (og == "all")) & ((A.k_class == c) | (c == "all"))]
            rows.append(dict(family=fam, origin=og, k_class=c, n_sites=len(s), n_hwe_testable=int(s.hwe_testable.sum()), n_flag_hwe=int(s.flag_hwe.sum()), n_flag_fmissing=int(s.flag_fmissing.sum()),
                             n_flag_both=int((s.flag_hwe & s.flag_fmissing).sum()), n_flag_any=int(s.flag_any.sum()), share_flag_any=(s.flag_any.mean() if len(s) else np.nan)))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "flag_counts.tsv"), sep="\t", index=False, float_format="%.5g")
# flagged share by exact k 1..10
rows = []
for fam in FAMILIES + ["all"]:
    for og in ["ont_only", "panel_seeded"]:
        for k in range(1, 11):
            s = A[((A.family == fam) | (fam == "all")) & (A.origin == og) & (A.k908 == k)]
            rows.append(dict(family=fam, origin=og, k=k, n_sites=len(s), n_hwe_testable=int(s.hwe_testable.sum()), n_flag_hwe=int(s.flag_hwe.sum()), n_flag_fmissing=int(s.flag_fmissing.sum()), n_flag_any=int(s.flag_any.sum()), share_flag_any=(s.flag_any.mean() if len(s) else np.nan)))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "flag_share_by_k.tsv"), sep="\t", index=False, float_format="%.5g")
# 2. hom share among carriers: autosomal, per k group
auti = np.where(aut)[0]
rows = []
for fam in FAMILIES + ["all"]:
    for og in ["ont_only", "panel_seeded", "all"]:
        for lab, lo, hi in [("k1", 1, 1), ("k2-5", 2, 5), ("k2", 2, 2), ("k3-5", 3, 5), ("k6-20", 6, 20), ("k>20", 21, 10**9)]:
            for fl in ["all_sites", "unflagged_sites"]:
                s = A[((A.family == fam) | (fam == "all")) & ((A.origin == og) | (og == "all")) & (A.k908 >= lo) & (A.k908 <= hi)]
                if fl == "unflagged_sites": s = s[~s.flag_any]
                nh = int(s.n_hom.sum()); nt = int(s.n_hom.sum() + s.n_het.sum())
                rows.append(dict(family=fam, origin=og, k_group=lab, sites=fl, n_sites=len(s), carrier_calls=nt, hom_calls=nh, hom_share=(nh / nt if nt else np.nan),
                                 sites_with_any_hom=int((s.n_hom > 0).sum())))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "hom_share_by_k.tsv"), sep="\t", index=False, float_format="%.5g")
# 3. spectrum with / without flagged
def kb(k): return np.where(k <= 10, k.astype(str), np.where(k <= 20, "11-20", np.where(k <= 50, "21-50", ">50")))
A["kbin"] = kb(A.k908.values)
order = [str(i) for i in range(0, 11)] + ["11-20", "21-50", ">50"]
rows = []
for fam in FAMILIES + ["all"]:
    for og in ["ont_only", "panel_seeded", "all"]:
        for fl in ["all_sites", "unflagged_sites"]:
            s = A[((A.family == fam) | (fam == "all")) & ((A.origin == og) | (og == "all"))]
            if fl == "unflagged_sites": s = s[~s.flag_any]
            vc = s.kbin.value_counts()
            rows.append(dict(family=fam, origin=og, sites=fl, n_sites=len(s), **{("k" + b): int(vc.get(b, 0)) for b in order}))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "spectrum_with_without_flagged.tsv"), sep="\t", index=False)
print("done", int(A.hwe_testable.sum()), int(A.flag_hwe.sum()), int(A.flag_fmissing.sum()), int(A.flag_any.sum()))
