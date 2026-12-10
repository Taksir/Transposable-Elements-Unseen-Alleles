"""Shared loaders for phase 4d: carrier matrix (autosomal, 908 samples), origin, depth bins, per-sample counts by k class, Poisson fits."""
import os, sys, warnings
import numpy as np, pandas as pd
from scipy import sparse
import statsmodels.api as sm
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
OUT = os.path.join(REPO, "results", "phase4d"); os.makedirs(OUT, exist_ok=True)
W4D = os.path.join(WORK, "phase4d"); os.makedirs(W4D, exist_ok=True)
KCLASSES = {"k1": (1, 1), "k2": (2, 2), "k3-5": (3, 5), "k6-20": (6, 20), "k>20": (21, 10**9)}
BINS = ["1-5", "6-9", "10-14", "15-19", "20-29", "30+"]
GROUPS = ["AFR", "AMR", "EAS", "EUR", "SAS"]


def load():
    """sites (autosomal, with origin and k908), samples (with depth, bin, plateau bin), Da (autosomal sites x 908, int8 dosage)."""
    ms = pd.read_csv(os.path.join(WORK, "mei_matrix_sites.tsv"), sep="\t", dtype={"chrom": str})
    sa = pd.read_csv(os.path.join(WORK, "mei_matrix_samples.tsv"), sep="\t")
    D = sparse.load_npz(os.path.join(WORK, "mei_dosage_sites_x_samples.npz")).toarray().astype(np.int8)
    org = pd.read_csv(os.path.join(REPO, "results", "phase1b", "mei_site_origin.tsv.gz"), sep="\t")[["id", "origin"]]
    ms = ms.merge(org, on="id", how="left")
    assert ms.origin.notna().all() and len(ms) == D.shape[0] == 31302
    dep = pd.read_csv(os.path.join(RES, "vienna_sample_depth.tsv"), sep="\t").set_index("sample")
    sa["depth"] = sa["sample"].map(dep.median_dr_dv)
    assert sa.depth.notna().all()
    sa["bin"] = pd.cut(sa.depth, [0, 6, 10, 15, 20, 30, np.inf], right=False, labels=BINS).astype(str)
    sa["pbin"] = np.where(sa.bin.isin(["1-5", "6-9", "10-14"]), sa.bin, "15+")   # plateau = bins 15-19, 20-29, 30+ pooled (see README for the choice)
    aut = ms.autosome.values == 1
    Da = D[aut]; m = ms[aut].reset_index(drop=True)
    m["k908"] = (Da >= 1).sum(1)
    return m, sa, Da


def design(sa, bins=("1-5", "6-9", "10-14")):
    X = pd.get_dummies(sa.super_pop).astype(float)[GROUPS]
    for b in bins: X[b] = (sa.pbin == b).astype(float).values
    return X


def count_matrix(Da, m, fam, orig, kc, geno):
    lo, hi = KCLASSES[kc] if kc in KCLASSES else kc
    sel = (m.k908.values >= lo) & (m.k908.values <= hi)
    if fam != "all": sel &= (m.family.values == fam)
    if orig != "all": sel &= (m.origin.values == orig)
    sub = Da[sel]
    ind = {"any": sub >= 1, "het": sub == 1, "hom": sub == 2}[geno]
    return ind.sum(0).astype(float), int(sel.sum())


def pois(y, X):
    """Poisson GLM, HC1 robust covariance (quasi-likelihood: valid under overdispersion). Returns result or None."""
    if y.sum() == 0: return None
    try:
        r = sm.GLM(y, X, family=sm.families.Poisson()).fit(cov_type="HC1")
        if not np.isfinite(r.bse).all(): return None
        return r
    except Exception:
        return None
