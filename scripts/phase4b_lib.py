"""Shared loaders for phase 4b (site table, genotypes, origin, carrier counts, binomial intervals)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy.stats import beta

P4A = os.path.join(WORK, "phase4a")
W4B = os.path.join(WORK, "phase4b")
OUT4B = os.path.join(REPO, "results", "phase4b")
os.makedirs(W4B, exist_ok=True); os.makedirs(OUT4B, exist_ok=True)


def load_all():
    """Returns sites (DataFrame in matrix order, with origin), samples967 list, in908 bool array, G (sites x 967, -1 missing), k908, k967."""
    sites = pd.read_csv(os.path.join(WORK, "mei_matrix_sites.tsv"), sep="\t", dtype={"chrom": str})
    org = pd.read_csv(os.path.join(REPO, "results", "phase1b", "mei_site_origin.tsv.gz"), sep="\t")[["id", "origin"]]
    sites = sites.merge(org, on="id", how="left")
    assert sites.origin.notna().all() and len(sites) == 31302
    s967 = open(os.path.join(P4A, "geno967_samples.txt")).read().split()
    s908 = set(pd.read_csv(os.path.join(WORK, "mei_matrix_samples.tsv"), sep="\t")["sample"])
    in908 = np.array([s in s908 for s in s967])
    G = np.load(os.path.join(P4A, "geno967_dosage.npy"))
    carr = G >= 1
    sites["k908"] = carr[:, in908].sum(1)
    sites["k967"] = carr.sum(1)
    return sites, s967, in908, G


def kbin(k):
    k = np.asarray(k)
    return np.select([k == 1, k == 2, (k >= 3) & (k <= 5), k > 5], ["k1", "k2", "k3-5", "k>5"], default="k0")


def wilson(x, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def cp(x, n, a=0.05):
    """Clopper-Pearson."""
    if n == 0: return (np.nan, np.nan)
    lo = 0.0 if x == 0 else beta.ppf(a / 2, x, n - x + 1)
    hi = 1.0 if x == n else beta.ppf(1 - a / 2, x + 1, n - x)
    return (lo, hi)
