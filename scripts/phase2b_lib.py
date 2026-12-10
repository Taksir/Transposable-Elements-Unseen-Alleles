"""Shared code for the phase-2b analyses (correction size, Chiu-Chao check, optimal depth).

Data (read only):
  /home/user/tp2/work/mei_dosage_sites_x_samples.npz   sites x 908 samples, dosage
  /home/user/tp2/work/mei_matrix_sites.tsv              family, autosome (row order of the matrix)
  results/phase1b/mei_site_origin.tsv.gz                panel_seeded / ont_only (same row order)
Carrier = dosage >= 1. Autosomal Alu, L1 and SVA sites only.
"""
import csv
import gzip
import os
import sys

import numpy as np
import scipy.sparse as sp

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WORK = "/home/user/tp2/work"
sys.path.insert(0, os.path.join(ROOT, "scripts", "sim"))
FAMILIES = ("Alu", "L1", "SVA")


def load_carriers():
    """Return (C, fam, origin): C is a CSC boolean matrix sites x 908 for the autosomal Alu/L1/SVA sites,
    fam and origin are string arrays of the same length."""
    Z = sp.load_npz(os.path.join(WORK, "mei_dosage_sites_x_samples.npz")).tocsr()
    fam, auto = [], []
    with open(os.path.join(WORK, "mei_matrix_sites.tsv")) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            fam.append(r["family"])
            auto.append(r["autosome"] == "1")
    orig = []
    with gzip.open(os.path.join(ROOT, "results", "phase1b", "mei_site_origin.tsv.gz"), "rt") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            orig.append(r["origin"])
    fam, auto, orig = np.array(fam), np.array(auto), np.array(orig)
    assert Z.shape[0] == len(fam) == len(orig)
    keep = auto & np.isin(fam, FAMILIES)
    C = (Z[keep] >= 1).astype(np.int8).tocsc()
    C.eliminate_zeros()
    return C, fam[keep], orig[keep]


def spectrum(K, n):
    return np.bincount(K, minlength=n + 1).astype(float)


def per_genome_counts(Cs, K, kmax):
    """c[i, k] = number of sites with cohort count K = k (k <= kmax; larger k pooled into kmax) carried by
    genome i. Cs: CSC carrier matrix of the selected sites, K: their counts."""
    n = Cs.shape[1]
    c = np.zeros((n, kmax + 1))
    Kc = np.minimum(K, kmax)
    for i in range(n):
        rows = Cs.indices[Cs.indptr[i]:Cs.indptr[i + 1]]
        c[i] = np.bincount(Kc[rows], minlength=kmax + 1)
    return c


def loo_spectra_apply(phi, c, fun):
    """Values of fun(phi_minus_i, n-1) for each leave-one-genome-out spectrum.
    Removing genome i moves each site it carries from count k to k-1. c from per_genome_counts with kmax=n."""
    n = c.shape[0]
    out = np.empty(n)
    for i in range(n):
        p = phi - c[i]
        p[:-1] += c[i][1:]
        out[i] = fun(p, n - 1)
    return out


def jackknife_linear_boot(theta, loo, B, rng):
    """Jackknife SE and a linearised genome bootstrap: pseudo-values p_i = n theta - (n-1) theta_(-i) are
    resampled over genomes and the bootstrap value is their mean. Returns (se_jack, lo, hi, boot draws)."""
    n = len(loo)
    se = np.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2))
    pv = n * theta - (n - 1) * loo
    idx = rng.integers(0, n, size=(B, n))
    bt = pv[idx].mean(1)
    # centre on theta (the pseudo-value mean is the bias-corrected jackknife estimate)
    bt = bt - pv.mean() + theta
    lo, hi = np.percentile(bt, [2.5, 97.5])
    return se, lo, hi, bt


def column_bootstrap_spectra(Cs, B, rng):
    """Literal genome bootstrap: resample the columns with replacement and recompute the spectrum. A genome
    drawn twice turns its singletons into doubletons, so spectrum statistics are biased under this scheme."""
    n = Cs.shape[1]
    out = np.zeros((B, n + 1))
    Ccsr = Cs.tocsr()
    for b in range(B):
        idx = rng.integers(0, n, n)
        w = np.bincount(idx, minlength=n)
        K = np.asarray(Ccsr @ w).ravel().astype(int)
        out[b] = np.bincount(np.minimum(K, n), minlength=n + 1)
    return out


def site_genome_boot(phi, c, h, B, rng):
    """Genome bootstrap for a linear spectrum statistic S = sum_k h_k Phi_k (or the linearisation of a smooth
    function, with h its gradient). S is split over genomes as S = sum_i y_i, y_i = sum_k c[i,k] h_k / k (each site's
    term shared equally by its k carriers). Resampling the 908 genomes gives the genome-level part n Var(y_i). That
    split under-states the site-level (binomial) part of sites with k >= 2 carriers, so a normal term with variance
    sum_k h_k^2 Phi_k (1 - 1/k) is added. Returns (S, se_total, lo, hi, se_poisson, se_alloc).
    The delete-one-genome jackknife is not used: by the Efron-Stein inequality it over-states the variance of
    spectrum counts (for independent rare sites its expectation for Phi_k is about k Phi_k + (k+1) Phi_(k+1))."""
    n = c.shape[0]
    k = np.arange(len(phi))
    S = float(h @ phi)
    hk = np.where(k > 0, h / np.maximum(k, 1), 0.0)
    y = c @ hk
    idx = rng.integers(0, n, size=(B, n))
    gen = y[idx].sum(1) - y.sum()
    rem = float(np.sum(np.where(k > 0, h ** 2 * phi * (1 - 1 / np.maximum(k, 1)), 0.0)))
    bt = S + gen + rng.normal(0.0, np.sqrt(rem), B)
    lo, hi = np.percentile(bt, [2.5, 97.5])
    return S, float(bt.std(ddof=1)), float(lo), float(hi), float(np.sqrt(np.sum(h ** 2 * phi))), \
        float(np.sqrt(n * y.var(ddof=1)))
