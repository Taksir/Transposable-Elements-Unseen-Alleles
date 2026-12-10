"""Shared code for phase 4c: paths, inserted-sequence extraction, k-mer featurisation, interval helpers."""
import os, sys, re
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
W4C = os.path.join(WORK, "phase4c")
OUT4C = os.path.join(REPO, "results", "phase4c")
os.makedirs(W4C, exist_ok=True); os.makedirs(OUT4C, exist_ok=True)
CLASSES = ["Alu", "L1", "SVA", "other"]
_COMP = str.maketrans("ACGTacgtN", "TGCAtgcaN")


def inserted_seq(ref, alt):
    """Trim the common prefix and then the common suffix between REF and ALT; return the remainder of ALT (the inserted sequence)."""
    n = min(len(ref), len(alt)); p = 0
    while p < n and ref[p] == alt[p]: p += 1
    ref2, alt2 = ref[p:], alt[p:]
    n = min(len(ref2), len(alt2)); s = 0
    while s < n and ref2[-1 - s] == alt2[-1 - s]: s += 1
    return alt2[:len(alt2) - s] if s else alt2


def revcomp(s):
    return s.translate(_COMP)[::-1]


_B = np.full(256, 4, dtype=np.int8)
for i, c in enumerate("ACGT"):
    _B[ord(c)] = i; _B[ord(c.lower())] = i


def canon_kmer_ids(seq, k):
    """Canonical k-mer ids (min of forward and reverse-complement code) of all k-mers without N, as int64 array."""
    a = _B[np.frombuffer(seq.encode("ascii", "replace"), dtype=np.uint8)]
    n = len(a)
    if n < k: return np.empty(0, np.int64)
    bad = (a == 4).astype(np.int32); cs = np.concatenate([[0], np.cumsum(bad)])
    ok = (cs[k:] - cs[:-k]) == 0
    a2 = np.where(a == 4, 0, a).astype(np.int64)
    fw = np.zeros(n - k + 1, np.int64); rv = np.zeros(n - k + 1, np.int64)
    for j in range(k):
        fw = fw * 4 + a2[j:n - k + 1 + j]
    # reverse complement code: base at offset j contributes (3-b) * 4^j
    rv = np.zeros(n - k + 1, np.int64)
    for j in range(k):
        rv += (3 - a2[j:n - k + 1 + j]) * (4 ** j)
    return np.minimum(fw, rv)[ok]


def wilson_ci(x, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = x / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


K = 9
NKMER = 4 ** K                      # raw code space; canonical ids are the smaller of the two strand codes
LBINS = np.array([50, 80, 120, 200, 250, 300, 350, 450, 700, 1500, 3000, 6000, 10 ** 9])
NEXTRA = len(LBINS) + 6
NFEAT = NKMER + NEXTRA


def featurize(seq):
    """Sparse feature vector for one inserted sequence: sqrt of canonical 9-mer counts (both strands collapse), L2-normalised, scaled to 1,
    plus unit-weight extras: log-length bin one-hot, poly-A/T content at either end (strand free), GC. Returns (cols, vals)."""
    ids = canon_kmer_ids(seq.upper(), K)
    if len(ids):
        u, c = np.unique(ids, return_counts=True)
        v = np.sqrt(c.astype(np.float64)); v /= np.linalg.norm(v)
    else:
        u = np.empty(0, np.int64); v = np.empty(0)
    n = len(seq); s = seq.upper()
    lb = int(np.searchsorted(LBINS, n, side="right"))
    def at(x):
        return max(x.count("A"), x.count("T")) / max(len(x), 1)
    ends = [at(s[:30]) if True else 0, at(s[-30:])]
    polya = max(ends)                                  # A-rich or T-rich end (either strand)
    polya_lo = float(polya >= 0.9); polya_mid = float(0.7 <= polya < 0.9)
    gc = (s.count("G") + s.count("C")) / max(n, 1)
    ex_cols = np.array([NKMER + min(lb, len(LBINS) - 1), NKMER + len(LBINS), NKMER + len(LBINS) + 1, NKMER + len(LBINS) + 2], dtype=np.int64)
    ex_vals = np.array([1.0, polya_lo, polya_mid, gc])
    return np.concatenate([u, ex_cols]), np.concatenate([v, ex_vals])


def build_matrix(seqs):
    import scipy.sparse as sp
    indptr = [0]; ind = []; dat = []
    for s in seqs:
        c, v = featurize(s); ind.append(c); dat.append(v); indptr.append(indptr[-1] + len(c))
    return sp.csr_matrix((np.concatenate(dat).astype(np.float32), np.concatenate(ind), np.array(indptr)), shape=(len(seqs), NFEAT))


def fit_softmax(X, y, ncls, l2=1e-4, maxiter=150, w0=None, cw=None):
    """Multinomial logistic regression, L2, L-BFGS. y int array. Returns W (NFEAT x ncls) and b."""
    from scipy.optimize import minimize
    n, d = X.shape
    Y = np.zeros((n, ncls)); Y[np.arange(n), y] = 1
    sw = np.ones(n) if cw is None else np.asarray(cw)[y]
    sw = sw / sw.mean()
    XT = X.T.tocsr()
    def f(w):
        W = w[:d * ncls].reshape(d, ncls); b = w[d * ncls:]
        Z = X @ W + b; Z -= Z.max(1, keepdims=True); P = np.exp(Z); P /= P.sum(1, keepdims=True)
        loss = -(sw * np.log(P[np.arange(n), y] + 1e-12)).sum() / n + 0.5 * l2 * (W ** 2).sum()
        R = (P - Y) * sw[:, None] / n
        gW = XT @ R + l2 * W; gb = R.sum(0)
        return loss, np.concatenate([gW.ravel(), gb])
    w = np.zeros(d * ncls + ncls) if w0 is None else w0
    r = minimize(f, w, jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, maxfun=maxiter * 2))
    return r.x[:d * ncls].reshape(d, ncls).astype(np.float32), r.x[d * ncls:], r


def predict_proba(X, W, b):
    Z = X @ W + b; Z -= Z.max(1, keepdims=True); P = np.exp(Z); return P / P.sum(1, keepdims=True)
