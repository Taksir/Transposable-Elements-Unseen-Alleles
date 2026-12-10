"""Helpers for phase 4a: loading discovery indicators, zero-truncated / plain binomial MLE, bootstrap."""
import os, sys
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.optimize import minimize, minimize_scalar
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

P = os.path.join(WORK, "phase4a")
OUTR = os.path.join(REPO, "results", "phase4a")
EPS = 1e-6


def load_universe():
    """Sniffles 1,027 sample order = universe."""
    return list(np.load(os.path.join(P, "sniffles_unfiltered_samples.npz"))["samples"])


def caller_samples(caller):
    return list(np.load(os.path.join(P, f"{caller}_samples.npz"))["samples"])


def load_D(tname, caller, tag, universe):
    """Dense bool sites x universe; samples absent from the caller VCF are False."""
    M = sp.load_npz(os.path.join(P, "D", f"{tname}__{caller}__{tag}.npz")).tocsc()
    cs = caller_samples(caller)
    uix = {s: i for i, s in enumerate(universe)}
    D = np.zeros((M.shape[0], len(universe)), dtype=bool)
    Md = M.toarray() > 0
    cols = np.array([uix[s] for s in cs if s in uix]); src = np.array([i for i, s in enumerate(cs) if s in uix])
    D[:, cols] = Md[:, src]
    return D


def nll_ztb(r, K, M, w, ztb):
    """Negative log-likelihood. K, M: rows x G (carriers, discoverers), w: row weights, r: G. Binomial coefficients dropped.
    ztb: condition on M.sum(1) >= 1 (rows with no discoverer are excluded from the likelihood)."""
    r = np.clip(r, EPS, 1 - EPS)
    ll = (M * np.log(r) + (K - M) * np.log1p(-r)).sum(1)
    if ztb:
        keep = M.sum(1) >= 1
        p0 = np.exp((K * np.log1p(-r)).sum(1))
        ll = ll - np.log1p(-np.minimum(p0, 1 - 1e-12))
        return -(w[keep] * ll[keep]).sum()
    return -(w * ll).sum()


def fit_r(K, M, w=None, ztb=True):
    """MLE of r (length G). Plain binomial (ztb False) has a closed form per group."""
    K = np.atleast_2d(K).astype(float); M = np.atleast_2d(M).astype(float)
    if w is None: w = np.ones(len(K))
    G = K.shape[1]
    if not ztb:
        den = (w[:, None] * K).sum(0)
        return np.where(den > 0, (w[:, None] * M).sum(0) / np.maximum(den, 1), np.nan)
    keep = M.sum(1) >= 1
    if keep.sum() == 0 or (w[keep][:, None] * K[keep]).sum() == 0:
        return np.full(G, np.nan)
    # groups with no carriers among kept rows are not identified
    ident = (w[keep][:, None] * K[keep]).sum(0) > 0
    # with only k=1 rows (all m=1) the likelihood is flat in r: not identified
    if (K[keep].sum(1) <= 1).all():
        return np.full(G, np.nan)
    start = np.clip((w[keep][:, None] * M[keep]).sum(0) / np.maximum((w[keep][:, None] * K[keep]).sum(0), 1), 0.05, 0.95)
    if G == 1:
        f = lambda x: nll_ztb(np.array([x]), K, M, w, True)
        res = minimize_scalar(f, bounds=(EPS, 1 - EPS), method="bounded", options={"xatol": 1e-6})
        return np.array([res.x])
    f = lambda x: nll_ztb(x, K, M, w, True)
    res = minimize(f, start, method="L-BFGS-B", bounds=[(EPS, 1 - EPS)] * G)
    out = res.x.copy(); out[~ident] = np.nan
    return out


def aggregate(K, M):
    K = np.atleast_2d(K); M = np.atleast_2d(M)
    A = np.concatenate([K, M], axis=1)
    u, cnt = np.unique(A, axis=0, return_counts=True)
    G = K.shape[1]
    return u[:, :G].astype(float), u[:, G:].astype(float), cnt.astype(float)


def fit_with_ci(K, M, ztb, nboot=500, seed=1):
    """Point estimate and percentile bootstrap (over sites) 95% interval. Returns (r, lo, hi) each length G."""
    K = np.atleast_2d(K); M = np.atleast_2d(M)
    n = len(K)
    if n == 0:
        G = K.shape[1] if K.ndim == 2 else 1
        return np.full(G, np.nan), np.full(G, np.nan), np.full(G, np.nan)
    Ku, Mu, w = aggregate(K, M)
    est = fit_r(Ku, Mu, w, ztb)
    if np.isnan(est).all():
        return est, est.copy(), est.copy()
    rng = np.random.default_rng(seed)
    pr = w / w.sum()
    bs = []
    for _ in range(nboot):
        wb = rng.multinomial(n, pr).astype(float)
        bs.append(fit_r(Ku, Mu, wb, ztb))
    bs = np.array(bs)
    return est, np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)


def model_share(k, r, ztb):
    k = np.asarray(k, float)
    if not ztb:
        return np.full_like(k, r)
    return r / (1 - (1 - r) ** k)
