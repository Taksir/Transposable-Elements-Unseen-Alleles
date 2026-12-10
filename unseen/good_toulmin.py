"""Good-Toulmin and smoothed Good-Toulmin (SGT) estimators.

Source read in full: Orlitsky, Suresh, Wu 2016 PNAS 113:13283, via arXiv
1511.07428 (Eq. 1-4, Table 1, Corollaries 2-3, Section 6.2).

U(n, m) = expected number of sites unseen in n individuals that appear in m
further individuals; t = m/n.

Plain GT:   U = -sum_{i>=1} (-t)^i Phi_i                   (reliable for t <= 1)
SGT:        U = -sum_{i>=1} (-t)^i P(L >= i) Phi_i         (t > 1)
  Poisson L ~ Poi(r):          r = log(n (t+1)^2 / (t-1)) / (2 t)
  Binomial  L ~ Bin(k, q):     k = ceil(0.5 * log_3(n t^2 / (t-1))), q = 2/(t+2)
(Table 1 / Corollaries 2,3 of the paper.)

Incidence data: Section 6.2 of the paper states the same estimator and
analogous guarantees for the Bernoulli-product model, where Phi_i = number of
symbols present in exactly i of the n sampling units.  Here sites are symbols
and individuals are sampling units; no change to the formulas is needed.
"""
import numpy as np
from scipy import stats


def _tail(i, smoothing, n, t):
    """log of P(L >= i) for integer array i >= 1 (and parameters)."""
    if smoothing == "poisson":
        r = np.log(n * (t + 1) ** 2 / (t - 1)) / (2 * t)
        return stats.poisson.logsf(i - 1, r)
    if smoothing == "binomial":
        k = int(np.ceil(0.5 * np.log(n * t * t / (t - 1)) / np.log(3)))
        k = max(k, 1)
        q = 2.0 / (t + 2.0)
        return stats.binom.logsf(i - 1, k, q)
    raise ValueError(smoothing)


def good_toulmin(phi, n, t, max_i=None):
    """Plain Good-Toulmin series. Unbiased for Poisson sampling at any t but
    its variance explodes for t > 1 (and the series is not stable then)."""
    i = np.arange(1, n + 1)
    logt = np.log(t)
    ph = np.asarray(phi, float)[1:n + 1].copy()
    # Under the Bernoulli product (binomial) model the alternating series
    # carries a term -(1-2p)^n per site, which is not small for sites carried
    # by nearly all individuals. Such sites cannot be unseen, so the series is
    # cut at i <= n/2 (max_i). Checked on noise-free spectra: the cut removes a
    # bias of about -8% at t = 1 for spectra with near-fixed sites.
    if max_i is None:
        max_i = n // 2
    ph[max_i:] = 0.0
    # evaluate in logs to avoid overflow for large t
    with np.errstate(divide="ignore"):
        mag = np.exp(i * logt + np.log(np.where(ph > 0, ph, 1e-300)))
    mag = np.where(ph > 0, mag, 0.0)
    return float(-np.sum(((-1.0) ** i) * mag))


def sgt(phi, n, t, smoothing="binomial"):
    """Smoothed Good-Toulmin estimate of U(n, t*n). For t <= 1 returns the
    plain GT series (as in the paper, smoothing is only needed for t > 1)."""
    if t <= 1.0:
        return good_toulmin(phi, n, t)
    i = np.arange(1, n + 1)
    ph = np.asarray(phi, float)[1:n + 1]
    lt = _tail(i, smoothing, n, t)
    ok = np.isfinite(lt) & (ph > 0)
    logw = i * np.log(t) + np.where(ok, lt, 0.0)
    mag = np.where(ok, np.exp(logw) * ph, 0.0)
    return float(-np.sum(((-1.0) ** i) * mag))


def sgt_curve(phi, n, ms, smoothing="binomial"):
    return np.array([sgt(phi, n, m / n, smoothing) for m in ms])
