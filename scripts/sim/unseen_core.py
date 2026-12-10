"""Minimal reference implementations used by the phase-2 theory checks.

Everything here works on a discretised frequency model: a grid of carrier
frequencies theta_g (probability that a random genome carries the allele) with
integer site counts w_g. Exact expectations are sums over the grid; Monte Carlo
draws one binomial (or multinomial) per site.

Notation follows theory/detection_theory.tex:
  n      genomes already sequenced, m further genomes, t = m / n
  d      per-carrier stage-1 discovery probability
  g      per-carrier stage-2 genotyping probability (nested model: D implies G)
  r      d / g
  P      number of external panel genomes (panel-seeded sites)

Only numpy and scipy are used.
"""
import math
import numpy as np
from scipy import stats
from scipy.optimize import linprog


# ---------------------------------------------------------------- kernels
def binom_pmf_matrix(n, q, kmax=None):
    """(G, kmax+1) matrix of Bin(n, q_g) pmf at k = 0..kmax."""
    q = np.asarray(q, float)
    if kmax is None:
        kmax = n
    k = np.arange(kmax + 1)
    return stats.binom.pmf(k[None, :], n, q[:, None])


_TCACHE = {}


def thinning_matrix(kmax, r):
    """T[k, j] = Bin(k, r)(j), k, j = 0..kmax (cached)."""
    key = (int(kmax), float(r))
    if key not in _TCACHE:
        k = np.arange(kmax + 1)
        _TCACHE[key] = stats.binom.pmf(k[None, :], k[:, None], r)
    return _TCACHE[key]


# ---------------------------------------------------------------- estimators
def sgt_weights(n, t, kmax):
    """Weights h_k (k = 1..kmax) of the smoothed Good-Toulmin estimator
    U = sum_k h_k Phi_k (Orlitsky, Suresh & Wu 2016, PNAS, Table 1, binomial
    smoothing L ~ Bin(K, q), q = 2/(t+2), K = ceil(0.5 log_3(n t^2/(t-1)))).
    For t <= 1 the unsmoothed Good-Toulmin weights -(-t)^k are returned."""
    k = np.arange(1, kmax + 1)
    if t <= 1.0:
        return -((-t) ** k.astype(float))
    K = int(math.ceil(0.5 * math.log(n * t * t / (t - 1.0)) / math.log(3.0)))
    q = 2.0 / (t + 2.0)
    tail = stats.binom.sf(k - 1, K, q)  # P(L >= k)
    out = np.zeros(kmax)
    nz = tail > 0
    out[nz] = -((-t) ** k[nz].astype(float)) * tail[nz]
    return out


def gt_weights(t, kmax):
    """Unsmoothed Good-Toulmin weights -(-t)^k, k = 1..kmax."""
    k = np.arange(1, kmax + 1).astype(float)
    return -((-t) ** k)


def apply_linear(phi, h):
    """phi indexed k = 0..; h indexed k = 1..len(h)."""
    kk = min(len(phi) - 1, len(h))
    return float(np.dot(phi[1:kk + 1], h[:kk]))


def sgt(phi, n, t):
    kmax = len(phi) - 1
    return apply_linear(phi, sgt_weights(n, t, kmax))


def predicted_count(phi, n, t, smoothed=True):
    """S_hat(n(1+t)) = (# sites seen at n) + (S)GT(t)."""
    kmax = len(phi) - 1
    h = sgt_weights(n, t, kmax) if smoothed else gt_weights(t, kmax)
    return float(np.sum(phi[1:])) + apply_linear(phi, h)


# ---------------------------------------------------------------- spectrum transforms
def discovery_spectrum_from_obs(phi_obs, r):
    """Unbiased estimate of the stage-1 discovery spectrum Phi^(d)_j (j >= 1)
    from the observed genotype spectrum of catalogue sites (nested model, no
    panel): Phi^(d)_j = sum_k Phi^obs_k Bin(k, r)(j) / (1 - (1-r)^k)."""
    kmax = len(phi_obs) - 1
    T = thinning_matrix(kmax, r)
    k = np.arange(kmax + 1)
    cat = 1.0 - (1.0 - r) ** k
    w = np.zeros(kmax + 1)
    w[1:] = phi_obs[1:] / cat[1:]
    out = w @ T
    out[0] = 0.0
    return out


def genotype_spectrum_from_obs(phi_obs, r):
    """Unbiased estimate of the one-stage genotyping spectrum Phi^(g)_k (k >= 1)."""
    k = np.arange(len(phi_obs))
    cat = 1.0 - (1.0 - r) ** k
    out = np.zeros(len(phi_obs))
    out[1:] = phi_obs[1:] / cat[1:]
    return out


# ---------------------------------------------------------------- LP histogram fit
def lp_fit(phi, n, kernel_q, kfit=None, catalogue_factor=None):
    """Fit nonnegative site masses h_g on grid kernel_q so that
    sum_g h_g Bin(n, kernel_q_g)(k) * c_k  ~ Phi_k, k = 1..kfit
    (weighted L1, weights 1/sqrt(Phi_k + 1)). c_k = catalogue_factor (default 1).
    This is a plain LP histogram fit in the spirit of Zou et al. (2016); it is
    not their implementation (their second stage, support minimisation, is
    omitted)."""
    if kfit is None:
        kfit = len(phi) - 1
    A = binom_pmf_matrix(n, kernel_q, kfit)[:, 1:].T  # (kfit, G)
    if catalogue_factor is not None:
        A = A * catalogue_factor[1:kfit + 1, None]
    b = np.asarray(phi[1:kfit + 1], float)
    wts = 1.0 / np.sqrt(b + 1.0)
    G = A.shape[1]
    K = A.shape[0]
    # variables: h (G), e (K); minimise sum wts*e s.t. -e <= A h - b <= e
    c = np.concatenate([np.zeros(G), wts])
    A_ub = np.block([[A, -np.eye(K)], [-A, -np.eye(K)]])
    b_ub = np.concatenate([b, -b])
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(0, None)] * (G + K), method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return res.x[:G]


# ---------------------------------------------------------------- frequency model
def hwe_theta(p):
    return 2 * p - p * p


def hwe_p(theta):
    return 1.0 - np.sqrt(1.0 - theta)


def powerlaw_grid(sigma, total_sites, p_min=2e-5, p_max=0.995, G=300):
    """Allele-frequency grid with density proportional to p^(-1-sigma) on
    [p_min, p_max] (log-spaced bins), returned as (p_g, w_g) with integer w_g
    summing to about total_sites. Simulated, not estimated from data."""
    edges = np.geomspace(p_min, p_max, G + 1)
    if abs(sigma) < 1e-12:
        mass = np.log(edges[1:] / edges[:-1])
    else:
        mass = (edges[:-1] ** (-sigma) - edges[1:] ** (-sigma)) / sigma
    mass = mass / mass.sum()
    w = np.round(mass * total_sites).astype(np.int64)
    p = np.sqrt(edges[1:] * edges[:-1])
    keep = w > 0
    return p[keep], w[keep]
