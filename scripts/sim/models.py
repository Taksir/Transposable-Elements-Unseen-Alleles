"""Exact expectations and Monte Carlo samplers for the detection models of
theory/detection_theory.tex. Per-site samplers are valid because, given the
carrier frequency theta_j, sites are independent and individuals are i.i.d.
(Section 2 of the notes). The fixed-depth model (Prop. 5) needs an
individual-level sampler, provided separately."""
import numpy as np
from scipy import stats
from unseen_core import binom_pmf_matrix, hwe_p


# ---------------------------------------------------------------- exact expectations
def exp_spectrum_binom(th, w, n, kmax):
    """E Phi_k = sum_g w_g Bin(n, th_g)(k), k = 0..kmax."""
    return (w[:, None] * binom_pmf_matrix(n, th, kmax)).sum(0)


def exp_spectrum_nested(th, w, n, d, g, kmax, P=0, extra_none=None):
    """Nested two-stage model. E[# catalogue sites with K_G = k], k = 0..kmax.
    Catalogue = panel-seeded (some carrier among P external genomes) or at
    least one stage-1 discovery among the n genomes or among outside genomes.
    extra_none: per-grid probability that no outside source discovers the site
    (default 1). Panel factor (1-th)^P multiplies extra_none."""
    r = d / g
    k = np.arange(kmax + 1)
    B = binom_pmf_matrix(n, th * g, kmax)
    none_out = (1 - th) ** P
    if extra_none is not None:
        none_out = none_out * extra_none
    fac = 1.0 - none_out[:, None] * (1.0 - r) ** k[None, :]
    return (w[:, None] * B * fac).sum(0)


def exp_spectrum_indep(th, w, n, d, g, kmax):
    """Two-stage model with discovery and genotyping independent per carrier."""
    k = np.arange(kmax + 1)
    a = binom_pmf_matrix(n, th * g, kmax)
    q2 = th * g * (1 - d)
    q3 = 1 - th * (d + g - d * g)
    from scipy.special import gammaln
    lc = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    b = np.exp(lc[None, :] + k[None, :] * np.log(q2[:, None]) + (n - k[None, :]) * np.log(q3[:, None]))
    return (w[:, None] * (a - b)).sum(0)


def exp_catalogue(th, w, n, d, P=0):
    return float(np.sum(w * (1 - (1 - th) ** P * (1 - th * d) ** n)))


def exp_new_catalogue(th, w, n, m, d, P=0, d_follow=None):
    df = d if d_follow is None else d_follow
    return float(np.sum(w * (1 - th) ** P * (1 - th * d) ** n * (1 - (1 - th * df) ** m)))


def exp_rescued(th, w, n, m, d, P=0):
    return float(np.sum(w * (1 - th) ** P * ((1 - th * d) ** n - (1 - th) ** n) * (1 - (1 - th * d) ** m)))


def exp_new_by_final_count(th, w, n, m, d, g, kmax, P=0):
    """E[# new catalogue sites (discovered among the m, not before, not panel)
    whose genotyped-carrier count over all n+m genomes is k], k = 0..kmax."""
    out = np.zeros(kmax + 1)
    r = d / g
    for thj, wj in zip(th, w):
        u = thj * (g - d) / (1 - thj * d)
        pa = stats.binom.pmf(np.arange(n + 1), n, u) * (1 - thj * d) ** n
        kb = np.arange(m + 1)
        pb = stats.binom.pmf(kb, m, thj * g) * (1 - (1 - r) ** kb)
        conv = np.convolve(pa, pb)[: kmax + 1]
        out[: len(conv)] += wj * (1 - thj) ** P * conv
    return out


# ---------------------------------------------------------------- samplers
def rep(th, w):
    return np.repeat(th, w)


def sample_onestage(rng, ths, n, phi):
    """Thinning at the carrier level: K ~ Bin(n, th), K_obs ~ Bin(K, phi)."""
    K = rng.binomial(n, ths)
    return rng.binomial(K, phi)


def sample_genotype_dep(rng, ths, n, a, b):
    """HWE genotypes; het carriers detected w.p. a, hom w.p. b."""
    p = hwe_p(ths)
    pv = np.stack([2 * p * (1 - p), p * p, (1 - p) ** 2], axis=1)
    pv = pv / pv.sum(1, keepdims=True)
    M = rng.multinomial(n, pv)
    return rng.binomial(M[:, 0], a) + rng.binomial(M[:, 1], b), M[:, 0] + M[:, 1]


def sample_nested(rng, ths, n, d, g):
    """Returns (K_G, K_D, K_carrier) per site for n genomes (nested model)."""
    C = rng.binomial(n, ths)
    KG = rng.binomial(C, g)
    KD = rng.binomial(KG, d / g)
    return KG, KD, C


def sample_indep(rng, ths, n, d, g):
    pv = np.stack([ths * d * g, ths * d * (1 - g), ths * (1 - d) * g, 1 - ths * (d + g - d * g)], axis=1)
    M = rng.multinomial(n, pv)
    KG = M[:, 0] + M[:, 2]
    KD = M[:, 0] + M[:, 1]
    return KG, KD


def spectrum(K, kmax):
    return np.bincount(np.minimum(K, kmax + 1), minlength=kmax + 2)[: kmax + 1].astype(float)


# ---------------------------------------------------------------- Poisson-binomial (fixed depths)
def poisson_binomial_pmf(probs_g, kmax):
    """probs_g: (G, n) per-individual success probabilities for each grid
    point. Returns (G, kmax+1) exact pmf by dynamic programming."""
    G, n = probs_g.shape
    f = np.zeros((G, kmax + 2))
    f[:, 0] = 1.0
    for i in range(n):
        p = probs_g[:, i][:, None]
        f[:, 1:] = f[:, 1:] * (1 - p) + f[:, :-1] * p
        f[:, 0] = f[:, 0] * (1 - p[:, 0])
    return f[:, : kmax + 1]
