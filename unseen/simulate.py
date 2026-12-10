"""Simulation of incidence spectra with analytically known truth.

A scenario is a density of 'allele frequency' x on a fine grid: arrays
(x, w) with w = expected number of sites at each grid point.  Per-individual
carrier probability under Hardy-Weinberg is p = 1 - (1-x)^2 and q = 1-p.
Under the Bernoulli product model the expected number of sites unseen in n
individuals with >= r carriers among m further ones is
    U_r(n, m) = sum_g w_g q_g^n P(Bin(m, p_g) >= r)        (r = 1: U).
Data: site counts per grid point ~ Poisson(w_g) (random Poisson field), each
site's incidence ~ Bin(n, p_g); sites with incidence 0 are dropped.
"""
import numpy as np
from scipy import stats, special


def _grid(x_lo, x_hi=1.0 - 1e-9, per_decade=60):
    npts = int(np.log10(x_hi / x_lo) * per_decade) + 1
    x = np.logspace(np.log10(x_lo), np.log10(x_hi), npts)
    dlogx = np.diff(np.log(x)).mean()
    return x, dlogx


def neutral(theta=800.0, x_lo=5e-5):
    """Neutral-like density theta/x on [x_lo, 1): per-log-interval mass theta."""
    x, d = _grid(x_lo)
    return x, theta * d * np.ones_like(x)


def beta_mixture(N=6000.0, x_lo=1e-6):
    """Mixture 0.7*Beta(0.25, 40) + 0.3*Beta(1.0, 6), total N expected sites
    (truncated at x_lo, renormalised)."""
    x, d = _grid(x_lo)
    pdf = 0.7 * stats.beta.pdf(x, 0.25, 40) + 0.3 * stats.beta.pdf(x, 1.0, 6)
    w = pdf * x * d                      # density in log x measure
    return x, N * w / w.sum()


# fitted by scripts/fit_real_like.py to Alu/ALL locus-level spectrum (n=908)
REAL_LIKE_PARAMS = dict(A=817.415, a=1.21854, b=0.0, x_lo=1e-5)


def real_like(A=REAL_LIKE_PARAMS["A"], a=REAL_LIKE_PARAMS["a"], b=REAL_LIKE_PARAMS["b"],
              x_lo=REAL_LIKE_PARAMS["x_lo"]):
    """w(x) dx = A x^(-a) (1-x)^b dx.  Parameters (REAL_LIKE_PARAMS) were
    fitted to the Alu/ALL locus-level spectrum by scripts/fit_real_like.py."""
    x, d = _grid(x_lo)
    return x, A * x ** (1 - a) * (1 - x) ** b * d


def carrier_prob(x):
    return 1.0 - (1.0 - x) ** 2


def true_U(x, w, n, ms, r=1):
    p = carrier_prob(x)
    q = 1 - p
    out = []
    for m in np.atleast_1d(ms):
        m = int(m)
        tail = 1 - q ** m if r == 1 else stats.binom.sf(r - 1, m, p)
        out.append(float(np.sum(w * q ** n * tail)))
    return np.array(out)


def expected_spectrum(x, w, n):
    p = carrier_prob(x)
    k = np.arange(0, n + 1)
    return (w[None, :] * stats.binom.pmf(k[:, None], n, p[None, :])).sum(1)


def draw_spectrum(x, w, n, rng):
    """One realisation: returns phi (length n+1, phi[0]=0 = unobserved)."""
    p = carrier_prob(x)
    cnt = rng.poisson(w)
    # sites with tiny p are almost never seen; draw by grid point
    phi = np.zeros(n + 1)
    nz = cnt > 0
    for pg, c in zip(p[nz], cnt[nz]):
        k = rng.binomial(n, pg, size=c)
        phi += np.bincount(k, minlength=n + 1)
    phi[0] = 0
    return phi


SCENARIOS = {"neutral": neutral, "beta_mixture": beta_mixture, "real_like": real_like}


# ---------------------------------------------------------------------------
# Genotype-level simulation with genome heterogeneity (for genome-bootstrap checks)
# ---------------------------------------------------------------------------
def true_U_p(p, w, n, ms, r=1):
    """Like true_U but with the per-individual carrier probability p given directly."""
    q = 1 - p
    out = []
    for m in np.atleast_1d(ms):
        m = int(m)
        tail = 1 - q ** m if r == 1 else stats.binom.sf(r - 1, m, p)
        out.append(float(np.sum(w * q ** n * tail)))
    return np.array(out)


def genome_effects(n, mean=0.85, sd=0.10, rng=None):
    """Per-genome detection multipliers d_i in (0,1), Beta with the given mean and sd (sd = 0 -> all equal
    to mean).  Carrier probability of genome i at a site with population carrier probability p is d_i * p."""
    if sd <= 0:
        return np.full(n, float(mean))
    v = sd * sd
    k = mean * (1 - mean) / v - 1
    return rng.beta(mean * k, (1 - mean) * k, size=n)


def draw_genotypes(x, w, n, rng, d):
    """One realisation as a binary CSR matrix (observed sites x n genomes).  Site s with population carrier
    probability p_g is carried by genome i with probability d_i * p_g, independently (Bernoulli product with
    genome effects d).  The marginal carrier probability is mean(d) * p_g, which defines the truth
    (use true_U_p(mean_d * carrier_prob(x), ...)).  Only sites with >= 1 carrier are generated: the number
    of carriers is drawn from a zero-truncated Binomial(n, mean(d_realised) p_g) (Poisson-binomial
    approximated by the binomial) and the carrier genomes are chosen with probabilities proportional to d_i
    (Gumbel top-k).  This is an approximation for common sites, which do not affect the estimands."""
    import scipy.sparse as sp
    p = carrier_prob(x)
    dbar = d.mean()
    cnt = rng.poisson(w)
    logq = np.log1p(-np.clip(np.outer(p, d), 0, 1 - 1e-12)).sum(1)
    p_obs = -np.expm1(logq)
    obs = rng.binomial(cnt, np.clip(p_obs, 0, 1))
    ks = []
    kk = np.arange(1, n + 1)
    for g in np.nonzero(obs)[0]:
        pm = stats.binom.pmf(kk, n, min(dbar * p[g], 1.0))
        s = pm.sum()
        if s <= 0:
            continue
        ks.append(rng.choice(kk, size=obs[g], p=pm / s))
    if not ks:
        return sp.csr_matrix((0, n), dtype=np.int8)
    k = np.concatenate(ks)
    logd = np.log(d)
    rows, cols = [], []
    chunk = 4000
    r0 = 0
    for a in range(0, len(k), chunk):
        kc = k[a:a + chunk]
        keys = logd[None, :] - np.log(-np.log(rng.random((len(kc), n))))
        order = np.argsort(-keys, axis=1)
        for j in range(len(kc)):
            c = order[j, :kc[j]]
            rows.append(np.full(len(c), r0 + j))
            cols.append(c)
        r0 += len(kc)
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    return sp.csr_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(len(k), n))
