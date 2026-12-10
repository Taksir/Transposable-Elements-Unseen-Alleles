"""UnseenEst-style linear-programming estimate of the frequency histogram.

Sources actually read:
  * Zou et al. 2016 Nat Commun 7:13293 (Europe PMC full text, PMC5095512):
    main text and Methods.  The Methods give the objective only in words:
    choose h(x) on a discrete frequency set so that the expected
    fingerprint sum_x h(x) bin(x,k,i) is as close as possible to the observed
    F_i; predictions use the binomial model.  The equation images and the
    Supplementary Notes (1-6) were NOT available/read.
  * Valiant & Valiant 2013 NIPS ("Estimating the unseen") was NOT read.
What is implemented (my reconstruction, documented as such):
  Stage 1: min sum_i |sum_j h_j Bin(i; n, x_j) - F_i| / sqrt(F_i + 1)
           over i = 1..K (weights follow the Valiant-Valiant convention as I
           recall it; this weighting is an assumption).
  Stage 2: among h with stage-1 objective <= opt + alpha, minimise the total
           number of sites sum_j h_j (Occam / minimum-support rule of
           Valiant & Valiant; assumption: Zou's main text does not state it).
  Grid: geometric in the per-individual carrier probability p from
        p_min = 1/(2 (n + m_max)) to p_hi = min(1, 2K/n), ratio 1.06.
  Fit rows i = 1..K, K = min(n, k_cut) (default 80); sites seen more than K
  times are not modelled (their chance of being 'new' is ~ (1-K/n)^n ~ 0).
  No sum-to-one constraint (incidence data: sites are not a distribution).
Prediction: U_r(n, m) = sum_j h_j (1-p_j)^n P(Bin(m, p_j) >= r)
(new sites, unseen in n, with >= r carriers among the m additional
individuals; r = 1 is U).
"""
import numpy as np
from scipy import stats, optimize


def make_grid(n, m_max, ratio=1.06, k_cut=80):
    p_min = 1.0 / (2.0 * (n + m_max))
    K = min(n, k_cut)
    p_hi = min(1.0, 2.0 * K / n)
    npts = int(np.ceil(np.log(p_hi / p_min) / np.log(ratio))) + 1
    g = p_min * ratio ** np.arange(npts)
    # for n < 2 * k_cut the geometric grid overshoots 1 (binomial pmf is NaN there): drop points above 1
    return g[g <= 1.0], K


def fit(phi, n, m_max=None, ratio=1.06, k_cut=80, alpha=0.5):
    """Return dict(p=grid, h=histogram (expected # sites per grid point),
    obj=stage-1 optimum, status)."""
    if m_max is None:
        m_max = 10 * n
    p, K = make_grid(n, m_max, ratio, k_cut)
    J = len(p)
    i = np.arange(1, K + 1)
    A = stats.binom.pmf(i[:, None], n, p[None, :])      # K x J
    F = np.asarray(phi, float)[1:K + 1]
    w = 1.0 / np.sqrt(F + 1.0)
    # variables: h (J), e (K) with  |A h - F| <= e
    c1 = np.concatenate([np.zeros(J), w])
    I = np.eye(K)
    A_ub = np.block([[A, -I], [-A, -I]])
    b_ub = np.concatenate([F, -F])
    bounds = [(0, None)] * (J + K)
    r1 = optimize.linprog(c1, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if r1.status != 0:
        raise RuntimeError("Zou LP stage 1 failed: " + r1.message)
    opt = r1.fun
    c2 = np.concatenate([np.ones(J), np.zeros(K)])
    A2 = np.vstack([A_ub, c1[None, :]])
    b2 = np.concatenate([b_ub, [opt + alpha]])
    r2 = optimize.linprog(c2, A_ub=A2, b_ub=b2, bounds=bounds, method="highs")
    if r2.status != 0:
        raise RuntimeError("Zou LP stage 2 failed: " + r2.message)
    return dict(p=p, h=r2.x[:J], obj=opt, K=K, n=n)


def predict(fitres, ms, r=1):
    """Expected number of new sites (unseen in n) with >= r carriers in m more."""
    p, h, n = fitres["p"], fitres["h"], fitres["n"]
    q = 1.0 - p
    out = []
    for m in np.atleast_1d(ms):
        m = int(m)
        if r == 1:
            tail = 1.0 - q ** m
        else:
            tail = stats.binom.sf(r - 1, m, p)
        out.append(float(np.sum(h * q ** n * tail)))
    return np.array(out)


def zou_lp(phi, n, ms, r=1, **kw):
    ms = np.atleast_1d(ms)
    f = fit(phi, n, m_max=int(max(ms)), **kw)
    return predict(f, ms, r)
