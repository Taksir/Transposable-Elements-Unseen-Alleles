"""Gravel 2014: LP bounds on future discovery and the harmonic jackknife.

Source read: Gravel 2014 Genetics 197:601, via the arXiv version 1403.3414
(main text, Table 2, Table 3, Appendix 'Jackknife equivalence', 'Linear
programming bounds').  The online Supplement and Mathematica code were not read.

LP (Table 2, Eq. 3).  Think of the n sampled units as a random (hypergeometric)
subset of a population of M >= n + m units.  Variables Phi_M(i), i = 1..M
(number of sites carried by exactly i of the M units; >= 0).  Constraints
    phi_n(j) = sum_i A[j, i] Phi_M(i),   A[j,i] = C(i,j) C(M-i,n-j) / C(M,n).
Objective (discovery in N = n+m units): V(N) = sum_{i>=1} (A_{M,N} Phi_M)(i)
(Gravel's number of variants in N units, "c_N A_{M,N} Phi_M"); the expected
number of NEW sites is U(n,m) = V(N) - sum_j phi_n(j).  Min and max of the
objective give the lower and upper bound; the point predictor Gravel uses is
their average.  The equality constraints are coarsened as in the paper
('bin-merging'): the first p observed-count bins j = 1..p kept intact, then
bins of size 2, 4, 8, ... ; p is chosen as large as possible without making
the LP infeasible (found by doubling then bisection; feasibility is monotone
in p).  M = n + m_max (the 'M > N' strategy) so one constraint set serves all
targets N <= M.  Frequency-class versions U_r (new sites with >= r carriers in
the m added units) are linear in Phi_M too, so the same LP gives bounds on them.

Adaptation to incidence data: 'chromosomes' of the paper are individuals and a
site is 'present' in a unit if the individual carries the insertion.
Gravel's infinite-sites model is stated for haploid units with allele
frequency f; the hypergeometric/binomial sampling of units is identical.

Harmonic jackknife (Appendix): V(s) = sum_{i=0}^{p} b_i H(s)^i, H(s) =
sum_{i=1}^{s-1} 1/i; b_i solved from V(n) - V(n-j) = sum_i b_i (H(n)^i -
H(n-j)^i), j = 1..p, where V(n)-V(n-j) is estimated from the spectrum by
down-sampling; prediction V(N)-V(n) = sum_i b_i (H(N)^i - H(n)^i).
The order p is not stated in the text I read; p = 3 is my default.
"""
import numpy as np
from scipy import optimize, special

_cache = {}


def _lc(a, b):
    """log C(a, b), -inf where invalid."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = (b >= 0) & (b <= a) & (a >= 0)
    with np.errstate(invalid="ignore"):
        v = special.gammaln(a + 1) - special.gammaln(b + 1) - special.gammaln(a - b + 1)
    return np.where(ok, v, -np.inf)


def _A(n, M):
    key = ("A", n, M)
    if key not in _cache:
        j = np.arange(1, n + 1)[:, None]
        i = np.arange(1, M + 1)[None, :]
        _cache[key] = np.exp(_lc(i, j) + _lc(M - i, n - j) - _lc(M, n))
    return _cache[key]


def _bins(n, p):
    """list of (lo, hi) inclusive observed-count bins: p singletons then
    doubling sizes 2, 4, ..."""
    p = min(p, n)
    b = [(j, j) for j in range(1, p + 1)]
    lo, size = p + 1, 2
    while lo <= n:
        hi = min(n, lo + size - 1)
        b.append((lo, hi))
        lo = hi + 1
        size *= 2
    return b


def _objective(n, m, M, r=1):
    """coefficients c_i, i=1..M: expected contribution of a site with i
    carriers among M to the number of NEW sites with >= r carriers among the m
    added units (sampling n then m disjoint random units from M)."""
    key = ("c", n, m, M, r)
    if key not in _cache:
        i = np.arange(1, M + 1).astype(float)
        p0n = np.exp(_lc(M - i, n) - _lc(M, n))
        s = np.zeros_like(i)
        for b in range(0, r):
            # P(0 carriers in n-group, exactly b in m-group)
            lg = (_lc(i, b) + _lc(M - i, m - b) + _lc(M - i - (m - b), n)
                  - _lc(M, m) - _lc(M - m, n))
            s += np.exp(lg)
        _cache[key] = p0n - s
    return _cache[key]


fallbacks = {"solver": 0, "p_reduced": 0}


def _lp1(phi, n, M, p, c, sense, method="highs"):
    A = _A(n, M)
    bins = _bins(n, p)
    Ab = np.vstack([A[lo - 1:hi].sum(0) for lo, hi in bins])
    bb = np.array([phi[lo:hi + 1].sum() for lo, hi in bins])
    return optimize.linprog(sense * c, A_eq=Ab, b_eq=bb, bounds=(0, None), method=method)


def _lp(phi, n, M, p, c, sense, robust=False):
    """Solve one LP.  robust=True: on numerical failure (status other than
    optimal / infeasible) retry other HiGHS solvers, then halve p."""
    res = _lp1(phi, n, M, p, c, sense)
    if not robust or res.status == 0:
        return res
    for method in ("highs-ds", "highs-ipm"):
        fallbacks["solver"] += 1
        res = _lp1(phi, n, M, p, c, sense, method)
        if res.status == 0:
            return res
    while p > 1:
        p = max(1, p // 2)
        fallbacks["p_reduced"] += 1
        res = _lp1(phi, n, M, p, c, sense)
        if res.status == 0:
            return res
    return res


def choose_p(phi, n, M):
    """Largest p (number of un-merged low-count bins) with a feasible LP."""
    c = _objective(n, 1, M, 1)

    def feas(p):
        return _lp(phi, n, M, p, c, 1).status == 0

    if not feas(1):
        return 0
    lo, hi = 1, 2
    while hi <= n and feas(hi):
        lo, hi = hi, hi * 2
    hi = min(hi, n + 1)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if feas(mid):
            lo = mid
        else:
            hi = mid
    return lo


def gravel_lp(phi, n, ms, r=1, M=None, p=None):
    """Return (lower, upper, p_used) arrays for the expected number of new
    sites U_r(n, m), m in ms.  p=None -> chosen by feasibility search."""
    ms = np.atleast_1d(ms).astype(int)
    if M is None:
        M = n + int(ms.max())
    if p is None:
        p = choose_p(phi, n, M)
    lo, hi = [], []
    for m in ms:
        c = _objective(n, int(m), M, r)
        a = _lp(phi, n, M, p, c, 1, robust=True)
        b = _lp(phi, n, M, p, c, -1, robust=True)
        lo.append(a.fun if a.status == 0 else np.nan)
        hi.append(-b.fun if b.status == 0 else np.nan)
    return np.array(lo), np.array(hi), p


def _H(s):
    return special.digamma(s) + np.euler_gamma     # sum_{i=1}^{s-1} 1/i


def harmonic_jackknife(phi, n, ms, order=3):
    """Gravel's harmonic jackknife projection of U(n, m)."""
    ms = np.atleast_1d(ms)
    ph = np.asarray(phi, float)
    k = np.arange(1, n + 1)
    D = np.zeros(order)
    for j in range(1, order + 1):
        # P(site with k carriers has all carriers among the j removed units)
        pl = np.exp(_lc(j, k) - _lc(n, k))
        D[j - 1] = np.sum(ph[1:n + 1] * pl)
    Hn = _H(n)
    Mat = np.array([[Hn ** i - _H(n - j) ** i for i in range(1, order + 1)]
                    for j in range(1, order + 1)])
    b = np.linalg.solve(Mat, D)
    out = []
    for m in ms:
        HN = _H(n + int(m))
        out.append(sum(b[i - 1] * (HN ** i - Hn ** i) for i in range(1, order + 1)))
    return np.array(out)
