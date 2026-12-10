"""Chiu-Chao (PeerJ 2016, Eq. 5) estimate of the singleton count from f2, f3, f4, per family and origin.

  f1_CC = 2 f2^2 / (3 f3) + 2 f2 (f2 / (3 f3) - f3 / (4 f4))        (their Eq. 5, large-n form)
  f1_LB = 2 (n-2) f2^2 / (3 (n-1) f3)                                 (their Eq. 4b, Cauchy-Schwarz lower bound)
The Cauchy-Schwarz step holds for incidence counts (a Bernoulli product over genomes) as written; the bias term
uses Good-Turing approximations that are large-n forms, as in the paper. Here f_k = Phi_k of the 908 genomes.

Comparison: observed f1 / f1_CC with a genome bootstrap interval of the linearised statistic (B = 2000,
phase2b_lib.site_genome_boot). Benchmark: the same ratio expected with no detection error under a pure power law
E f_k ∝ Gamma(k - sigma)/k! (Poisson regime), with sigma fitted to f2..f5 by conditional maximum likelihood, and on
an exact binomial grid (n = 908, sigma = 0.5). A smoothness-model prediction of f1 from f2..f5 under the same
power law, f1_PL = 2 f2 / (1 - sigma_hat), and the implied pi(1)_PL = f1 / f1_PL, are also given.

Output: results/phase2b/chiu_chao_singletons.tsv.  Run: python3 -I scripts/phase2b_chiu_chao.py
"""
import os
import sys

import numpy as np
from scipy import optimize, special

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase2b_lib as L
from unseen_core import powerlaw_grid, hwe_theta, binom_pmf_matrix

OUT = os.path.join(L.ROOT, "results", "phase2b")
KFIT = (2, 3, 4, 5)


def cc(phi, n):
    f2, f3, f4 = phi[2], phi[3], phi[4]
    return 2 * f2 ** 2 / (3 * f3) + 2 * f2 * (f2 / (3 * f3) - f3 / (4 * f4))


def cc_lb(phi, n):
    return 2 * (n - 2) * phi[2] ** 2 / (3 * (n - 1) * phi[3])


def pl_weights(sig, ks):
    ks = np.asarray(ks, float)
    return np.exp(special.gammaln(ks - sig) - special.gammaln(ks + 1))


def fit_sigma(phi):
    f = np.array([phi[k] for k in KFIT])

    def nll(s):
        w = pl_weights(s, KFIT)
        return -np.sum(f * np.log(w / w.sum()))
    return optimize.minimize_scalar(nll, bounds=(-0.99, 0.99), method="bounded").x


def pl_f1(phi, n):
    return 2 * phi[2] / (1 - fit_sigma(phi))


def pl_ratio_cc(sig):
    """E f1 / f1_CC(E f) under the pure power law in the Poisson regime (scale-free)."""
    e = pl_weights(sig, (1, 2, 3, 4))
    return e[0] / cc(np.concatenate([[0.0], e]), 10 ** 9)


def grad(fun, phi, ks=(1, 2, 3, 4, 5)):
    """Numerical gradient of a smooth function of the spectrum (it uses Phi_1..Phi_5 only)."""
    g = np.zeros(len(phi))
    for k in ks:
        e = max(1e-4 * phi[k], 1e-3)
        up, dn = phi.copy(), phi.copy()
        up[k] += e
        dn[k] -= e
        g[k] = (fun(up) - fun(dn)) / (2 * e)
    return g


def lin_boot(value, phi, c, fun, rng, B=2000):
    """Interval of a smooth spectrum statistic: linearised site+genome bootstrap, centred at the statistic.

    site_genome_boot returns draws of h . Phi* with h the gradient, so the interval is shifted by value - h . Phi."""
    S, se, lo, hi, _, _ = L.site_genome_boot(phi, c, grad(fun, phi), B, rng)
    return se, value + (lo - S), value + (hi - S)


def main():
    rng = np.random.default_rng(1604)
    C, fam, orig = L.load_carriers()
    n = C.shape[1]
    K_all = np.asarray(C.sum(1)).ravel().astype(int)
    # exact-grid benchmark: no detection error
    p, w = powerlaw_grid(0.5, 10 ** 6)
    e = (w[:, None] * binom_pmf_matrix(n, hwe_theta(p), 6)).sum(0)
    grid_ratio = e[1] / cc(e, n)
    rows = []
    for f in L.FAMILIES:
        for o in ("ont_only", "panel_seeded"):
            sel = (fam == f) & (orig == o)
            K = K_all[sel]
            phi = L.spectrum(K, n)
            c = L.per_genome_counts(C[np.where(sel)[0], :], K, n)
            out = dict(family=f, origin=o, f1=phi[1], f2=phi[2], f3=phi[3], f4=phi[4], f5=phi[5])
            out["f1_CC"] = cc(phi, n)
            out["f1_LB"] = cc_lb(phi, n)
            ratio = phi[1] / out["f1_CC"]
            se, lo, hi = lin_boot(ratio, phi, c, lambda q: q[1] / cc(q, n), rng)
            out.update(obs_over_CC=ratio, obs_over_CC_se=se, obs_over_CC_lo=lo, obs_over_CC_hi=hi)
            sig = fit_sigma(phi)
            out["sigma_fit_f2_f5"] = sig
            out["benchmark_obs_over_CC_powerlaw"] = pl_ratio_cc(sig)
            out["benchmark_obs_over_CC_grid_sigma0.5"] = grid_ratio
            f1pl = pl_f1(phi, n)
            se2, lo2, hi2 = lin_boot(phi[1] / f1pl, phi, c, lambda q: q[1] / pl_f1(q, n), rng)
            out.update(f1_PL=f1pl, pi1_PL=phi[1] / f1pl, pi1_PL_se=se2, pi1_PL_lo=lo2, pi1_PL_hi=hi2)
            bench = out["benchmark_obs_over_CC_powerlaw"]
            out["CC_direction_vs_1"] = "above 1 (more singletons than CC)" if lo > 1 else (
                "below 1 (fewer singletons than CC)" if hi < 1 else "interval contains 1")
            out["CC_vs_powerlaw_benchmark"] = "above benchmark" if lo > bench else (
                "below benchmark" if hi < bench else "interval contains benchmark")
            rows.append(out)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()})
    cols = list(rows[0].keys())
    with open(os.path.join(OUT, "chiu_chao_singletons.tsv"), "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(f"{r[c_]:.6g}" if isinstance(r[c_], (float, np.floating)) else str(r[c_])
                               for c_ in cols) + "\n")


if __name__ == "__main__":
    main()
