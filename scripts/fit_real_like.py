"""Fit the 'real-like' simulation density w(x)dx = A x^-a (1-x)^b dx (x_lo=1e-5)
to the Alu/ALL locus-level spectrum (results/phase1b/sfs_incidence_locus50.tsv)
by least squares on log(phi_k), k = 1..300 with phi_k >= 5.  Prints the fitted constants that
are hard-coded in unseen/simulate.py::REAL_LIKE_PARAMS."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy import optimize
from unseen import io, simulate as S

t = io.read_table("results/phase1b/sfs_incidence_locus50.tsv")
phi, n = io.spectrum(t, "Alu", "ALL")
K = np.arange(1, 301)
K = K[phi[K] >= 5]   # log-fit only on classes with >= 5 sites


def model(par):
    logA, a, b = par
    x, w = S.real_like(np.exp(logA), a, b)
    return S.expected_spectrum(x, w, n)[K]


res = optimize.least_squares(lambda p: np.log(model(p)) - np.log(phi[K]), [np.log(1000.), 1.0, 5.0], bounds=([0, 0.0, 0.0], [20, 2.0, 50.0]))
print("n=", n, "A=%.6g a=%.6g b=%.6g" % (np.exp(res.x[0]), res.x[1], res.x[2]), "rmse_log=%.4f" % np.sqrt(np.mean(res.fun ** 2)))
x, w = S.real_like(np.exp(res.x[0]), res.x[1], res.x[2])
print("expected sites seen:", S.expected_spectrum(x, w, n)[1:].sum(), "observed:", phi[1:].sum())
