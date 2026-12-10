"""Estimator suite and bootstrap confidence intervals.

Resampling schemes (all operate on the spectrum phi[1..n]; the unobserved
class phi[0] is never resampled):
  'multinomial' (default, parametric): N_obs = sum_k phi_k is held fixed and
        the sites are redistributed over k = 1..n with probabilities
        phi_k / N_obs (multinomial).  This is a parametric bootstrap from the
        fitted spectrum, conditional on the number of observed sites.
  'poisson'     (parametric, random-Poisson-field): phi*_k ~ Poisson(phi_k)
        independently, so the number of observed sites varies too.
  'site'        (site-level nonparametric): sites are resampled with
        replacement from the list of N_obs observed sites (each site is
        represented by its incidence k).  Given only the spectrum this has
        the same law as 'multinomial'; it is implemented separately
        (explicit resampling of per-site rows) so a site-level table can be
        plugged in.  Resampling individuals (which captures sample-to-sample
        variation and linkage between sites) needs the genotype matrix; see the
        genome-level bootstrap at the end of this module (genome_bootstrap).
Percentile intervals; B replicates; seeded via numpy SeedSequence; parallel
with a process pool (default 4 workers).
"""
import numpy as np
import multiprocessing as mp
from . import good_toulmin, zou_lp, gravel

ALL_EST = ("gt_plain", "sgt_poisson", "sgt_binomial", "zou_lp", "gravel_lp", "gravel_jackknife")
QUANT_R = {"U": 1, "U_ge2": 2, "U_ge5": 5}


def resample(phi, n, kind, rng):
    k = np.arange(1, n + 1)
    ph = np.asarray(phi, float)[1:n + 1]
    N = int(round(ph.sum()))
    out = np.zeros(n + 1)
    if kind == "multinomial":
        out[1:] = rng.multinomial(N, ph / ph.sum())
    elif kind == "poisson":
        out[1:] = rng.poisson(ph)
    elif kind == "site":
        sites = np.repeat(k, np.round(ph).astype(int))
        pick = rng.integers(0, len(sites), size=len(sites))
        out[1:] = np.bincount(sites[pick], minlength=n + 1)[1:]
    else:
        raise ValueError(kind)
    return out


def suite(phi, n, ms, estimators=ALL_EST, r_list=(1, 2, 5), marginal=True, zou_kw=None, jk_order=3):
    """Run all estimators at m in ms. Returns dict {(estimator, quantity): array}.
    Quantities: 'U' (new sites), 'U_ge2'/'U_ge5' (new sites with >= r carriers
    among the m added; only estimators that support it), 'dU' (marginal new
    sites contributed by one more individual after n+m: U(m+1)-U(m))."""
    ms = np.asarray(ms, int)
    mm = np.unique(np.concatenate([ms, ms + 1])) if marginal else ms
    idx = {int(m): i for i, m in enumerate(mm)}
    sel = np.array([idx[int(m)] for m in ms])
    sel1 = np.array([idx[int(m) + 1] for m in ms]) if marginal else None
    out = {}

    def put(est, q, vals, sgt_like=False):
        vals = np.asarray(vals, float)
        out[(est, q)] = vals[sel]
        if q == "U" and marginal:
            d = vals[sel1] - vals[sel]
            if sgt_like:
                # plain GT (t <= 1) and smoothed GT (t > 1) are different
                # estimators; a difference across t = 1 is not a derivative
                d = np.where((ms / n <= 1.0) & ((ms + 1) / n > 1.0), np.nan, d)
            out[(est, "dU")] = d

    ts = mm / n
    if "gt_plain" in estimators:
        v = np.array([good_toulmin.good_toulmin(phi, n, t) if t <= 1 else np.nan for t in ts])
        put("gt_plain", "U", v, sgt_like=True)
    for sm in ("poisson", "binomial"):
        if "sgt_" + sm in estimators:
            put("sgt_" + sm, "U", [good_toulmin.sgt(phi, n, t, sm) for t in ts], sgt_like=True)
    if "zou_lp" in estimators:
        f = zou_lp.fit(phi, n, m_max=int(mm.max()), **(zou_kw or {}))
        for q, r in QUANT_R.items():
            if r in r_list:
                put("zou_lp", q, zou_lp.predict(f, mm, r))
    if "gravel_lp" in estimators:
        M = n + int(mm.max())
        p = gravel.choose_p(phi, n, M)
        for q, r in QUANT_R.items():
            if r in r_list:
                lo, hi, _ = gravel.gravel_lp(phi, n, mm, r=r, M=M, p=p)
                put("gravel_lp_lower", q, lo)
                put("gravel_lp_upper", q, hi)
                put("gravel_lp", q, (lo + hi) / 2)
        out[("gravel_lp", "p_bins")] = np.full(len(ms), float(p))
    if "gravel_jackknife" in estimators:
        put("gravel_jackknife", "U", gravel.harmonic_jackknife(phi, n, mm, jk_order))
    return out


_G = {}


def _work(args):
    i, seed = args
    rng = np.random.default_rng(seed)
    ph = resample(_G["phi"], _G["n"], _G["kind"], rng)
    try:
        return suite(ph, _G["n"], _G["ms"], **_G["kw"])
    except Exception as e:  # LP failure etc. -> NaN replicate
        return {"__error__": repr(e)}


def run(phi, n, ms, B=200, seed=1, kind="multinomial", n_jobs=4, level=0.95, **kw):
    """Point estimates and percentile bootstrap CIs.
    Returns dict {(estimator, quantity): (est, lo, hi)} (arrays over ms).
    Gravel bounds: CI of 'gravel_lp' (midpoint) is the percentile interval of
    the midpoint; 'gravel_lp_lower'/'_upper' have their own percentile CIs."""
    ms = np.asarray(ms, int)
    point = suite(phi, n, ms, **kw)
    if B <= 0:
        return {k: (v, np.full_like(v, np.nan), np.full_like(v, np.nan)) for k, v in point.items()}
    seeds = np.random.SeedSequence(seed).spawn(B)
    _G.update(phi=phi, n=n, ms=ms, kind=kind, kw=kw)
    jobs = [(i, s) for i, s in enumerate(seeds)]
    if n_jobs > 1:
        with mp.get_context("fork").Pool(n_jobs) as pool:
            reps = pool.map(_work, jobs, chunksize=1)
    else:
        reps = [_work(j) for j in jobs]
    bad = [r["__error__"] for r in reps if "__error__" in r]
    a = (1 - level) / 2 * 100
    res = {}
    for key, est in point.items():
        arr = np.array([r[key] for r in reps if key in r])
        if len(arr) == 0:
            lo = hi = np.full_like(est, np.nan)
        else:
            lo, hi = np.nanpercentile(arr, [a, 100 - a], axis=0)
        res[key] = (est, lo, hi)
    res[("__meta__", "n_failed")] = (np.array([len(bad)]), None, None)
    return res


# ---------------------------------------------------------------------------
# Genome-level (column) bootstrap on a carrier matrix
# ---------------------------------------------------------------------------
# C is a scipy.sparse CSR matrix, sites (loci) x genomes, entries 0/1 (carrier).
# stat(phi, n) -> 1-D float array of statistics computed on an incidence
# spectrum phi (length n+1) of n genomes.
#
# Methods
#   'subsample' (recommended, frac = 0.7 chosen by simulation, see results/phase3b/README.md): draw n' = round(frac * n) genomes WITHOUT
#        replacement, recompute the spectrum, apply stat at n' (same t = m/n'),
#        and rescale the deviations of the replicates about their mean to the
#        full sample:  stat_boot = stat(n) * (1 + kappa * (r / mean(r) - 1)),
#        kappa = sqrt(n' / (n - n')) (the finite-population-correction ratio
#        Var_n / Var_subsample for a smooth statistic; kappa = 1 at frac 0.5).
#        No genome is ever duplicated, so singletons stay singletons.
#   'wr' (not recommended; kept to document the bias): resample n genomes
#        WITH replacement and count weights.  A genome drawn twice turns its
#        private loci into doubletons, a genome drawn 0 times removes them, so
#        Phi_1* is about 0.37 of Phi_1 + spill-over; the replicate distribution
#        is shifted and its percentile interval is not centred on the estimate.
_GG = {}


def genome_spectrum(C, rng, method="subsample", frac=0.7):
    """One genome-resampled spectrum.  Returns (phi, n_eff)."""
    n = C.shape[1]
    if method == "wr":
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(np.int64)
        n_eff = n
    elif method == "subsample":
        n_eff = int(round(frac * n))
        w = np.zeros(n, np.int64)
        w[rng.choice(n, n_eff, replace=False)] = 1
    else:
        raise ValueError(method)
    K = np.asarray(C @ w).ravel().astype(np.int64)
    return np.bincount(K, minlength=n_eff + 1)[:n_eff + 1].astype(float), n_eff


def _gwork(seed):
    rng = np.random.default_rng(seed)
    ph, ne = genome_spectrum(_GG["C"], rng, _GG["method"], _GG["frac"])
    try:
        return np.asarray(_GG["stat"](ph, ne), float)
    except Exception:
        return np.full(_GG["nstat"], np.nan)


def genome_bootstrap(C, stat, B=200, seed=1, method="subsample", frac=0.7, n_jobs=1, level=0.95,
                     return_reps=False):
    """Genome-level bootstrap.  Returns dict(point, lo, hi, se, n_failed[, reps]); arrays over the
    components of stat().  See the block comment above for the methods."""
    n = C.shape[1]
    K = np.asarray(C @ np.ones(n, np.int64)).ravel().astype(np.int64)
    phi = np.bincount(K, minlength=n + 1)[:n + 1].astype(float)
    point = np.asarray(stat(phi, n), float)
    seeds = np.random.SeedSequence(seed).spawn(B)
    _GG.update(C=C, stat=stat, method=method, frac=frac, nstat=len(point))
    if n_jobs > 1:
        with mp.get_context("fork").Pool(n_jobs) as pool:
            reps = np.array(pool.map(_gwork, seeds, chunksize=max(1, B // (4 * n_jobs))))
    else:
        reps = np.array([_gwork(s) for s in seeds])
    fin = np.isfinite(point)       # statistics that are structurally undefined (NaN at the point) are skipped
    ok = np.isfinite(reps[:, fin]).all(1)
    R = reps
    a = (1 - level) / 2 * 100
    if method == "subsample":
        ne = int(round(frac * n))
        kappa = np.sqrt(ne / (n - ne))
        mu = np.nanmean(R, 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(mu != 0, R / mu - 1.0, 0.0)
        Rb = point * (1.0 + kappa * rel)
    else:
        Rb = R
    lo, hi = np.nanpercentile(Rb, [a, 100 - a], axis=0)
    out = dict(point=point, lo=lo, hi=hi, se=np.nanstd(Rb, 0, ddof=1), n_failed=int((~ok).sum()), n_valid=np.isfinite(R).sum(0))
    if return_reps:
        out["reps"] = Rb
    return out
