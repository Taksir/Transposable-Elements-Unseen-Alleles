#!/usr/bin/env python3
"""Phase 3b task 1: coverage of nominal 95% genome-bootstrap intervals in simulation.

Genotype matrices are simulated with unseen.simulate.draw_genotypes (Bernoulli product with genome effects d_i,
Beta, mean 0.85, sd 0.13).  The per-genome carried-locus CV this gives (0.110 at n = 908, results/phase3b/genome_cv_calibration.tsv)
is MILDER than the real data (0.147-0.161, which includes ancestry); scenario *_het20 (sd 0.20) is closer to the real CV.
The truth is the expectation over genomes: Bernoulli product with carrier probability mean(d) * p(x).
Statistics: plain Good-Toulmin (series cut at i <= n/2, as in unseen.good_toulmin) at t = 0.1, 0.5, 1; next-genome
yield, two forms: Phi_1/n and GT at m = 1.  Methods compared: spectrum multinomial (existing), genome 'wr'
(with replacement), genome 'subsample' without replacement with frac 0.3, 0.5, 0.7.
Restartable: one TSV per scenario in results/phase3b/sim/.
Usage: python3 -I scripts/phase3b_bootstrap_sim.py [--R 300] [--B 200]
"""
import os, sys, argparse, warnings
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, multiprocessing as mp
from unseen import simulate as S, good_toulmin as G, bootstrap as BT

TS = (0.1, 0.5, 1.0)
STATS = ["GT_t0.1", "GT_t0.5", "GT_t1", "yield_phi1_over_n", "yield_GT_m1"]
METHODS = ["spectrum", "wr", "sub0.3", "sub0.5", "sub0.7"]
SCEN = {  # name: (density, n, het_sd)
    "real_like_n908": ("real_like", 908, 0.13),
    "real_like_n200": ("real_like", 200, 0.13),
    "neutral_n200": ("neutral", 200, 0.13),
    "real_like_n200_nohet": ("real_like", 200, 0.0),
    "real_like_n200_het20": ("real_like", 200, 0.20),
    "real_like_n908_het20": ("real_like", 908, 0.20),
}
MEAN_D = 0.85


EXTRA = False        # --extra: also SGT (Poisson and binomial smoothing) at t = 2, 4, 8
TS_EXTRA = (2.0, 4.0, 8.0)


def stat(phi, n):
    v = [G.good_toulmin(phi, n, t) for t in TS]
    v.append(phi[1] / n)
    v.append(G.good_toulmin(phi, n, 1.0 / n))
    if EXTRA:
        for sm in ("poisson", "binomial"):
            v += [G.sgt(phi, n, t, sm) for t in TS_EXTRA]
    return np.array(v)


def truth(dens, n):
    x, w = S.SCENARIOS[dens]()
    p = MEAN_D * S.carrier_prob(x)
    ms = [int(round(t * n)) for t in TS] + [1, 1]
    if EXTRA:
        ms += [int(round(t * n)) for t in TS_EXTRA] * 2
    return S.true_U_p(p, w, n, ms)


def one(args):
    dens, n, sd, i, B = args
    x, w = S.SCENARIOS[dens]()
    rng = np.random.default_rng(np.random.SeedSequence([sorted(S.SCENARIOS).index(dens), n, int(sd * 100), i]))
    d = S.genome_effects(n, MEAN_D, sd, rng) if sd > 0 else np.full(n, MEAN_D)
    C = S.draw_genotypes(x, w, n, rng, d)
    out = {}
    for meth in METHODS:
        seed = 1000 + i
        if meth == "spectrum":
            K = np.asarray(C.sum(1)).ravel().astype(int)
            phi = np.bincount(K, minlength=n + 1).astype(float)
            pt = stat(phi, n)
            ss = np.random.SeedSequence(seed).spawn(B)
            R = np.array([stat(BT.resample(phi, n, "multinomial", np.random.default_rng(s)), n) for s in ss])
            lo, hi = np.percentile(R, [2.5, 97.5], axis=0)
            se = R.std(0, ddof=1)
        else:
            if meth == "wr":
                r = BT.genome_bootstrap(C, stat, B=B, seed=seed, method="wr")
            else:
                r = BT.genome_bootstrap(C, stat, B=B, seed=seed, method="subsample", frac=float(meth[3:]))
            pt, lo, hi, se = r["point"], r["lo"], r["hi"], r["se"]
        out[meth] = (pt, lo, hi, se)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, default=300)
    ap.add_argument("--B", type=int, default=200)
    ap.add_argument("--extra", action="store_true", help="methods sub0.6/0.7/0.8 and SGT statistics at t = 2, 4, 8")
    ap.add_argument("--scen", nargs="+", default=list(SCEN))
    ap.add_argument("--outdir", default=os.path.join(ROOT, "results", "phase3b", "sim"))
    a = ap.parse_args()
    global EXTRA, METHODS, STATS
    if a.extra:
        EXTRA = True
        METHODS = ["sub0.6", "sub0.7", "sub0.8"]
        STATS = STATS + [f"SGT_{sm}_t{t:g}" for sm in ("poisson", "binomial") for t in TS_EXTRA]
    os.makedirs(a.outdir, exist_ok=True)
    for sc in a.scen:
        f = os.path.join(a.outdir, f"coverage_{sc}.tsv")
        if os.path.exists(f):
            print("skip", sc); continue
        dens, n, sd = SCEN[sc]
        tr = truth(dens, n)
        with mp.get_context("fork").Pool(4) as pool:
            res = pool.map(one, [(dens, n, sd, i, a.B) for i in range(a.R)], chunksize=1)
        rows = []
        for meth in METHODS:
            pt = np.array([r[meth][0] for r in res]); lo = np.array([r[meth][1] for r in res])
            hi = np.array([r[meth][2] for r in res]); se = np.array([r[meth][3] for r in res])
            for j, s in enumerate(STATS):
                emp_sd = pt[:, j].std(ddof=1)
                cen = pt[:, j].mean()
                rows.append(dict(scenario=sc, n=n, method=meth, statistic=s, R=a.R, B=a.B, truth=tr[j],
                                 mean_estimate=cen, rel_bias=(cen - tr[j]) / tr[j], empirical_sd=emp_sd,
                                 mean_boot_se=se[:, j].mean(), se_ratio=se[:, j].mean() / emp_sd,
                                 cover_truth=np.mean((lo[:, j] <= tr[j]) & (tr[j] <= hi[:, j])),
                                 cover_expectation_of_estimator=np.mean((lo[:, j] <= cen) & (cen <= hi[:, j])),
                                 mean_rel_width=np.mean((hi[:, j] - lo[:, j]) / pt[:, j])))
        pd.DataFrame(rows).to_csv(f, sep="\t", index=False, float_format="%.5g")
        print("wrote", f, flush=True)


if __name__ == "__main__":
    main()
