#!/usr/bin/env python3
"""Run all unseen-site estimators with bootstrap CIs on incidence spectra.

Input table columns: family, group, n_samples, k, n_sites (phase 1) or
n_loci instead of n_sites (phase 1b).  Output: long TSV with columns
family, group, n, m, estimator, quantity, estimate, ci_low, ci_high, B, bootstrap.

quantity: U (new sites), U_ge2 / U_ge5 (new sites with >= r carriers among the
m added individuals; zou_lp and gravel_lp* only), dU (marginal new sites from
one more individual after n+m: U(m+1)-U(m)), gravel_p_bins (LP bin parameter).
Estimates are naive (no detection-error correction).
"""
import sys, os, argparse, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np, pandas as pd
from unseen import io, bootstrap as BT


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spectrum", default="results/phase1/sfs_incidence.tsv")
    ap.add_argument("--family", nargs="+", default=None, help="default: all families in the table")
    ap.add_argument("--group", nargs="+", default=["ALL"])
    ap.add_argument("--m", nargs="+", type=int, default=None, help="explicit grid of added individuals")
    ap.add_argument("--t", nargs="+", type=float, default=[0.1, 0.25, 0.5, 1, 2, 3, 5, 7, 10],
                    help="grid of t=m/n (used if --m not given)")
    ap.add_argument("--mmax", type=int, default=None, help="drop grid points with m > mmax")
    ap.add_argument("--B", type=int, default=200)
    ap.add_argument("--boot", default="multinomial", choices=["multinomial", "poisson", "site"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--no-marginal", action="store_true")
    ap.add_argument("--estimators", nargs="+", default=list(BT.ALL_EST))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tab = io.read_table(a.spectrum)
    fams = a.family or sorted(tab.family.unique())
    rows = []
    for fam in fams:
        for grp in a.group:
            phi, n = io.spectrum(tab, fam, grp)
            ms = np.array(a.m) if a.m else np.unique(np.round(np.array(a.t) * n).astype(int))
            if a.mmax:
                ms = ms[ms <= a.mmax]
            res = BT.run(phi, n, ms, B=a.B, seed=a.seed, kind=a.boot, n_jobs=a.jobs,
                         estimators=tuple(a.estimators), marginal=not a.no_marginal)
            nfail = int(res.pop(("__meta__", "n_failed"))[0][0])
            for (est, q), (e, lo, hi) in res.items():
                if q == "p_bins":
                    q = "gravel_p_bins"
                for j, m in enumerate(ms):
                    if not np.isfinite(e[j]):
                        continue
                    rows.append(dict(family=fam, group=grp, n=n, m=int(m), estimator=est, quantity=q,
                                     estimate=e[j], ci_low=lo[j] if lo is not None else np.nan,
                                     ci_high=hi[j] if hi is not None else np.nan,
                                     B=a.B, bootstrap=a.boot))
            print(f"{fam} {grp} n={n}: done, failed bootstrap replicates: {nfail}/{a.B}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, sep="\t", index=False, float_format="%.6g")
    print("wrote", a.out, len(rows), "rows")


if __name__ == "__main__":
    main()
