#!/usr/bin/env python3
"""Phase 3b task 2: genome-bootstrap baseline of the unseen-locus estimators on the real data.

One cell = (unit, flag rule, family, group, origin).  Writes one TSV per cell to
/home/user/tp2/work/phase3b/cells/ (restartable: existing cells are skipped); scripts/phase3b_assemble.py builds the
tables in results/phase3b/.
Usage: python3 -I scripts/phase3b_run.py --unit locus --flag main [--B 200] [--method subsample --frac 0.7]
Prediction target: growth of the genotype spectrum of this pipeline, not of the latent allele count.
"""
import os, sys, argparse, warnings, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import phase3b_lib as L
from unseen import bootstrap as BT

CELLS = "/home/user/tp2/work/phase3b/cells"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", choices=["locus", "allele"], default="locus")
    ap.add_argument("--flag", choices=list(L.FLAG_MODES), default="main")
    ap.add_argument("--B", type=int, default=200)
    ap.add_argument("--method", default="subsample")
    ap.add_argument("--frac", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--estimators", nargs="+", default=["gt", "zou", "gravel"], choices=["gt", "zou", "gravel"])
    ap.add_argument("--families", nargs="+", default=L.FAMILIES)
    ap.add_argument("--groups", nargs="+", default=L.GROUPS)
    ap.add_argument("--origins", nargs="+", default=L.ORIGINS)
    a = ap.parse_args()
    os.makedirs(CELLS, exist_ok=True)
    d = L.load_all()
    names = L.stat_names()
    stat = L.make_stat(tuple(a.estimators))
    for fam in a.families:
        for grp in a.groups:
            for org in a.origins:
                f = os.path.join(CELLS, f"{a.unit}__{a.flag}__{fam}__{grp}__{org}.tsv")
                if os.path.exists(f):
                    continue
                M = L.cell_matrix(d, a.unit, fam, org, a.flag, grp)
                n = M.shape[1]
                t0 = time.time()
                if M.shape[0] < 20:
                    print("too few units", fam, grp, org, M.shape[0], flush=True)
                    r = dict(point=np.full(len(names), np.nan), lo=np.full(len(names), np.nan),
                             hi=np.full(len(names), np.nan), se=np.full(len(names), np.nan), n_failed=-1)
                    K = np.asarray(M.sum(1)).ravel()
                    r["point"][0] = len(K)
                else:
                    r = BT.genome_bootstrap(M, stat, B=a.B, seed=a.seed, method=a.method, frac=a.frac, n_jobs=a.jobs)
                df = pd.DataFrame(dict(unit=a.unit, flag_rule=a.flag, family=fam, group=grp, origin=org, n_genomes=n,
                                       n_units_with_carrier=M.shape[0], statistic=names, estimate=r["point"],
                                       ci_low=r["lo"], ci_high=r["hi"], boot_se=r["se"], B=a.B,
                                       n_failed_replicates=r["n_failed"], n_valid_replicates=r.get("n_valid", np.full(len(names), np.nan)), bootstrap=f"{a.method}{a.frac if a.method=='subsample' else ''}"))
                df.to_csv(f + ".tmp", sep="\t", index=False, float_format="%.6g")
                os.replace(f + ".tmp", f)
                print(f"{a.unit} {a.flag} {fam} {grp} {org} n={n} units={M.shape[0]} {time.time()-t0:.0f}s failed={r['n_failed']}", flush=True)


if __name__ == "__main__":
    main()
