#!/usr/bin/env python3
"""Phase 3b: on the real data (loci, main flag rule, all origins) compare the genome-level (subsample 0.7) bootstrap
SE and 95% interval with the existing spectrum-level multinomial bootstrap, for next-genome yield and GT at t = 0.1, 0.5, 1."""
import os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import phase3b_lib as L
from unseen import bootstrap as BT, good_toulmin as G

B = 500
d = L.load_all()
cells = pd.read_csv(os.path.join(L.ROOT, "results/phase3b/estimates_long.tsv.gz"), sep="\t")
cells = cells[(cells.unit == "locus") & (cells.flag_rule == "main")]
names = {"gt_plain__next_genome": lambda p, n: G.good_toulmin(p, n, 1.0 / n),
         "gt_plain__t0.1": lambda p, n: G.good_toulmin(p, n, 0.1),
         "gt_plain__t0.5": lambda p, n: G.good_toulmin(p, n, 0.5),
         "gt_plain__t1": lambda p, n: G.good_toulmin(p, n, 1.0)}
rows = []
for fam in L.FAMILIES:
    for grp in L.GROUPS:
        for org in L.ORIGINS:
            M = L.cell_matrix(d, "locus", fam, org, "main", grp)
            n = M.shape[1]
            K = np.asarray(M.sum(1)).ravel().astype(int)
            phi = np.bincount(K, minlength=n + 1).astype(float)
            ss = np.random.SeedSequence(7).spawn(B)
            R = [BT.resample(phi, n, "multinomial", np.random.default_rng(s)) for s in ss]
            for nm, f in names.items():
                v = np.array([f(r, n) for r in R])
                g = cells[(cells.family == fam) & (cells.group == grp) & (cells.origin == org) & (cells.statistic == nm)].iloc[0]
                lo, hi = np.percentile(v, [2.5, 97.5])
                rows.append(dict(family=fam, group=grp, origin=org, n=n, statistic=nm, estimate=g.estimate,
                                 genome_ci_low=g.ci_low, genome_ci_high=g.ci_high, genome_se=g.boot_se,
                                 spectrum_ci_low=lo, spectrum_ci_high=hi, spectrum_se=v.std(ddof=1),
                                 se_ratio_genome_over_spectrum=g.boot_se / v.std(ddof=1)))
pd.DataFrame(rows).to_csv(os.path.join(L.ROOT, "results/phase3b/genome_vs_spectrum_bootstrap_locus_main.tsv"), sep="\t", index=False, float_format="%.5g")
print("done")
