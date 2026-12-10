#!/usr/bin/env python3
"""Phase 3b: per-genome carried-locus CV, real data versus the simulation's genome-effect setting (calibration of the
genome heterogeneity used in phase3b_bootstrap_sim.py)."""
import os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import phase3b_lib as L
from unseen import simulate as S

d = L.load_all()
rows = []
for fam in L.FAMILIES:
    M = L.cell_matrix(d, "locus", fam, "all", "none", "ALL")
    c = np.asarray(M.sum(0)).ravel()
    rows.append(dict(source=f"real {fam} loci", n_genomes=len(c), mean_per_genome=c.mean(), cv=c.std(ddof=1) / c.mean(),
                     poisson_cv=1 / np.sqrt(c.mean())))
x, w = S.real_like()
for sd in (0.0, 0.10, 0.13):
    rng = np.random.default_rng(11)
    dd = S.genome_effects(908, 0.85, sd, rng)
    C = S.draw_genotypes(x, w, 908, rng, dd)
    c = np.asarray(C.sum(0)).ravel()
    rows.append(dict(source=f"simulated real_like, genome effect sd={sd}", n_genomes=908, mean_per_genome=c.mean(), cv=c.std(ddof=1) / c.mean(),
                     poisson_cv=1 / np.sqrt(c.mean())))
pd.DataFrame(rows).to_csv(os.path.join(L.ROOT, "results/phase3b/genome_cv_calibration.tsv"), sep="\t", index=False, float_format="%.4g")
print(pd.DataFrame(rows))
