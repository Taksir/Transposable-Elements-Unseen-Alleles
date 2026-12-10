#!/usr/bin/env python3
"""Phase 4a: dosage matrix (31,302 MEI sites x 967 genotyped samples) from the final unphased VCF (CHM13 coordinates).
Missing = -1. Output: WORK/phase4a/geno967_dosage.npy (int8), geno967_samples.txt, geno967_sites.txt."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import sfs_lib
OUT = os.path.join(WORK, "phase4a"); os.makedirs(OUT, exist_ok=True)
sites = pd.read_csv(os.path.join(WORK, "mei_matrix_sites.tsv"), sep="\t")
samples = vcf_samples(GT_UNPHASED)
assert len(samples) == 967
M, found = sfs_lib.load_dosage(GT_UNPHASED, sites["id"].tolist(), samples)
assert len(found) == len(sites), (len(found), len(sites))
np.save(os.path.join(OUT, "geno967_dosage.npy"), M)
open(os.path.join(OUT, "geno967_samples.txt"), "w").write("\n".join(samples) + "\n")
print("done", M.shape, (M >= 1).sum())
