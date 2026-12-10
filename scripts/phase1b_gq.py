#!/usr/bin/env python3
"""Phase 1b task F (part): per-sample GT missing rate and mean GQ over the 31,302 MEI sites, unphased Giggles VCF (908 samples)."""
import os, sys, subprocess
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
ms = pd.read_csv(os.path.join(WORK, "mei_matrix_sites.tsv"), sep="\t", dtype={"chrom": str})
sm = pd.read_csv(os.path.join(WORK, "mei_matrix_samples.tsv"), sep="\t")
ids = set(ms["id"]); samples = list(sm["sample"])
sfile = os.path.join(WORK, "samples", "phased908.txt")
p = subprocess.Popen(["bcftools", "query", "-R", os.path.join(WORK, "mei_regions.tsv"), "-S", sfile, "-f", "%ID[\t%GT:%GQ]\n", GT_UNPHASED],
                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
n = len(samples); miss = np.zeros(n); gqsum = np.zeros(n); gqn = np.zeros(n); gqsum_all = np.zeros(n); gqn_all = np.zeros(n); nrec = 0; seen = set()
for line in p.stdout:
    f = line.rstrip("\n").split("\t")
    if f[0] not in ids or f[0] in seen:
        continue
    seen.add(f[0]); nrec += 1
    for j, tok in enumerate(f[1:]):
        gt, gq = tok.split(":")
        isn = "." in gt
        miss[j] += isn
        if gq != ".":
            q = float(gq); gqsum_all[j] += q; gqn_all[j] += 1
            if not isn:
                gqsum[j] += q; gqn[j] += 1
if p.wait() != 0: raise SystemExit("bcftools failed")
print("records", nrec, "of", len(ids))
out = pd.DataFrame({"sample": samples, "n_sites": nrec, "gt_missing_rate": miss / nrec, "mean_gq_called": gqsum / np.maximum(gqn, 1),
                    "mean_gq_all_with_gq": gqsum_all / np.maximum(gqn_all, 1), "n_gq_present": gqn_all})
out.to_csv(os.path.join(WORK, "per_sample_gt_quality.tsv"), sep="\t", index=False)
