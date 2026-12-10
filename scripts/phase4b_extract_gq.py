#!/usr/bin/env python3
"""Phase 4b: GQ of every genotype at the 31,302 MEI sites, final unphased VCF, 967 samples.
Output: WORK/phase4b/gq967.npy (int16, sites x 967, -1 where GQ missing), vaf967.npy (float16, nan missing), in matrix site order."""
import os, sys, subprocess
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4b_lib import *
sites, s967, in908, G = load_all()
idx = {i: n for n, i in enumerate(sites["id"])}
GQ = np.full((len(sites), len(s967)), -1, dtype=np.int16); VAF = np.full((len(sites), len(s967)), np.nan, dtype=np.float16)
sfile = os.path.join(WORK, "samples", "geno967.txt")
assert open(sfile).read().split() == s967
p = subprocess.Popen(["bcftools", "query", "-R", os.path.join(WORK, "mei_regions.tsv"), "-S", sfile, "-f", "%ID[\t%GQ|%VAF1]\n", GT_UNPHASED],
                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
seen = set()
for line in p.stdout:
    f = line.rstrip("\n").split("\t")
    r = idx.get(f[0])
    if r is None or r in seen: continue
    seen.add(r)
    pr = [x.split("|") for x in f[1:]]
    GQ[r] = [int(a) if a != "." else -1 for a, b in pr]; VAF[r] = [float(b) if b != "." else np.nan for a, b in pr]
assert p.wait() == 0
print("records", len(seen), "of", len(sites))
assert len(seen) == len(sites)
np.save(os.path.join(W4B, "gq967.npy"), GQ); np.save(os.path.join(W4B, "vaf967.npy"), VAF)
