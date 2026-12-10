#!/usr/bin/env python3
"""Phase 4b: HPRC r2 CHM13 wave VCF, insertion alleles (len(ALT)-len(REF) >= 50) within +-500 bp of any MEI site (CHM13 POS),
for the 42 samples shared between Vienna 967 and HPRC r2. Output WORK/phase4b/hprc_ins_alleles.tsv:
chrom, pos, len, status (one char per shared sample in the order of hprc_shared_samples.txt: 1 carried on any haplotype, 0 not, 9 missing '.').
One line per (record, ALT allele)."""
import os, sys, subprocess
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4b_lib import *
out = os.path.join(W4B, "hprc_ins_alleles.tsv")
if os.path.exists(out + ".done"): sys.exit("done")
st = pd.read_csv(os.path.join(RES, "sample_table.tsv"), sep="\t")
shared = set(st[(st.vienna_genotyped_967 == 1) & (st.hprc_r2_231 == 1)]["sample"])
hdr = vcf_samples(HPRC_CHM13)
order = [s for s in hdr if s in shared]          # VCF column order
assert len(order) == 42
open(os.path.join(W4B, "hprc_shared_samples.txt"), "w").write("\n".join(order) + "\n")
sites = pd.read_csv(os.path.join(WORK, "mei_matrix_sites.tsv"), sep="\t", dtype={"chrom": str})
reg = os.path.join(W4B, "hprc_regions.tsv")
sites[["chrom", "pos"]].assign(s=lambda d: (d.pos - 500).clip(lower=1), e=lambda d: d.pos + 500)[["chrom", "s", "e"]].sort_values(["chrom", "s"]).to_csv(reg, sep="\t", header=False, index=False)
sf = os.path.join(W4B, "hprc_shared_samples.txt")
p = subprocess.Popen(["bcftools", "query", "-R", reg, "-S", sf, "-f", "%CHROM\t%POS\t%REF\t%ALT[\t%GT]\n", HPRC_CHM13],
                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
seen = set(); nrec = nal = 0
with open(out, "w") as fo:
    for line in p.stdout:
        t = line.rstrip("\n").split("\t")
        key = (t[0], t[1], t[2], t[3])
        if key in seen: continue          # overlapping regions return a record once per region
        seen.add(key); nrec += 1
        ref = t[2]; alts = t[3].split(",")
        sel = [(i + 1, len(a) - len(ref)) for i, a in enumerate(alts) if len(a) - len(ref) >= 50 and a[0] not in "<*."]
        if not sel: continue
        for a, d in sel:
            s = []
            for tok in t[4:]:
                haps = tok.replace("/", "|").split("|")
                s.append("1" if str(a) in haps else ("9" if "." in haps else "0"))
            fo.write(f"{t[0]}\t{t[1]}\t{d}\t{''.join(s)}\n"); nal += 1
assert p.wait() == 0
open(out + ".done", "w").write(f"records {nrec} alleles {nal}\n")
print("records", nrec, "ins alleles", nal)
