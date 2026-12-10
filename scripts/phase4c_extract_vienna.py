#!/usr/bin/env python3
"""Phase 4c step 1: Vienna insertion records (class INS or COMPLEX in the record ID, len(ALT)-len(REF) >= 50) with ALT sequence, SVAN labels.
Source: final-vcf.unphased.SVAN_1.3.vcf.gz (sites only, CHM13 coordinates). Output WORK/phase4c/vienna_ins.tsv.gz:
id chrom pos reflen altlen d itype fam seq (inserted sequence after prefix/suffix trimming against REF)."""
import os, sys, subprocess, gzip
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4c_lib import *
out = os.path.join(W4C, "vienna_ins.tsv.gz")
p = subprocess.Popen(["bcftools", "query", "-f", "%ID\t%CHROM\t%POS\t%REF\t%ALT\t%INFO/ITYPE_N\t%INFO/FAM_N\n", SVAN], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
n = k = 0
with gzip.open(out + ".tmp", "wt") as fo:
    fo.write("id\tchrom\tpos\treflen\taltlen\td\titype\tfam\tseq\n")
    for line in p.stdout:
        n += 1
        i, c, pos, ref, alt, it, fam = line.rstrip("\n").split("\t")
        cls = i.split("-")[2] if len(i.split("-")) > 2 else ""
        if cls not in ("INS", "COMPLEX") or "," in alt or alt[0] in "<*": continue
        d = len(alt) - len(ref)
        if d < 50: continue
        fo.write(f"{i}\t{c}\t{pos}\t{len(ref)}\t{len(alt)}\t{d}\t{it}\t{fam}\t{inserted_seq(ref, alt)}\n"); k += 1
assert p.wait() == 0
os.replace(out + ".tmp", out)
print("records", n, "insertion records kept", k)
