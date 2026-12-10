#!/usr/bin/env python3
"""Task 2: MEI site table from the Vienna final call set joined (by VCF ID) to SVAN 1.3 annotation.

Filter (documented in notes/phase1_data_audit.md):
  record class (3rd '-' field of ID) in {INS, COMPLEX}  -> insertion alleles relative to GRCh38 (ITYPE_N set, DTYPE_N unset)
  FAM_N exactly one of Alu / L1 / SVA (mixed values such as 'Alu,L1', LTR5_Hs, HERVK, U6... are excluded)
Outputs results/phase1/mei_sites.tsv.gz and results/phase1/svan_family_counts.tsv (all raw value counts).
"""
import os, sys, subprocess, gzip, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from liftover import Chain

os.makedirs(RES, exist_ok=True)
out = os.path.join(RES, "mei_sites.tsv.gz")
cnt_out = os.path.join(RES, "svan_family_counts.tsv")

SV_FIELDS = ["ITYPE_N", "DTYPE_N", "FAM_N", "INS_LEN", "RT_LEN", "TSD_LEN", "POLYA_LEN", "STRAND", "NOT_CANONICAL",
             "CONFORMATION", "PERC_RESOLVED", "REPEAT_BKP", "5PRIME_NB_TD", "3PRIME_NB_TD", "ORPHAN_TD_LEN", "NESTED_FAM"]
GT_FIELDS = ["AC", "AN", "NS", "F_MISSING", "AC_Het", "AC_Hom", "AC_Hemi", "AF"]


def query(path, fields):
    fmt = "%CHROM\\t%POS\\t%ID\\t%REF\\t%ALT\\t" + "\\t".join(f"%INFO/{f}" for f in fields) + "\\n"
    p = subprocess.Popen(["bcftools", "query", "-f", fmt, path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    for line in p.stdout:
        yield line.rstrip("\n").split("\t")
    if p.wait() != 0:
        raise RuntimeError("bcftools failed on " + path)


gt = {}
for r in query(GT_UNPHASED, GT_FIELDS):
    gt[r[2]] = r  # keyed by ID

allc = collections.Counter()
rows = []
n_nogt = 0
for r in query(SVAN, SV_FIELDS):
    d = dict(zip(SV_FIELDS, r[5:]))
    cls = r[2].split("-")[2]
    d = {k: ("" if v == "." else v) for k, v in d.items()}
    allc[(cls, d["FAM_N"], d["ITYPE_N"], d["DTYPE_N"])] += 1
    if cls not in ("INS", "COMPLEX") or d["FAM_N"] not in FAMILIES or not d["ITYPE_N"]:
        continue
    g = gt.get(r[2])
    if g is None:
        n_nogt += 1
        continue
    rows.append((r, g, d))

with open(cnt_out, "w") as f:
    f.write("record_class\tFAM_N\tITYPE_N\tDTYPE_N\tn_records\n")
    for k, v in sorted(allc.items(), key=lambda x: (-x[1], x[0])):
        f.write("\t".join(k) + f"\t{v}\n")

chain = Chain(CHAIN_CHM13_TO_HG38)  # Vienna final VCF coordinates are CHM13 (see notes); point-lift POS to GRCh38
tmp = out + ".tmp"
with gzip.open(tmp, "wt") as f:
    hdr = ["chrom", "pos", "id", "record_class", "family", "itype", "ins_len", "rt_len", "alt_minus_ref", "not_canonical",
           "tsd_len", "polya_len", "strand", "conformation", "perc_resolved", "repeat_bkp", "n5prime_td", "n3prime_td",
           "orphan_td_len", "nested_fam", "hg38_chrom", "hg38_pos", "ac", "an", "ns", "f_missing", "ac_het", "ac_hom", "ac_hemi", "af", "autosome"]
    f.write("\t".join(hdr) + "\n")
    for r, g, d in rows:
        cls = r[2].split("-")[2]
        gv = ["" if x == "." else x for x in g[5:]]
        vals = [r[0], r[1], r[2], cls, d["FAM_N"], d["ITYPE_N"], d["INS_LEN"], d["RT_LEN"], str(len(r[4]) - len(r[3])),
                "1" if d["NOT_CANONICAL"] not in ("", "0") else "0", d["TSD_LEN"], d["POLYA_LEN"], d["STRAND"], d["CONFORMATION"],
                d["PERC_RESOLVED"], d["REPEAT_BKP"], d["5PRIME_NB_TD"], d["3PRIME_NB_TD"], d["ORPHAN_TD_LEN"], d["NESTED_FAM"]] + \
               ([str(x) for x in lifted] if (lifted := chain.lift(r[0], int(r[1]))) else ["", ""]) + gv + \
               ["1" if r[0] in AUTOSOMES else "0"]
        f.write("\t".join(vals) + "\n")
os.replace(tmp, out)
print("MEI sites:", len(rows), "no genotype record:", n_nogt)
c = collections.Counter((r[0][2:] and d["FAM_N"]) for r, g, d in rows)
print(c)
