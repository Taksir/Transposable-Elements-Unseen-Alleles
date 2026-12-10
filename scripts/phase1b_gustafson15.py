#!/usr/bin/env python3
"""Phase 1b task G-prep: summary table of the 15 samples in both Vienna 967 and Gustafson 500 (files in data/gustafson500)."""
import os, sys, subprocess, glob
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
G5 = os.path.join(DATA, "gustafson500")
R1B = os.path.join(REPO, "results", "phase1b")
t = pd.read_csv(os.path.join(RES, "sample_table.tsv"), sep="\t")
dep = pd.read_csv(os.path.join(RES, "vienna_sample_depth.tsv"), sep="\t").set_index("sample")
meta = pd.read_csv(GUST_META, sep="\t").set_index("NHGRI_ID")
s15 = t[(t.vienna_genotyped_967 == 1) & (t.gustafson_500_meta == 1)]
def count(vcf, fmt):
    p = subprocess.run(["bcftools", "query", "-f", fmt, vcf], capture_output=True, text=True, check=True)
    return [l.split("\t") for l in p.stdout.splitlines()]
def cramino(path):
    d = {}
    for l in open(path):
        if "\t" in l:
            k, v = l.rstrip("\n").split("\t", 1); d[k] = v
    return d
rows = []
for _, r in s15.iterrows():
    sid = r["sample"]; gid = "GM" + sid[2:] if sid.startswith("NA") else sid
    sn = glob.glob(os.path.join(G5, gid + ".*_sniffles_v2.6.2.vcf.gz"))
    ee = glob.glob(os.path.join(G5, gid + ".insdel.vcf.gz"))
    cr = glob.glob(os.path.join(G5, gid + "_aligned_hg38_cramino.txt"))
    row = dict(sample=sid, gustafson_id=gid, superpop=r["super_pop"], subpop=meta.loc[gid, "SubPopulation"], in_hprc_r2=int(r["hprc_r2_231"]),
               in_vienna_phased_908=int(r["vienna_phased_908"]), vienna_depth_proxy=dep.loc[sid, "median_dr_dv"],
               ont_pore=meta.loc[gid, "ONT_pore"], ont_library=meta.loc[gid, "ONT_library"])
    if cr:
        c = cramino(cr[0]); row.update(gustafson_mean_coverage=float(c["Mean coverage"]), gustafson_yield_gb=float(c["Yield [Gb]"]), gustafson_n50=float(c["N50"]), gustafson_median_identity=float(c["Median identity"]))
    if sn:
        x = count(sn[0], "%INFO/SVTYPE\t%INFO/SVLEN\t%FILTER\n")
        ins = [(a[0], a[1], a[2]) for a in x if a[0] == "INS" and a[1] != "." and abs(int(a[1])) >= 50]
        row.update(sniffles_records=len(x), sniffles_ins_ge50=len(ins), sniffles_ins_ge50_pass=sum(1 for a in ins if a[2] == "PASS"))
    if ee:
        x = count(ee[0], "%INFO/SVTYPE\t%INFO/SVLEN\t%FILTER\t%INFO/FAM_N\n")
        ins = [a for a in x if a[0] == "INS" and a[1] != "." and abs(int(a[1])) >= 50]
        row.update(eee_records=len(x), eee_ins_ge50=len(ins), eee_ins_ge50_pass=sum(1 for a in ins if a[2] == "PASS"),
                   eee_ins_ge50_Alu=sum(1 for a in ins if a[3] == "Alu"), eee_ins_ge50_L1=sum(1 for a in ins if a[3] == "L1"), eee_ins_ge50_SVA=sum(1 for a in ins if a[3] == "SVA"))
    rows.append(row)
d = pd.DataFrame(rows)
d.to_csv(os.path.join(R1B, "gustafson500_shared_samples.tsv"), sep="\t", index=False, float_format="%.4g")
print(d.T.to_string())
# three-way overlap
a = t[(t.vienna_genotyped_967 == 1) & (t.hprc_r2_231 == 1) & (t.gustafson_500_meta == 1)]
print("three-way:", a["sample"].tolist())
print("G500&HPRC:", int(((t.hprc_r2_231 == 1) & (t.gustafson_500_meta == 1)).sum()), " V967&HPRC:", int(((t.vienna_genotyped_967 == 1) & (t.hprc_r2_231 == 1)).sum()))
