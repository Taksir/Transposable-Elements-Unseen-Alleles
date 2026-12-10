#!/usr/bin/env python3
"""Task 4: per-sample depth proxies for Vienna samples.
(a) CRAM object size from s3://1kg-ont-vienna/hg38/ ; (b) median DR+DV over a fixed-seed random subset of
PASS autosomal INS/DEL Sniffles records. Restartable: intermediate files go to WORK and are reused."""
import os, sys, subprocess, random, collections
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import boto3
from botocore import UNSIGNED
from botocore.config import Config

N_SUBSET, SEED = 20000, 20260101
os.makedirs(RES, exist_ok=True); os.makedirs(WORK, exist_ok=True)

# (a) CRAM sizes
cram_path = os.path.join(WORK, "vienna_cram_sizes.tsv")
if not os.path.exists(cram_path):
    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED), region_name="us-east-1")
    rows = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket="1kg-ont-vienna", Prefix="hg38/"):
        for o in page.get("Contents", []):
            rows.append((o["Key"], o["Size"]))
    pd.DataFrame(rows, columns=["key", "size"]).to_csv(cram_path + ".tmp", sep="\t", index=False)
    os.replace(cram_path + ".tmp", cram_path)
cr = pd.read_csv(cram_path, sep="\t")
cram = cr[cr.key.str.endswith(".cram")].copy()
cram["sample"] = cram.key.str.replace("hg38/", "", regex=False).str.split(".").str[0]
cram = cram.set_index("sample")["size"]
print("cram objects:", len(cram), "other keys:", len(cr) - len(cram), flush=True)

# (b) DR+DV
elig = os.path.join(WORK, "sniffles_eligible_ids.tsv")
if not os.path.exists(elig):
    cmd = ["bcftools", "query", "-i", 'FILTER="PASS" && (INFO/SVTYPE="INS" || INFO/SVTYPE="DEL")', "-f", "%CHROM\t%POS\t%ID\n", SNIFFLES]
    with open(elig + ".tmp", "w") as f:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        for line in p.stdout:
            if line.split("\t", 1)[0] in AUTOSOMES:
                f.write(line)
        assert p.wait() == 0
    os.replace(elig + ".tmp", elig)
recs = [l.rstrip("\n").split("\t") for l in open(elig)]
print("eligible PASS autosomal INS/DEL records:", len(recs), flush=True)
rng = random.Random(SEED)
sub = rng.sample(recs, N_SUBSET)
subids = {r[2] for r in sub}
reg = os.path.join(WORK, "sniffles_subset_regions.tsv")
with open(reg, "w") as f:
    for r in sorted(sub, key=lambda r: (r[0], int(r[1]))):
        f.write(f"{r[0]}\t{r[1]}\n")
samples = vcf_samples(SNIFFLES)
cov_path = os.path.join(WORK, "sniffles_subset_drdv.npy")
if not os.path.exists(cov_path):
    M = []
    p = subprocess.Popen(["bcftools", "query", "-R", reg, "-f", "%ID[\t%DR,%DV]\n", SNIFFLES], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    seen = set()
    for line in p.stdout:
        parts = line.rstrip("\n").split("\t")
        if parts[0] not in subids or parts[0] in seen:
            continue
        seen.add(parts[0])
        row = np.full(len(samples), np.nan)
        for j, t in enumerate(parts[1:]):
            a, b = t.split(",")
            if a != "." and b != ".":
                row[j] = int(a) + int(b)
        M.append(row)
    assert p.wait() == 0
    print("subset records read:", len(M), flush=True)
    np.save(cov_path + ".tmp.npy", np.array(M)); os.replace(cov_path + ".tmp.npy", cov_path)
M = np.load(cov_path)
med = np.nanmedian(M, axis=0)
nused = (~np.isnan(M)).sum(axis=0)

tab = pd.DataFrame({"sample": samples, "median_dr_dv": med, "n_records_used": nused})
tab["cram_bytes"] = tab["sample"].map(cram)
st = pd.read_csv(os.path.join(RES, "sample_table.tsv"), sep="\t").set_index("sample")
tab["in_genotyped_967"] = tab["sample"].map(st["vienna_genotyped_967"]).fillna(0).astype(int)
tab["in_phased_908"] = tab["sample"].map(st["vienna_phased_908"]).fillna(0).astype(int)
tab["in_hprc_r2"] = tab["sample"].map(st["hprc_r2_231"]).fillna(0).astype(int)
tab["super_pop"] = tab["sample"].map(st["super_pop"])
tab.to_csv(os.path.join(RES, "vienna_sample_depth.tsv"), sep="\t", index=False, float_format="%.3f")

def dist(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return [len(x)] + [float(v) for v in np.percentile(x, [0, 25, 50, 75, 100])]
lines = ["metric\tsubset\tn\tmin\tq1\tmedian\tq3\tmax"]
subsets = {"all_sniffles_samples": tab, "genotyped_967": tab[tab.in_genotyped_967 == 1],
           "phased_908": tab[tab.in_phased_908 == 1], "shared_with_hprc": tab[(tab.in_hprc_r2 == 1) & (tab.in_genotyped_967 == 1)]}
for name, t in subsets.items():
    for m in ["median_dr_dv", "cram_bytes"]:
        lines.append(f"{m}\t{name}\t" + "\t".join(f"{v:.4g}" if i else str(v) for i, v in enumerate(dist(t[m]))))
ok = tab.dropna(subset=["median_dr_dv", "cram_bytes"])
pr = stats.pearsonr(ok.cram_bytes, ok.median_dr_dv); sr = stats.spearmanr(ok.cram_bytes, ok.median_dr_dv)
corr = f"\ncorrelation cram_bytes vs median_dr_dv\tn={len(ok)}\tpearson_r={pr[0]:.4f}\tspearman_rho={sr[0]:.4f}"
for name in ["genotyped_967", "shared_with_hprc"]:
    o = subsets[name].dropna(subset=["median_dr_dv", "cram_bytes"])
    if len(o) > 2:
        corr += f"\n  subset={name}\tn={len(o)}\tpearson_r={stats.pearsonr(o.cram_bytes, o.median_dr_dv)[0]:.4f}\tspearman_rho={stats.spearmanr(o.cram_bytes, o.median_dr_dv)[0]:.4f}"
corr += f"\nsubset_records\t{M.shape[0]}\tseed={SEED}\teligible={len(recs)}\nsamples_without_cram\t{int(tab.cram_bytes.isna().sum())}"
open(os.path.join(RES, "vienna_depth_summary.tsv"), "w").write("\n".join(lines) + corr + "\n")
print(open(os.path.join(RES, "vienna_depth_summary.tsv")).read())
