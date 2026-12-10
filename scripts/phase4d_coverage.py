#!/usr/bin/env python3
"""Phase 4d task 4: map the depth proxy (median DR+DV) to real coverage.
Source: Schloissnig et al. 2025 (Nature 644:442), Supplementary Table 1 (sheet '1' of 41586_2025_9290_MOESM3_ESM.xlsx), fetched from Europe PMC
(PMC12350158 supplementaryFiles). Columns READMASS (bases) and COVERAGE (= READMASS / 3.1e9, a formula in the sheet). Also: CRAM bytes (S3 listing,
work/vienna_cram_sizes.tsv) and graph alignment (GAF) bytes (S3 listing) as further proxies."""
import os, sys, subprocess, zipfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4d_lib import *
from scipy import stats
import openpyxl
import boto3
from botocore import UNSIGNED
from botocore.config import Config
D = os.path.join(W4D, "epmc_supp"); os.makedirs(D, exist_ok=True)
xl = os.path.join(D, "41586_2025_9290_MOESM3_ESM.xlsx")
if not os.path.exists(xl):
    zp = os.path.join(D, "supp.zip")
    subprocess.run(["curl", "-s", "-f", "-o", zp, "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12350158/supplementaryFiles"], check=True)
    with zipfile.ZipFile(zp) as z: z.extract("41586_2025_9290_MOESM3_ESM.xlsx", D)
ws = openpyxl.load_workbook(xl, read_only=True)["1"]
rows = list(ws.iter_rows(values_only=True))
T = pd.DataFrame(rows[1:], columns=rows[0]); T = T[T.SAMPLE.notna()]
T["coverage_x"] = pd.to_numeric(T.READMASS) / 3.1e9
T = T.rename(columns={"SAMPLE": "sample"})[["sample", "SUPERPOPULATION", "READMASS", "N50", "coverage_x"]]
dep = pd.read_csv(os.path.join(RES, "vienna_sample_depth.tsv"), sep="\t")[["sample", "median_dr_dv", "cram_bytes", "in_phased_908"]]
sa = pd.read_csv(os.path.join(WORK, "mei_matrix_samples.tsv"), sep="\t")
cram = pd.read_csv(os.path.join(WORK, "vienna_cram_sizes.tsv"), sep="\t")
cram = cram[cram.key.str.endswith(".cram")].copy(); cram["sample"] = cram.key.str.extract(r"hg38/([^.]+)\.hg38\.cram")[0]; cram = cram.rename(columns={"size": "cram_bytes_s3"})[["sample", "cram_bytes_s3"]]
s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED)); gaf = []
for pg in s3.get_paginator("list_objects_v2").paginate(Bucket="1kg-ont-vienna", Prefix="gaf/"):
    for o in pg.get("Contents", []):
        if o["Key"].endswith(".gaf.gz"): gaf.append((o["Key"].split("/")[-1].replace(".gaf.gz", ""), o["Size"]))
gaf = pd.DataFrame(gaf, columns=["sample", "gaf_bytes"])
M = T.merge(dep, on="sample", how="outer").merge(cram, on="sample", how="left").merge(gaf, on="sample", how="left")
M["in_908"] = M["sample"].isin(sa["sample"]).astype(int)
M.to_csv(f"{OUT}/sample_coverage_proxy_table.tsv", sep="\t", index=False, float_format="%.6g")
print("paper table samples:", T["sample"].nunique(), "with proxy:", M.median_dr_dv.notna().sum(), "in 908 with coverage:", int(((M.in_908 == 1) & M.coverage_x.notna()).sum()))
res = []
def cor(name, a, b, sub, la=False, lb=False):
    d = sub[[a, b]].dropna(); d = d[(d[a] > 0) & (d[b] > 0)]
    x = np.log(d[a]) if la else d[a]; y = np.log(d[b]) if lb else d[b]
    pr = stats.pearsonr(x, y); sr = stats.spearmanr(d[a], d[b])
    return dict(pair=name, subset="908" if sub is S908 else "all", n=len(d), pearson_r=pr.statistic, spearman_rho=sr.statistic, log_log=bool(la and lb))
S908 = M[M.in_908 == 1]
for sub in [M, S908]:
    for a, b, la in [("median_dr_dv", "coverage_x", False), ("median_dr_dv", "coverage_x", True), ("cram_bytes", "coverage_x", True), ("gaf_bytes", "coverage_x", True),
                     ("median_dr_dv", "cram_bytes_s3", True), ("median_dr_dv", "gaf_bytes", True), ("cram_bytes_s3", "gaf_bytes", True)]:
        res.append(cor(f"{a} vs {b}", a, b, sub, la, la))
C = pd.DataFrame(res); C.to_csv(f"{OUT}/proxy_vs_coverage_correlations.tsv", sep="\t", index=False, float_format="%.4g"); print(C.to_string())
# regression coverage ~ proxy (908): linear and log-log with bootstrap bands, plus saturation check (proxy per coverage decile)
d = S908.dropna(subset=["median_dr_dv", "coverage_x"]).copy()
fits = []
X = sm.add_constant(d.median_dr_dv.values); r = sm.OLS(d.coverage_x.values, X).fit(cov_type="HC1")
fits.append(dict(model="coverage = a + b * proxy", a=r.params[0], b=r.params[1], b_lo=r.conf_int()[1][0], b_hi=r.conf_int()[1][1], r2=r.rsquared, n=len(d)))
Xl = sm.add_constant(np.log(d.median_dr_dv.values)); r2 = sm.OLS(np.log(d.coverage_x.values), Xl).fit(cov_type="HC1")
fits.append(dict(model="log(coverage) = a + b * log(proxy)", a=r2.params[0], b=r2.params[1], b_lo=r2.conf_int()[1][0], b_hi=r2.conf_int()[1][1], r2=r2.rsquared, n=len(d)))
pd.DataFrame(fits).to_csv(f"{OUT}/proxy_to_coverage_regression.tsv", sep="\t", index=False, float_format="%.5g"); print(pd.DataFrame(fits).to_string())
d["bin"] = pd.cut(d.median_dr_dv, [0, 6, 10, 15, 20, 30, np.inf], right=False, labels=BINS)
B = d.groupby("bin", observed=True).coverage_x.agg(n="size", coverage_median="median", coverage_q25=lambda s: s.quantile(.25), coverage_q75=lambda s: s.quantile(.75), coverage_min="min", coverage_max="max").reset_index()
B.to_csv(f"{OUT}/proxy_bin_to_coverage.tsv", sep="\t", index=False, float_format="%.4g"); print(B.to_string())
