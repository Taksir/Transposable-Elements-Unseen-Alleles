#!/usr/bin/env python3
"""Phase 4a task 2: how much of the Sniffles multi-sample VCF (unfiltered, 1,027 samples) is weak/merged support?
Counts sample entries (FORMAT/ID != NULL or GT carrier) of INS >=50 bp records in the MEI-site regions, by GT class and DV.
Output: results/phase4a/sniffles_merge_stats.tsv"""
import os, sys
import numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4a_lib import *

rows = []
for name in ("sniffles_unfiltered", "sniffles_graph"):
    rec = pd.read_csv(os.path.join(P, f"{name}_records.tsv.gz"), sep="\t")
    gt = sp.load_npz(os.path.join(P, f"{name}_gt.npz")).tocoo(); dv = sp.load_npz(os.path.join(P, f"{name}_dv.npz")).tocsr()
    code = gt.data.astype(int) - 2; d = dv[gt.row, gt.col].A1
    rows.append((name, "n_INS_records_ge50bp_in_site_regions", len(rec)))
    rows.append((name, "n_records_FILTER_GT", int((rec["filter"] == "GT").sum())))
    rows.append((name, "n_sample_entries_total", len(code)))
    for c, lab in ((0, "GT_0/0"), (1, "GT_0/1"), (2, "GT_1/1"), (-1, "GT_missing")):
        m = code == c
        rows.append((name, f"entries_{lab}", int(m.sum())))
        for lo, hi in ((1, 1), (2, 2), (3, 3), (4, 5), (6, 10**9)):
            rows.append((name, f"entries_{lab}_DV_{lo}" + (f"-{hi}" if hi != lo and hi < 10**9 else ("+" if hi >= 10**9 else "")), int((m & (d >= lo) & (d <= hi)).sum())))
    carr = code >= 1
    nc = np.bincount(gt.row[carr], minlength=len(rec)); ne = np.bincount(gt.row, minlength=len(rec))
    rows.append((name, "records_with_zero_GT_carriers", int((nc == 0).sum())))
    rows.append((name, "records_with_>=1_GT_carrier_and_entries_in_noncarrier_GT0/0_samples", int(((nc >= 1) & (ne > nc)).sum())))
    rows.append((name, "median_entries_per_record", float(np.median(ne))))
    rows.append((name, "median_GT_carriers_per_record", float(np.median(nc))))
pd.DataFrame(rows, columns=["vcf", "quantity", "value"]).to_csv(os.path.join(OUTR, "sniffles_merge_stats.tsv"), sep="\t", index=False)
print(pd.DataFrame(rows).to_string())
