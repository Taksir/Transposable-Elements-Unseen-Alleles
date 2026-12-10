#!/usr/bin/env python3
"""Phase 4a step B: match caller insertion records to the 31,302 MEI sites and build per-sample discovery indicators.

For each window W (50, 200, 500 bp) and length ratio R (0.5, 0.7, none) a record matches a site when
|record POS - site hg38 POS| <= W and min/max(record length, site alt_minus_ref) >= R (R=0: no length test).
A site's indicator in a sample is 1 when any matched record carries a call of the given type in that sample.
Call types:
  sniffles: sn_strong = GT 0/1 or 1/1 in the multi-sample VCF; sn_any = any entry (sample has its own candidate
            in the merge, ID != NULL, incl. GT 0/0 with DV>=1, i.e. weak/merged calls); sn_dv3 = DV>=3 (any GT).
  delly:    dl_pass = GT carrier with per-sample FT PASS; dl_any = GT carrier
  svarp:    sv_gt = GT carrier
Output: WORK/phase4a/D/<caller>__W<W>_R<R>.npz  (scipy sparse bool matrices, names inside as separate files)
        results/phase4a/match_counts.tsv (sites matched per config)
"""
import os, sys, itertools
import numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

P = os.path.join(WORK, "phase4a"); OUTD = os.path.join(P, "D"); os.makedirs(OUTD, exist_ok=True)
WINS = [50, 200, 500]; RATIOS = [0.5, 0.7, 0.0]
CALLERS = ["sniffles_unfiltered", "sniffles_graph", "delly_graph", "svarp_graph"]

sites = pd.read_csv(os.path.join(WORK, "mei_matrix_sites.tsv"), sep="\t")
ok = sites.hg38_pos.notna().values
chroms = sorted(set(sites.hg38_chrom.dropna()))
cidx = {c: i for i, c in enumerate(chroms)}
skey = np.where(ok, sites.hg38_chrom.map(cidx).fillna(-1).values * 1_000_000_000 + sites.hg38_pos.fillna(0).values, -1).astype(np.int64)
slen = sites.alt_minus_ref.values.astype(float)


def match_matrix(rec, W, R):
    rkey = np.array([cidx.get(c, -1) for c in rec.chrom], dtype=np.int64) * 1_000_000_000 + rec.pos.values
    order = np.argsort(rkey, kind="stable")
    rk = rkey[order]
    rl = rec.svlen.values[order].astype(float)
    lo = np.searchsorted(rk, skey - W, side="left"); hi = np.searchsorted(rk, skey + W, side="right")
    rows = []; cols = []
    for i in np.where(ok)[0]:
        for j in range(lo[i], hi[i]):
            if R > 0 and min(rl[j], slen[i]) / max(rl[j], slen[i]) < R: continue
            rows.append(i); cols.append(order[j])
    return sp.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(len(sites), len(rec)))


def call_types(name):
    rec = pd.read_csv(os.path.join(P, f"{name}_records.tsv.gz"), sep="\t")
    gt = sp.load_npz(os.path.join(P, f"{name}_gt.npz")).tocsr()          # code+2 on entries
    out = {}
    carrier = gt.copy(); carrier.data = (carrier.data >= 3).astype(np.int8); carrier.eliminate_zeros()  # code>=1 (het, hom, other)
    anyent = gt.copy(); anyent.data = np.ones_like(anyent.data)
    if name.startswith("sniffles"):
        dv = sp.load_npz(os.path.join(P, f"{name}_dv.npz")).tocsr()
        dv3 = dv.copy(); dv3.data = (dv3.data >= 3).astype(np.int8); dv3.eliminate_zeros()
        out = {"sn_strong": carrier, "sn_any": anyent, "sn_dv3": dv3}
    elif name.startswith("delly"):
        ft = sp.load_npz(os.path.join(P, f"{name}_ftpass.npz")).tocsr()
        out = {"dl_pass": ft, "dl_any": carrier}
    else:
        out = {"sv_gt": carrier}
    return rec, out


rows_out = []
for name in CALLERS:
    f = os.path.join(P, f"{name}_records.tsv.gz")
    if not os.path.exists(f):
        print("missing", name); continue
    rec, types = call_types(name)
    print(name, len(rec), flush=True)
    for W, R in itertools.product(WINS, RATIOS):
        S = match_matrix(rec, W, R)
        tag = f"W{W}_R{R}"
        matched_sites = int((S.sum(axis=1).A1 > 0).sum())
        rows_out.append((name, W, R, "any_record", matched_sites, int(S.nnz)))
        for tname, C in types.items():
            D = (S @ C.astype(np.int32)) > 0
            D = sp.csr_matrix(D)
            sp.save_npz(os.path.join(OUTD, f"{tname}__{name}__{tag}.npz"), D)
            rows_out.append((name, W, R, tname + "_sites_with_any_call", int((D.sum(axis=1).A1 > 0).sum()), int(D.nnz)))
pd.DataFrame(rows_out, columns=["caller_file", "window_bp", "length_ratio_min", "quantity", "n_sites", "n_site_sample_cells_or_pairs"]).to_csv(
    os.path.join(REPO, "results", "phase4a", "match_counts.tsv"), sep="\t", index=False)
print("done")
