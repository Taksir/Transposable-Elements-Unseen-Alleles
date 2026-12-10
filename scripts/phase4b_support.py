#!/usr/bin/env python3
"""Phase 4b test c (part 1): read support of the carrier genotype at matched caller records.
Selected sites (autosomal, hg38 lift): k967==1, k908 in 1..5, plus a random sample of 600 common sites per family (k908 >= 20, seed 5).
Cells = (site, carrier sample) with dosage >= 1 in the 967 genotypes.
Match (primary W200_R0.7, as in phase 4a): caller record within 200 bp of the lifted site POS with length ratio >= 0.7; nearest record is used (ties: higher ratio).
DELLY graph-input VCF (re-read with bcftools): GT, GQ, FT, DR, DV, RR, RV of the carrier at the nearest record, INFO PE/SR, QUAL.
Sniffles (unfiltered 1,027-sample merge and 967-sample graph-input file) and SVarp: from the phase-4a matrices (entry present = FORMAT/ID != NULL; GT; DV).
Output: WORK/phase4b/support_cells.tsv.gz (summary tables are made by phase4b_support_summary.py)."""
import os, sys, subprocess
import numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4b_lib import *
sites, s967, in908, G = load_all()
ix967 = {s: i for i, s in enumerate(s967)}
W, R = 200, 0.7
aut = (sites.autosome.values == 1) & sites.hg38_pos.notna().values
rng = np.random.default_rng(5)
sel = aut & ((sites.k967.values == 1) | ((sites.k908.values >= 1) & (sites.k908.values <= 5)))
for f in FAMILIES:
    cand = np.where(aut & (sites.family.values == f) & (sites.k908.values >= 20))[0]
    sel[rng.choice(cand, min(600, len(cand)), replace=False)] = True
sidx = np.where(sel)[0]
print("selected sites", len(sidx), flush=True)
cache = os.path.join(W4B, "support_cells.tsv.gz")
if os.path.exists(cache): sys.exit("cache exists")


def best_match(rec):
    """site row -> (record index, signed distance, n matched records)"""
    rk = {}
    for c, g in rec.groupby("chrom"):
        o = np.argsort(g.pos.values, kind="stable"); rk[c] = (g.index.values[o], g.pos.values[o], g.svlen.values[o].astype(float))
    out = {}
    for i in sidx:
        c, p, L = sites.hg38_chrom.iat[i], int(sites.hg38_pos.iat[i]), float(sites.alt_minus_ref.iat[i])
        if c not in rk: continue
        ids, Pp, Ln = rk[c]
        lo = np.searchsorted(Pp, p - W); hi = np.searchsorted(Pp, p + W, side="right")
        best = None; nm = 0
        for j in range(lo, hi):
            r = min(Ln[j], L) / max(Ln[j], L) if max(Ln[j], L) > 0 else 0
            if r < R: continue
            nm += 1
            key = (abs(Pp[j] - p), -r)
            if best is None or key < best[0]: best = (key, ids[j], int(Pp[j] - p))
        if best: out[i] = (best[1], best[2], nm)
    return out


cells = pd.DataFrame([(i, j) for i in sidx for j in np.where(G[i] >= 1)[0]], columns=["site_row", "samp_col"])
cells["dosage"] = G[cells.site_row, cells.samp_col]
cells["sample"] = np.array(s967)[cells.samp_col]
for c in ("id", "family", "origin", "k908", "k967"):
    cells[c if c != "id" else "site_id"] = sites[c].values[cells.site_row]
cells["in908"] = in908[cells.samp_col]

# ---- DELLY graph-input: re-read format fields
rec = pd.read_csv(os.path.join(P4A, "delly_graph_records.tsv.gz"), sep="\t")
bm = best_match(rec)
cells["delly_rec"] = [rec.id.iat[bm[r][0]] if r in bm else "" for r in cells.site_row]
cells["delly_dist"] = [bm[r][1] if r in bm else np.nan for r in cells.site_row]
cells["delly_n_matched"] = [bm[r][2] if r in bm else 0 for r in cells.site_row]
dsamples = list(np.load(os.path.join(P4A, "delly_graph_samples.npz"))["samples"])
dix = {s: i for i, s in enumerate(dsamples)}
need = {}
for n, (r, rid, s) in enumerate(zip(cells.site_row, cells.delly_rec, cells["sample"])):
    if rid: need.setdefault(rid, []).append((n, dix[s]))
pos_of = rec.set_index("id")
regs = sorted({(pos_of.chrom[rid], int(pos_of.pos[rid])) for rid in need}, key=lambda x: (x[0], x[1]))
regf = os.path.join(W4B, "delly_support_regions.tsv")
with open(regf, "w") as f:
    for c, p in regs: f.write(f"{c}\t{p}\t{p}\n")
fmt = "%ID\t%QUAL\t%INFO/PE\t%INFO/SR[\t%GT|%GQ|%DR|%DV|%RR|%RV|%FT]\n"
p1 = subprocess.Popen(["bcftools", "query", "-R", regf, "-f", fmt, os.path.join(DATA, "graphinput", "delins.delly.hg38.liftedT2T.13Nov2023.nygc.vcf.gz")],
                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
cols = ["delly_GT", "delly_GQ", "delly_DR", "delly_DV", "delly_RR", "delly_RV", "delly_FT"]
store = {c: [None] * len(cells) for c in cols + ["delly_QUAL", "delly_PE", "delly_SR"]}
nrec = 0
for line in p1.stdout:
    t = line.rstrip("\n").split("\t")
    lst = need.get(t[0])
    if lst is None: continue
    nrec += 1
    for n, sj in lst:
        v = t[4 + sj].split("|")
        for c, x in zip(cols, v): store[c][n] = x
        store["delly_QUAL"][n] = t[1]; store["delly_PE"][n] = t[2]; store["delly_SR"][n] = t[3]
assert p1.wait() == 0
print("delly records read", nrec, "of", len(need), flush=True)
for c in store:
    cells[c] = store[c]
for c in ("delly_GQ", "delly_DR", "delly_DV", "delly_RR", "delly_RV", "delly_QUAL", "delly_PE", "delly_SR"):
    cells[c] = pd.to_numeric(cells[c], errors="coerce")

# ---- Sniffles (unfiltered, graph-input), SVarp from matrices
def gtcode_to_str(x): return x
for name, tag in (("sniffles_unfiltered", "snu"), ("sniffles_graph", "sng"), ("svarp_graph", "sv")):
    rec = pd.read_csv(os.path.join(P4A, f"{name}_records.tsv.gz"), sep="\t")
    bm = best_match(rec)
    gt = sp.load_npz(os.path.join(P4A, f"{name}_gt.npz")).tocsr()
    dv = sp.load_npz(os.path.join(P4A, f"{name}_dv.npz")).tocsr() if name.startswith("sniffles") else None
    ss = list(np.load(os.path.join(P4A, f"{name}_samples.npz"))["samples"]); six = {s: i for i, s in enumerate(ss)}
    cells[f"{tag}_rec"] = [r in bm for r in cells.site_row]
    cells[f"{tag}_dist"] = [bm[r][1] if r in bm else np.nan for r in cells.site_row]
    ent = np.zeros(len(cells), bool); car = np.zeros(len(cells), bool); dvv = np.full(len(cells), np.nan)
    for n, (r, s) in enumerate(zip(cells.site_row, cells["sample"])):
        if r not in bm or s not in six: continue
        row, col = bm[r][0], six[s]
        g = gt[row, col]                      # code+2: 0 no entry, 1 missing, 2 ref, 3 het, 4 hom
        ent[n] = g != 0; car[n] = g >= 3
        if dv is not None and g != 0: dvv[n] = dv[row, col]
    cells[f"{tag}_entry"] = ent; cells[f"{tag}_gtcarrier"] = car
    if dv is not None: cells[f"{tag}_dv"] = dvv
    cells[f"{tag}_sample_in_file"] = [s in six for s in cells["sample"]]
cells.drop(columns=["site_row", "samp_col"]).to_csv(cache, sep="\t", index=False)
print("cells", len(cells))
