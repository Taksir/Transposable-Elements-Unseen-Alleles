#!/usr/bin/env python3
"""Phase 4g task 3: loss stage of C cells. For count-1 het C cells (and A cells as control) look, in CHM13 coordinates (checked in phase4g_child_truth.py: panel and catalogue share coordinates), for an insertion record
(len(ALT)-len(REF) >= 50, |POS - cell pos| <= 200, min/max length ratio >= 0.7) at each pipeline stage:
  panel     giggles-panel-biallelic.vcf.gz (sites put into the graph panel; any panel path)
  genotyped giggles-genotypes-biallelic.vcf.gz (all genotyped sites, 967 samples, before the AC=0 filter); n carriers = samples with an ALT allele in GT
  final     final-vcf.unphased.vcf.gz (post-filter catalogue incl. non-MEI SVs).  A C cell has no MEI-classified catalogue site; a 'final' record here is a non-MEI record (C1) or an unmatched one.
Stage of loss (first stage lacking a record): no_panel; panel_not_genotyped; genotyped_AC0 (record with 0 carriers among the 967); genotyped_ge1_carrier_not_in_final; in_final.
Inputs dumped by bcftools+awk to work/phase4g/ins_*.tsv (chrom pos id d n_carriers n_missing) and panel_ins_children.tsv."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4g_lib import *
from phase4b_lib import wilson
D = pd.read_pickle(os.path.join(W4G, "delly_K_merged.pkl"))
D = D[D.hethom == "het"].copy()
def load(f, cols):
    x = pd.read_csv(os.path.join(W4G, f), sep="\t", header=None, names=cols, dtype={"chrom": str}); return {c: g.reset_index(drop=True) for c, g in x.groupby("chrom")}
PAN = load("panel_ins_children.tsv", ["chrom", "pos", "id", "d", "ac", "hprc_ac", "cc"])
GEN = load("ins_giggles-genotypes-biallelic.tsv", ["chrom", "pos", "id", "d", "n", "nmiss"])
FIN = load("ins_final-vcf.unphased.tsv", ["chrom", "pos", "id", "d", "n", "nmiss"])
sites = pd.read_csv(os.path.join(RES, "phase1b", "site_origin.tsv"), sep="\t") if False else None
def near(tab, r):
    g = tab.get(r.chrom)
    if g is None: return None
    l = g.d.values.astype(float); ok = (np.abs(g.pos.values - r.pos) <= 200) & (np.minimum(l, r.d) / np.maximum(l, r.d) >= 0.7)
    return g[ok]
rows = []
for r in D.itertuples():
    p = near(PAN, r); g = near(GEN, r); f = near(FIN, r)
    npan = 0 if p is None else len(p); ngen = 0 if g is None else len(g); nfin = 0 if f is None else len(f)
    gmax = int(g.n.max()) if ngen else -1; fmax = int(f.n.max()) if nfin else -1
    if npan == 0: st = "no_panel_record"
    elif ngen == 0: st = "panel_not_genotyped"
    elif gmax == 0: st = "genotyped_AC0"
    elif nfin == 0: st = "genotyped_with_carriers_not_in_final"
    else: st = "in_final"
    rows.append((r.cid, r.sample, r.group, r.family, r.depth_proxy, int(r.dK >= 0), r.dK, npan, ngen, gmax, nfin, fmax, st))
S = pd.DataFrame(rows, columns=["cid", "sample", "group", "family", "depth_proxy", "has_delly_call", "dK", "n_panel", "n_genotyped", "genotyped_max_carriers", "n_final", "final_max_carriers", "stage"])
S.to_csv(os.path.join(W4G, "loss_stage_cells.tsv.gz"), sep="\t", index=False)
out = []
for ds in (15, 10):
    for fam in FAMILIES + ["all"]:
        for grp, sub in (("C_with_delly_call", lambda d: d[(d.group == "C") & (d.has_delly_call == 1)]), ("C_no_delly_call", lambda d: d[(d.group == "C") & (d.has_delly_call == 0)]), ("C_all", lambda d: d[d.group == "C"]), ("A_control", lambda d: d[d.group == "A"])):
            d = S[(S.depth_proxy >= ds) & ((S.family == fam) if fam != "all" else True)]; d = sub(d); n = len(d)
            if n == 0: continue
            r = dict(plateau_ge=ds, family=fam, cell_group=grp, n_cells=n)
            for st in ["no_panel_record", "panel_not_genotyped", "genotyped_AC0", "genotyped_with_carriers_not_in_final", "in_final"]:
                x = int((d.stage == st).sum()); lo, hi = wilson(x, n); r[st] = x; r[st + "_share"] = x / n; r[st + "_lo"] = lo; r[st + "_hi"] = hi
            out.append(r)
O = pd.DataFrame(out); O.to_csv(os.path.join(OUT4G, "loss_stage_counts.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250)
print(O[O.plateau_ge == 10][["family", "cell_group", "n_cells", "no_panel_record", "panel_not_genotyped", "genotyped_AC0", "genotyped_with_carriers_not_in_final", "in_final"]].to_string())
