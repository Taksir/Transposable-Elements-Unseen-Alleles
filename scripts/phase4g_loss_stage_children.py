#!/usr/bin/env python3
"""Phase 4g task 3 (children): the stage-of-loss check of phase4g_loss_stage.py applied to the child-assembly C cells (no matched catalogue site) of phase4g_child_truth.py, HPRC count 1 and 2-5 (CHM13 coordinates). Stages as there."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4g_lib import *
from phase4b_lib import wilson
T = pd.read_csv(os.path.join(W4G, "child_truth_cells.tsv.gz"), sep="\t", dtype={"chrom": str})
def load(f, cols):
    x = pd.read_csv(os.path.join(W4G, f), sep="\t", header=None, names=cols, dtype={"chrom": str}); return {c: g.reset_index(drop=True) for c, g in x.groupby("chrom")}
PAN = load("panel_ins_children.tsv", ["chrom", "pos", "id", "d", "ac", "hprc_ac", "cc"]); GEN = load("ins_giggles-genotypes-biallelic.tsv", ["chrom", "pos", "id", "d", "n", "nmiss"]); FIN = load("ins_final-vcf.unphased.tsv", ["chrom", "pos", "id", "d", "n", "nmiss"])
def near(tab, r):
    g = tab.get(r.chrom)
    if g is None: return None
    l = g.d.values.astype(float); ok = (np.abs(g.pos.values - r.pos) <= 200) & (np.minimum(l, r.d) / np.maximum(l, r.d) >= 0.7); return g[ok]
st = []
for r in T.itertuples():
    if r.status != "C": st.append(""); continue
    p, g, f = near(PAN, r), near(GEN, r), near(FIN, r)
    npan = 0 if p is None else len(p); ngen = 0 if g is None else len(g); nfin = 0 if f is None else len(f); gmax = int(g.n.max()) if ngen else -1
    st.append("no_panel_record" if npan == 0 else "panel_not_genotyped" if ngen == 0 else "genotyped_AC0" if gmax == 0 else "genotyped_with_carriers_not_in_final" if nfin == 0 else "in_final")
T["stage"] = st; C = T[T.status == "C"]
out = []
for fam in FAMILIES + ["all"]:
    for acl in ["1", "2-5", "6-20", ">20"]:
        d = C[(C.ac_class == acl) & ((C.family == fam) if fam != "all" else True)]; n = len(d)
        if n == 0: continue
        r = dict(family=fam, ac_class=acl, n_C_cells=n)
        for s in ["no_panel_record", "panel_not_genotyped", "genotyped_AC0", "genotyped_with_carriers_not_in_final", "in_final"]:
            x = int((d.stage == s).sum()); lo, hi = wilson(x, n); r[s] = x; r[s + "_share"] = x / n; r[s + "_lo"] = lo; r[s + "_hi"] = hi
        out.append(r)
O = pd.DataFrame(out); O.to_csv(os.path.join(OUT4G, "loss_stage_child_C_cells.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250); print(O[["family", "ac_class", "n_C_cells", "no_panel_record", "panel_not_genotyped", "genotyped_AC0", "genotyped_with_carriers_not_in_final", "in_final"]].to_string())
