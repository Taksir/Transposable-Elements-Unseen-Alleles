#!/usr/bin/env python3
"""Phase 4f task (b): a = P(the child's assembly shows a transmitted allele).
For each of the 33 panel-child parents in the 908 whose child is in the HPRC r2 wave VCF: the parent's het private sites (k908 = 1, het, autosomal, other parent not a carrier among the 967)
by origin. Test whether the child's assembly carries a matching insertion allele (W200_R0.7, any haplotype, same rule as phase 4b: a missing child call with no carried match is excluded).
ont_only singletons: expected only the matching background (an ont_only singleton was by construction not seeded by the child). panel_seeded singletons: expected about a (plus
panel-seeded background that the child does not carry; the excess-corrected a divides by 1 - bg share, bg share from phase4f_parent_pi_counts.tsv if present).
Input: WORK/phase4c/hprc/<chrom>.tsv (all insertion alleles >= 50 bp of HPRC r2, 231 samples x 2 haplotypes). Intervals: Wilson (cells) and bootstrap over parents (2,000)."""
import os, sys, bisect
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4f_lib import *
from phase4d_lib import load
from phase4b_lib import load_all, wilson
m, sa, Da = load()
pp = panel_parents(); pp = pp[pp.in_908].copy()
hs = open(os.path.join(WORK, "phase4c", "hprc_samples_231.txt")).read().split()
pp["child_in_hprc"] = pp.child.isin(hs)
print("parents in 908:", pp.parent.nunique(), "with child in HPRC r2:", pp[pp.child_in_hprc].parent.nunique(), flush=True)
sites, s967, in908, G = load_all()
ix967 = {s: i for i, s in enumerate(s967)}
sidx = {s: i for i, s in enumerate(sa["sample"])}
ped = pd.read_csv(PED3202, sep=r"\s+", dtype=str).set_index("SampleID")
# parent private het sites
cells = []
for r in pp[pp.child_in_hprc].itertuples():
    j = sidx[r.parent]
    sel = (m.k908.values == 1) & (Da[:, j] == 1)
    other = ped.loc[r.child, "MotherID" if r.role == "father" else "FatherID"]
    for i in np.where(sel)[0]:
        if other in ix967 and G[int(m.row.iat[i]), ix967[other]] >= 1: continue
        cells.append((r.parent, r.child, r.role, m.id.iat[i], m.chrom.iat[i], int(m.pos.iat[i]), int(m.alt_minus_ref.iat[i]), m.family.iat[i], m.origin.iat[i]))
C = pd.DataFrame(cells, columns=["parent", "child", "role", "site", "chrom", "pos", "d", "family", "origin"])
print("cells", len(C), C.groupby(["family", "origin"]).size().to_dict(), flush=True)
# HPRC states of the children
cidx = {c: hs.index(c) for c in C.child.unique()}
byc = {c: g for c, g in C.groupby("chrom")}
hit = {}; miss = {}
for chrom, g in byc.items():
    f = os.path.join(WORK, "phase4c", "hprc", chrom + ".tsv"); assert os.path.exists(f + ".done"), f
    pos_sorted = np.sort(g.pos.values)
    recs = []
    for line in open(f):
        t = line.split("\t", 10); p = int(t[1])
        i = bisect.bisect_left(pos_sorted, p - 200)
        if i < len(pos_sorted) and pos_sorted[i] <= p + 200:
            recs.append((p, int(t[3]), t[9]))
    rp = np.array([r[0] for r in recs]); rd = np.array([r[1] for r in recs], float)
    for r in g.itertuples():
        near = np.where((np.abs(rp - r.pos) <= 200) & (np.minimum(rd, r.d) / np.maximum(rd, r.d) >= 0.7))[0]
        c = cidx[r.child]; st = [recs[k][2][2 * c:2 * c + 2] for k in near]
        carried = any("1" in s for s in st); missing = any("9" in s for s in st)
        hit[r.Index] = 1 if carried else (-1 if missing else 0)
    print(chrom, len(g), "sites", len(recs), "hprc records near", flush=True)
C["child_state"] = C.index.map(hit)
C.to_csv(os.path.join(W4F, "transmission_a_cells.tsv.gz"), sep="\t", index=False)
rng = np.random.default_rng(RNG_SEED)
rows = []
for fam in FAMILIES + ["all"]:
    for org in ["ont_only", "panel_seeded"]:
        d = C[(C.origin == org) & ((C.family == fam) if fam != "all" else True) & (C.child_state >= 0)]
        n = len(d); x = int((d.child_state == 1).sum()); lo, hi = wilson(x, n)
        per = d.groupby("parent").child_state.agg(["sum", "size"]); b = []
        if n:
            for _ in range(2000):
                s = per.iloc[rng.integers(0, len(per), len(per))]; b.append(s["sum"].sum() / s["size"].sum())
        blo, bhi = pctile(b) if b else (np.nan, np.nan)
        rows.append(dict(family=fam, origin=org, n_parents=int(d.parent.nunique()), n_sites_total=int(((C.origin == org) & ((C.family == fam) if fam != "all" else True)).sum()),
                         n_child_missing=int(((C.origin == org) & ((C.family == fam) if fam != "all" else True) & (C.child_state < 0)).sum()),
                         n_used=n, n_child_carries=x, share=x / n if n else np.nan, wilson_lo=lo, wilson_hi=hi, parent_boot_lo=blo, parent_boot_hi=bhi))
R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT4F, "transmission_a_by_family.tsv"), sep="\t", index=False)
per = C[C.child_state >= 0].groupby(["parent", "child", "origin"]).child_state.agg(n="size", n_child_carries="sum").reset_index()
per.to_csv(os.path.join(OUT4F, "transmission_a_by_parent.tsv"), sep="\t", index=False)
print(R.to_string())
