#!/usr/bin/env python3
"""Phase 4b test a: transmission of parent-private MEI sites to the child in the 6 complete trios among the 967.
Outputs results/phase4b/transmission_by_parent.tsv, transmission_pooled.tsv, child_private_in_parent.tsv.
Definitions (autosomal sites only, carrier = dosage >= 1, missing = -1):
  parent-private  : among all 967 genotyped samples except the child, the parent is the only carrier.
  parent-doubleton: among the 967 except the child, carriers are exactly the parent and one other sample that is not the other parent.
  het-parent rows : parent dosage 1 (expected transmission = 0.5 x sensitivity if real, ~0 if artefact); hom-parent rows: dosage 2 (expected 1 x sensitivity).
  child genotype missing -> excluded from the denominator (reported in n_child_missing).
  benchmark       : common sites (k908 >= 20), parent het, other parent genotyped non-carrier, child not missing.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4b_lib import *
sites, s967, in908, G = load_all()
ix = {s: i for i, s in enumerate(s967)}
ped = pd.read_csv(PED3202, sep=r"\s+", dtype=str).set_index("SampleID")
trios = []
for s in s967:
    f, m = ped.loc[s, "FatherID"], ped.loc[s, "MotherID"]
    if f in ix and m in ix: trios.append((s, f, m))
assert len(trios) == 6
aut = sites.autosome.values == 1
fam = sites.family.values; org = sites.origin.values
carr = G >= 1
ktot = carr.sum(1)
rows = []
def tally(mask, child_g, label, parent, child, other, gtype, fam_sel):
    """one row per family x origin for sites in mask"""
    for f in FAMILIES + ["all"]:
        for o in ["ont_only", "panel_seeded", "all"]:
            sel = mask & ((fam == f) if f != "all" else True) & ((org == o) if o != "all" else True)
            n = int(sel.sum()); nm = int((sel & (child_g < 0)).sum())
            d = n - nm; x = int((sel & (child_g >= 1)).sum())
            lo, hi = cp(x, d)
            rows.append(dict(parent=parent, child=child, other_parent=other, site_class=label, parent_genotype=gtype, family=f, origin=o,
                             n_sites=n, n_child_missing=nm, n_denominator=d, n_child_carries=x,
                             transmission_rate=x / d if d else np.nan, ci_lo=lo, ci_hi=hi))
for c, f, m in trios:
    for par, oth in ((f, m), (m, f)):
        gp, go, gc = G[:, ix[par]], G[:, ix[oth]], G[:, ix[c]]
        k_ex = ktot - (gc >= 1)                         # carriers excluding the child
        priv = aut & (gp >= 1) & (k_ex == 1)
        others_other = carr.copy(); others_other[:, [ix[c], ix[par], ix[oth]]] = False
        n_other = others_other.sum(1)                   # carriers excluding child and both parents
        dbl = aut & (gp >= 1) & (go < 1) & (n_other == 1)
        bench = aut & (sites.k908.values >= 20) & (gp >= 1) & (go == 0)
        for gname, gm in (("het", gp == 1), ("hom", gp == 2), ("any", gp >= 1)):
            tally(priv & gm, gc, "parent_private", par, c, oth, gname, None)
            tally(dbl & gm, gc, "parent_doubleton", par, c, oth, gname, None)
            tally(bench & gm, gc, "benchmark_common_k908>=20_other_parent_noncarrier", par, c, oth, gname, None)
R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT4B, "transmission_by_parent.tsv"), sep="\t", index=False)
# pooled over the 12 parents
key = ["site_class", "parent_genotype", "family", "origin"]
agg = R.groupby(key, sort=False)[["n_sites", "n_child_missing", "n_denominator", "n_child_carries"]].sum().reset_index()
agg["n_parents"] = R.groupby(key, sort=False)["parent"].nunique().values
agg["transmission_rate"] = agg.n_child_carries / agg.n_denominator.replace(0, np.nan)
ci = [cp(int(x), int(n)) for x, n in zip(agg.n_child_carries, agg.n_denominator)]
agg["ci_lo"] = [a for a, b in ci]; agg["ci_hi"] = [b for a, b in ci]
# cluster bootstrap over parents (12) for the pooled rate
parents = R.parent.unique(); rng = np.random.default_rng(7)
lo_b, hi_b = [], []
sub = R.set_index(key + ["parent"])
for i, r in agg.iterrows():
    s = R[(R.site_class == r.site_class) & (R.parent_genotype == r.parent_genotype) & (R.family == r.family) & (R.origin == r.origin)]
    g = s.groupby("parent")[["n_child_carries", "n_denominator"]].sum()
    if g.n_denominator.sum() == 0: lo_b.append(np.nan); hi_b.append(np.nan); continue
    est = []
    for _ in range(1000):
        pick = rng.choice(len(g), len(g)); d = g.n_denominator.values[pick].sum()
        if d > 0: est.append(g.n_child_carries.values[pick].sum() / d)
    lo_b.append(np.percentile(est, 2.5)); hi_b.append(np.percentile(est, 97.5))
agg["parent_bootstrap_lo"] = lo_b; agg["parent_bootstrap_hi"] = hi_b
agg.to_csv(os.path.join(OUT4B, "transmission_pooled.tsv"), sep="\t", index=False)
# children in the 908: child-private sites among the 908 must come from a parent
rows = []
for c, f, m in trios:
    if not in908[ix[c]]: continue
    gc, gf, gm = G[:, ix[c]], G[:, ix[f]], G[:, ix[m]]
    priv = aut & (gc >= 1) & (sites.k908.values == 1)
    for fa in FAMILIES + ["all"]:
        for o in ["ont_only", "panel_seeded", "all"]:
            sel = priv & ((fam == fa) if fa != "all" else True) & ((org == o) if o != "all" else True)
            pm = sel & ((gf < 0) | (gm < 0))
            infer = sel & ((gf >= 1) | (gm >= 1))
            notin = sel & (gf == 0) & (gm == 0)
            n = int(sel.sum()); d = int((sel & (gf >= 0) & (gm >= 0)).sum() + (infer & ((gf < 0) | (gm < 0))).sum())
            # denominator: sites where the parental status is determined (carried by a parent, or both parents genotyped non-carrier)
            den = int(infer.sum() + notin.sum()); x = int(infer.sum())
            lo, hi = cp(x, den)
            rows.append(dict(child=c, father=f, mother=m, family=fa, origin=o, n_child_private_in_908=n, n_in_father=int((sel & (gf >= 1)).sum()),
                             n_in_mother=int((sel & (gm >= 1)).sum()), n_in_either_parent=int(infer.sum()), n_neither_parent_both_genotyped=int(notin.sum()),
                             n_undetermined_parent_missing=int((sel & ~infer & ~notin).sum()), share_in_a_parent_of_determined=x / den if den else np.nan, ci_lo=lo, ci_hi=hi,
                             n_child_private_also_in_parent_hom=int((sel & ((gf == 2) | (gm == 2))).sum())))
C = pd.DataFrame(rows); C.to_csv(os.path.join(OUT4B, "child_private_in_parent.tsv"), sep="\t", index=False)
print(R.groupby(["site_class","parent_genotype"]).size()); print(agg[agg.parent_genotype.isin(["het"])].to_string()); print(C[C.origin=="all"].to_string())
print([ (c, in908[ix[c]]) for c,f,m in trios])
