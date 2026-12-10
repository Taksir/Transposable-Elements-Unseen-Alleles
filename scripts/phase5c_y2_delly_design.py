#!/usr/bin/env python3
"""Y2 for the DELLY carrier-count design for pi, computed with the same code path as yield_final_main.tsv (phase5b_yield.py:
functions mono() and yields(), class means of loci found by the cohort only and panel singletons, s = 0, pi forced non-decreasing).

DELLY design rows: results/phase4g/delly_K_pi_estimates.tsv, plateau >= 15, dist = raw (the rows behind the main-text pi(1) range
0.712-0.838 for Alu), m in {common, rare}, no-call cells treated as 'same' or 'zero'; pi(1) = pi1, pi(2) = pi2, pi(3..5) = pi3p.
The assembly and parent designs are recomputed as a check against yield_final_main.tsv, and the range over all designs with the
DELLY design included is reported.  Y2 is a range over designs, not an interval.

Output: results/phase5/yield_Y2_delly_design.tsv
Run   : python3 -I scripts/phase5c_y2_delly_design.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase5_lib import *

N = 908
sa = samples(); plat = sa.depth.values >= 15


def yields(cl, p1, p2, p35, s):          # copied from phase5b_yield.py
    g = 1 - s; p = {0: 0.0, 1: g * min(p1, 1), 2: g * min(p2, 1), 3: g * min(p35, 1), 4: g * min(p35, 1), 5: g * min(p35, 1), 6: g}
    y2 = sum((p[l] - p[l - 1]) / p[l] * cl["ont"][l] for l in range(1, 7)) + cl["pan"][1]
    y3 = cl["ont"][1] / p[1] + cl["pan"][1]
    return y2, y3


def mono(p1, p2, p35):                    # copied from phase5b_yield.py
    p1 = min(p1, 1); p2 = max(p1, min(p2, 1)); p35 = max(p2, min(p35, 1)); return p1, p2, p35


DK = pd.read_csv(os.path.join(ROOT, "results/phase4g/delly_K_pi_estimates.tsv"), sep="\t")
DK = DK[(DK.plateau_ge == 15) & (DK.dist == "raw")]
Y3t = pd.read_csv(os.path.join(ROOT, "results/phase4f/yield_three_numbers.tsv"), sep="\t")
PC = pd.read_csv(os.path.join(ROOT, "results/phase4g/parent_design_pi_a_corrected.tsv"), sep="\t")
FIN = pd.read_csv(os.path.join(OUT5, "yield_final_main.tsv"), sep="\t").set_index("family")

rows = []
for fam in FAM:
    cmix, cpl = {}, {}
    for tag, org in (("ont", "ont_only"), ("pan", "panel_seeded")):
        Mx = cell(fam, org); Kx = np.asarray(Mx.sum(1)).ravel().astype(int); cm, cp = {}, {}
        for l in range(1, 7):
            v = np.asarray(Mx[np.nonzero(Kx == l)[0]].sum(0)).ravel(); cm[l] = v.mean(); cp[l] = v[plat].mean()
        cmix[tag], cpl[tag] = cm, cp
    des = []
    for r in DK[DK.family == fam].itertuples():
        des.append(("delly_carrier_count", f"{r.m_kind}_nocall_{r.nocall}", r.pi1, r.pi2, r.pi3p, True))
    for r in Y3t[(Y3t.rule == "off") & (Y3t.family == fam) & (Y3t.design == "assembly")].itertuples():
        des.append(("assembly", r.source, r.pi1, r.pi2, r.pi35, True))
    for av in ("a_both_parents", "a_parent_delly_carrier"):
        for est in ("pi_A", "pi_B"):
            q = PC[(PC.rule == "off") & (PC.parent_set == "all33") & (PC.family == fam) & (PC.a_variant == av)].set_index("k_class")
            des.append(("parent_corrected_a", f"{av}_{est}", q.loc["k1", est], q.loc["k2", est], q.loc["k3-5", est], fam != "SVA"))
    for base, cl in (("cohort_mix908", cmix), ("plateau>=15", cpl)):
        y1 = cl["ont"][1] + cl["pan"][1]
        for (dn, src, p1, p2, p35, use2) in des:
            m1, m2, m35 = mono(p1, p2, p35)
            y2c, _ = yields(cl, m1, m2, m35, 0.0); y2u, _ = yields(cl, p1, p2, p35, 0.0)
            rows.append(dict(family=fam, depth_base=base, design=dn, source=src, pi1=min(p1, 1), pi2=min(p2, 1), pi35=min(p35, 1),
                             ratio_pi1_pi2=min(p1, 1) / min(p2, 1), used_for_Y2=use2, Y1=y1,
                             Y2_constrained=y2c if use2 else np.nan, Y2_constrained_rel_pct=(y2c / y1 - 1) * 100 if use2 else np.nan,
                             Y2_unconstrained=y2u if use2 else np.nan))
T = pd.DataFrame(rows)
# check: assembly + parent designs reproduce yield_final_main.tsv
for fam in FAM:
    for base, col in (("cohort_mix908", "cohort_mix"), ("plateau>=15", "plateau")):
        q = T[(T.family == fam) & (T.depth_base == base) & (T.design != "delly_carrier_count") & T.used_for_Y2]
        assert abs(q.Y2_constrained.min() - FIN.loc[fam, f"Y2_{col}_min"]) < 1e-3 and abs(q.Y2_constrained.max() - FIN.loc[fam, f"Y2_{col}_max"]) < 1e-3, (fam, base)
summ = []
for fam in FAM:
    for base in ("cohort_mix908", "plateau>=15"):
        q = T[(T.family == fam) & (T.depth_base == base) & T.used_for_Y2]; d = q[q.design == "delly_carrier_count"]; o = q[q.design != "delly_carrier_count"]
        summ.append(dict(family=fam, depth_base=base, design="summary", source="range",
                         Y1=q.Y1.iloc[0],
                         delly_Y2_min=d.Y2_constrained.min(), delly_Y2_max=d.Y2_constrained.max(),
                         delly_rel_pct_min=d.Y2_constrained_rel_pct.min(), delly_rel_pct_max=d.Y2_constrained_rel_pct.max(),
                         assembly_parent_Y2_min=o.Y2_constrained.min(), assembly_parent_Y2_max=o.Y2_constrained.max(),
                         assembly_parent_rel_pct_min=o.Y2_constrained_rel_pct.min(), assembly_parent_rel_pct_max=o.Y2_constrained_rel_pct.max(),
                         delly_inside_assembly_parent_range=bool(d.Y2_constrained.min() >= o.Y2_constrained.min() - 1e-9 and d.Y2_constrained.max() <= o.Y2_constrained.max() + 1e-9),
                         all_designs_Y2_min=q.Y2_constrained.min(), all_designs_Y2_max=q.Y2_constrained.max(),
                         all_designs_rel_pct_min=q.Y2_constrained_rel_pct.min(), all_designs_rel_pct_max=q.Y2_constrained_rel_pct.max()))
T = pd.concat([T, pd.DataFrame(summ)], ignore_index=True)
T.round(4).to_csv(os.path.join(OUT5, "yield_Y2_delly_design.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250)
print(T[T.design == "delly_carrier_count"][["family", "depth_base", "source", "pi1", "pi2", "pi35", "Y2_constrained", "Y2_constrained_rel_pct", "Y2_unconstrained"]].round(3).to_string())
print(pd.DataFrame(summ).round(3).T.to_string())
