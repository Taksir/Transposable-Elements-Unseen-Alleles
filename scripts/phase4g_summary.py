#!/usr/bin/env python3
"""Phase 4g Request Y.A and Y.D: per-family loss-stage table (from loss_stage_counts.tsv) and one-row-per-family summary (from existing tables only; flags off, plateau >= 15 for the cells, s from plateau >= 10)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4g_lib import *
L = pd.read_csv(os.path.join(OUT4G, "loss_stage_counts.tsv"), sep="\t")
L = L[(L.family != "all") & L.cell_group.isin(["C_with_delly_call", "C_no_delly_call", "C_all", "A_control"])]
L["label_loss_note"] = "in_final = non-MEI record in the final VCF: label loss (counts against the family count, not against the total insertion catalogue)"
L.to_csv(os.path.join(OUT4G, "loss_stage_by_family.tsv"), sep="\t", index=False)
Rg = pd.read_csv(os.path.join(OUT4F, "yield_ranges_by_design.tsv"), sep="\t"); Rg = Rg[Rg.rule == "off"].set_index(["family", "design"])
Ys = pd.read_csv(os.path.join(OUT4G, "yield_with_s_ranges.tsv"), sep="\t"); Ys = Ys[(Ys.rule == "off") & (Ys.plateau_s == 10)].set_index(["family", "design"])
Dl = pd.read_csv(os.path.join(OUT4G, "delly_K_pi_estimates.tsv"), sep="\t")
Pc = pd.read_csv(os.path.join(OUT4G, "parent_design_pi_a_corrected.tsv"), sep="\t"); Pc = Pc[(Pc.rule == "off") & (Pc.parent_set == "all33") & Pc.a_variant.isin(["a_both_parents", "a_parent_delly_carrier"])]
print(Dl.columns.tolist()); print(Dl.head(3).to_string())
rows = []
for f in FAMILIES:
    d = Dl[(Dl.family == f) & (Dl.plateau_ge == 15) & (Dl.dist == "raw")] if "plateau_ge" in Dl else None
    p1d = (d.pi1.min(), d.pi1.max()) if d is not None and len(d) else (np.nan, np.nan)
    rd = (d.ratio.min(), d.ratio.max()) if d is not None and len(d) and "ratio" in d else (np.nan, np.nan)
    pc1 = Pc[(Pc.family == f) & (Pc.k_class == "k1")]; pr = Pc[(Pc.family == f) & (Pc.k_class == "ratio_k1_over_k2")]
    pv = pd.concat([pc1.pi_A, pc1.pi_B]); rv = pd.concat([pr.pi_A, pr.pi_B]).dropna()
    a, p, q = Rg.loc[(f, "assembly")], Rg.loc[(f, "parent")], Ys.loc[(f, "rawcall_L_model")]
    rows.append(dict(family=f, pi1_K_identification_range=f"{a.pi1_min:.3f}-{a.pi1_max:.3f}", pi1_Delly_K_range=f"{p1d[0]:.3f}-{p1d[1]:.3f}", pi1_parent_corrected_a_range=f"{pv.min():.3f}-{pv.max():.3f}", pi1_parent_4f_a_range=f"{p.pi1_min:.3f}-{p.pi1_max:.3f}",
                     ratio_K_identification=f"{a.ratio_min:.3f}-{a.ratio_max:.3f}", ratio_Delly_K=f"{rd[0]:.3f}-{rd[1]:.3f}", ratio_parent_corrected_a=f"{rv.min():.3f}-{rv.max():.3f}",
                     Y1_naive=round(a.Y1_naive, 3), Y2_assembly=f"{a.Y2_min:.2f}-{a.Y2_max:.2f}", Y2_parent_4f_a=f"{p.Y2_min:.2f}-{p.Y2_max:.2f}", Y2_all_designs=f"{min(a.Y2_min, p.Y2_min):.2f}-{max(a.Y2_max, p.Y2_max):.2f}",
                     Y3_without_s_all_designs=f"{min(a.Y3_min, p.Y3_min):.2f}-{max(a.Y3_max, p.Y3_max):.2f}", Y3_with_s_all_designs=f"{min(Ys.loc[(f, 'assembly')].Y3_with_s_min, Ys.loc[(f, 'parent')].Y3_with_s_min):.2f}-{max(Ys.loc[(f, 'assembly')].Y3_with_s_max, Ys.loc[(f, 'parent')].Y3_with_s_max):.2f}",
                     s=f"{q.s:.3f} ({q.s_lo:.3f}-{q.s_hi:.3f})", source_pi1="k_identification_pi1.tsv (4f); delly_K_pi_estimates.tsv; parent_design_pi_a_corrected.tsv; parent_design_pi.tsv (4f)", source_Y="yield_ranges_by_design.tsv (4f) for Y1, Y2, Y3 without s; yield_with_s_ranges.tsv (4g) for Y3 with s; s from site_loss_s_estimates.tsv"))
S = pd.DataFrame(rows); S.to_csv(os.path.join(OUT4G, "summary_by_family.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250); print(S.T.to_string())
