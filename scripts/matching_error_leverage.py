#!/usr/bin/env python3
"""Leverage of a matching-error misspecification delta (error in m) on the corrected yield, chained through pi(1).

Chain: dY/dm = (dY/dpi(1)) * (dpi_hat(1)/dm).
  * dpi_hat(1)/dm: Proposition S7(4), relative change -N_s / {(1 - m) N_0} per unit error in m, so the absolute change is
    -pi(1) N_s / {(1 - m) N_0}.  Alu: N_s ~ 2,000 pairs, N_0 ~ 350 pairs with K_{-i} = 0 (theory/detection_theory.tex,
    matching-error remark), m = rare-pair value 0.028 (results/phase4f/m_range_and_u.tsv, Alu).
  * dY/dpi(1), leading term only, nested model: relative correction C1 = 2 {1 - pi(1)/pi(2)} Phi_2/Phi_1 with
    1 - pi(1)/pi(2) = {1 - pi(1)}/{2 - pi(1)}, so dC1/dpi(1) = -2 (Phi_2/Phi_1) / {2 - pi(1)}^2.  Evaluated at pi(1) = 0.8 and
    0.9 (not at r = 1).  Phi_2/Phi_1 is computed here for loci found by the cohort only (main rule, 908 genomes).
  * Simulation reference (Supplementary Table S2, last row; theory/detection_theory.tex): m = 0.03 for reference pairs and
    0.06 for rare pairs (delta = 0.03), pi(1) = 0.9: bias of pi_hat(1) -0.122, yield bias +7.9%, interval coverage 0.035.
Output: results/phase5/matching_error_leverage.tsv
Run   : python3 -I scripts/matching_error_leverage.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase5_lib import *

NS, N0 = 2000.0, 350.0
MR = pd.read_csv(os.path.join(ROOT, "results/phase4f/m_range_and_u.tsv"), sep="\t")
rows = []
for fam in FAM:
    M = cell(fam, "ont_only"); K = np.asarray(M.sum(1)).ravel().astype(int)
    phi1, phi2 = int((K == 1).sum()), int((K == 2).sum())
    r = phi2 / phi1
    for p1 in (0.8, 0.9):
        dC_dpi1 = -2 * r / (2 - p1) ** 2
        row = dict(family=fam, phi1_cohort_only=phi1, phi2_cohort_only=phi2, phi2_over_phi1=r, pi1=p1, dC1_dpi1=dC_dpi1)
        if fam == "Alu":
            m = 0.028
            amp_rel = NS / ((1 - m) * N0)
            dpi1_dm = -p1 * amp_rel
            row.update(N_s=NS, N_0=N0, m=m, amplification_relative=amp_rel, dpi1_dm_absolute=dpi1_dm,
                       leading_term_dY_rel_per_delta=dC_dpi1 * dpi1_dm,
                       naive_at_r1_dY_rel_per_delta=2 * r)
        rows.append(row)
sim = dict(family="Alu", pi1=0.9, sim_delta=0.03, sim_bias_pi1=-0.122, sim_yield_bias_rel=0.079, sim_yield_interval_coverage=0.035,
           sim_dY_rel_per_delta=0.079 / 0.03, sim_dpi1_per_delta=-0.122 / 0.03,
           note="simulation row of Supplementary Table S2 (m 0.03 reference / 0.06 rare)")
p1 = 0.9; r = [x for x in rows if x["family"] == "Alu" and x["pi1"] == 0.9][0]["phi2_over_phi1"]
sim["leading_term_dY_rel_given_sim_dpi1"] = (-2 * r / (2 - p1) ** 2) * (-0.122)
rows.append(sim)
T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT5, "matching_error_leverage.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250); print(T.round(4).T.to_string())
