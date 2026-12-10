#!/usr/bin/env python3
"""Phase 4g (Request Y.B): yield with a k-independent site loss s, dropping the pi(6+) = 1 assumption of phase4f_yield.py (phase4f tables are not touched).
Model: pi(l) = (1 - s) * q(l) for every l >= 1, with q the k-dependent part (q(6+) = 1).  Then
  Y2 = sum_l [pi(l) - pi(l-1)]/pi(l) * c_l(ont_only) + c_1(panel_seeded):  s cancels for l >= 2 and the l = 1 term is c_1 whatever s is, so Y2 does not depend on s (checked numerically).
  Y3 = c_1(ont_only) / ((1 - s) q(1)) + c_1(panel_seeded)   (latent new alleles per genome at plateau depth); s scales only the ont_only part.
q(1), q(2), q(3-5) come from the phase4f designs (results/phase4f/yield_three_numbers.tsv, read only).  Because those pi estimates are themselves identified assuming pi(6+) = 1, they are
read here as q (the k-dependent part), so Y3_with_s is the 4f Y3 divided through by (1 - s) on the ont_only part.
s = pooled L (raw-call supported, no catalogue site within 1 kb) over HPRC count classes 2-5 and 6-20, plateau >= 10 and 15 (results/phase4g/C_decomposition_by_count_class.tsv), cell-count weighted;
interval from the per-class intervals treated as normal (se = width/3.92), independent across classes (approximation).
Extra design 'rawcall_L_model': q(1) = (1 - d1/(1-s))...  i.e. pi(1) = 1 - s - d1, pi(2+) = 1 - s, with d1 = k-dependent part of L at count 1 (L at count 1 minus L at count > 20; table column L_k_dependent_vs_gt20)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4g_lib import *
CM = pd.read_csv(os.path.join(OUT4F, "yield_class_means.tsv"), sep="\t")
Y4 = pd.read_csv(os.path.join(OUT4F, "yield_three_numbers.tsv"), sep="\t")
D = pd.read_csv(os.path.join(OUT4G, "C_decomposition_by_count_class.tsv"), sep="\t")
C = {(r.rule, r.family, r.origin, r.k): r.mean_per_plateau_sample for r in CM.itertuples()}


def s_est(pl, f):
    d = D[(D.plateau_ge == pl) & (D.family == f) & D.hprc_count_class.isin(["2-5", "6-20"])]
    w = d.n_cells_total.values / d.n_cells_total.sum(); se = (d.L_hi.values - d.L_lo.values) / 3.92
    s = (w * d.L.values).sum(); sse = np.sqrt(((w * se) ** 2).sum())
    return s, max(0.0, s - 1.96 * sse), s + 1.96 * sse


def d1_est(pl, f):
    r = D[(D.plateau_ge == pl) & (D.family == f) & (D.hprc_count_class == "1")].iloc[0]
    return r.L_k_dependent_vs_gt20, r.L_k_dep_lo, r.L_k_dep_hi


def yields(rule, f, p1, p2, p35, s):
    g = 1 - s; p = {0: 0.0, 1: g * min(p1, 1), 2: g * min(p2, 1), 3: g * min(p35, 1), 4: g * min(p35, 1), 5: g * min(p35, 1), 6: g}
    y2 = sum((p[l] - p[l - 1]) / p[l] * C[(rule, f, "ont_only", l)] for l in range(1, 7)) + C[(rule, f, "panel_seeded", 1)]
    y3 = C[(rule, f, "ont_only", 1)] / p[1] + C[(rule, f, "panel_seeded", 1)]
    return y2, y3


S = {(pl, f): s_est(pl, f) for pl in (10, 15) for f in FAMILIES}
pd.DataFrame([dict(plateau_ge=pl, family=f, s=v[0], s_lo=v[1], s_hi=v[2], d1_count1=d1_est(pl, f)[0], d1_lo=d1_est(pl, f)[1], d1_hi=d1_est(pl, f)[2]) for (pl, f), v in S.items()]).to_csv(os.path.join(OUT4G, "site_loss_s_estimates.tsv"), sep="\t", index=False)
rows = []
for pl in (10, 15):
    for rule in RULES:
        for f in FAMILIES:
            s, slo, shi = S[(pl, f)]; d1, d1lo, d1hi = d1_est(pl, f)
            c1o = C[(rule, f, "ont_only", 1)]; c1p = C[(rule, f, "panel_seeded", 1)]
            sub = Y4[(Y4.rule == rule) & (Y4.family == f)]
            for r in sub.itertuples():
                y2_0, y3_0 = yields(rule, f, r.pi1, r.pi2, r.pi35, 0.0); y2_s, y3_s = yields(rule, f, r.pi1, r.pi2, r.pi35, s)
                assert abs(y2_0 - y2_s) < 1e-9 and abs(y3_0 - r.Y3_latent) < 1e-6 and abs(y2_0 - r.Y2_corrected) < 1e-6
                rows.append(dict(plateau_s=pl, rule=rule, family=f, design=r.design, source=r.source, pi1_q=min(r.pi1, 1), pi2_q=min(r.pi2, 1), s=s, s_lo=slo, s_hi=shi, Y1_naive=r.Y1_naive, Y2_corrected=y2_s,
                                 Y3_without_s=y3_0, Y3_with_s=y3_s, Y3_with_s_at_s_lo=yields(rule, f, r.pi1, r.pi2, r.pi35, slo)[1], Y3_with_s_at_s_hi=yields(rule, f, r.pi1, r.pi2, r.pi35, shi)[1]))
            # rawcall L model: pi(1) = 1 - s - d1, pi(2+) = 1 - s
            for tag, dd in (("d1", d1), ("d1_lo", d1lo), ("d1_hi", d1hi)):
                q1 = (1 - s - dd) / (1 - s); y2_s, y3_s = yields(rule, f, q1, 1.0, 1.0, s)
                rows.append(dict(plateau_s=pl, rule=rule, family=f, design="rawcall_L_model", source=tag, pi1_q=q1, pi2_q=1.0, s=s, s_lo=slo, s_hi=shi, Y1_naive=c1o + c1p, Y2_corrected=y2_s,
                                 Y3_without_s=yields(rule, f, q1, 1.0, 1.0, 0.0)[1], Y3_with_s=y3_s, Y3_with_s_at_s_lo=yields(rule, f, q1, 1.0, 1.0, slo)[1], Y3_with_s_at_s_hi=yields(rule, f, q1, 1.0, 1.0, shi)[1]))
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT4G, "yield_with_s.tsv"), sep="\t", index=False)
# per-family ranges
g = R.groupby(["plateau_s", "rule", "family", "design"]).agg(s=("s", "first"), s_lo=("s_lo", "first"), s_hi=("s_hi", "first"), pi1_min=("pi1_q", "min"), pi1_max=("pi1_q", "max"), Y1=("Y1_naive", "first"),
    Y2_min=("Y2_corrected", "min"), Y2_max=("Y2_corrected", "max"), Y3_without_s_min=("Y3_without_s", "min"), Y3_without_s_max=("Y3_without_s", "max"), Y3_with_s_min=("Y3_with_s", "min"), Y3_with_s_max=("Y3_with_s", "max"),
    Y3_with_s_at_s_hi_max=("Y3_with_s_at_s_hi", "max")).reset_index()
g.to_csv(os.path.join(OUT4G, "yield_with_s_ranges.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250)
print(pd.read_csv(os.path.join(OUT4G, "site_loss_s_estimates.tsv"), sep="\t").round(3).to_string())
print(g[(g.rule == "off")].round(3).to_string())
