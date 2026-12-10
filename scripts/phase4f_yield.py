#!/usr/bin/env python3
"""Phase 4f task (g): three numbers per family per added genome at plateau depth (samples with proxy >= 15), 908 cohort, flag rule off / main / sens.
c_l(origin) = mean over plateau samples of the number of carried sites with k908 = l (any genotype; l = 1..6).  A site with l carriers contributes l carrier incidences, so
  (1) naive yield          Y1 = c_1(ont_only) + c_1(panel_seeded)                                   (= Phi_1/n for plateau samples)
  (2) corrected yield      Y2 = sum_l [pi(l) - pi(l-1)] / pi(l) * c_l(ont_only)  + c_1(panel_seeded)
        (theory Prop. corr (4): Yhat = (1/n) sum_l l [pi(l)-pi(l-1)] Phi_l / pi(l), with l Phi_l / n = c_l; pi(0) = 0; pi(l) = 1 for l >= 6; panel_seeded entries are not discovered by the
         cohort, so they are added as observed.)  Leading term: c_1 + 2 (1 - pi(1)/pi(2)) c_2/2 ... i.e. Y2 - Y1(ont_only) = (1 - pi1/pi2) c_2 + sum_{l>=3} (...).
  (3) latent new alleles    Y3 = c_1(ont_only)/pi(1) + c_1(panel_seeded)    (private alleles per genome)
pi sources: assembly design = phase4f_k_identification (plateau>=15, filter all, count class 1): pi(1) under gm 'common' and 'rare' (both given), pi(2) = p2 in {1, 0.9, 0.8} (the pi(2) used when pi(1) was
estimated), pi(3..5) = 1 (not measurable by the assembly design). Parent design = phase4f_parent_pi (all 33 parents, a measured): pi(1) = pi_A or pi_B at k1, pi(2) at k2, pi(3..5) at k3-5 (each capped at 1).
Intervals: yield evaluated at the lower and upper limit of pi(1) (others at point). Flag rule: the pi estimates are the ones computed under the same rule."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4f_lib import *
from phase4d_lib import load
m, sa, Da = load()
plat = (sa.depth.values >= PLATEAU)
K = pd.read_csv(os.path.join(OUT4F, "k_identification_pi1.tsv"), sep="\t")
P = pd.read_csv(os.path.join(OUT4F, "parent_design_pi.tsv"), sep="\t")
rows_c = []; C = {}
for rule in RULES:
    kp = keep_mask(m.id.values, m.origin.values, rule)
    for f in FAMILIES:
        for og in ("ont_only", "panel_seeded"):
            sel0 = kp & (m.family.values == f) & (m.origin.values == og)
            for l in range(1, 7):
                sel = sel0 & (m.k908.values == l)
                c_plat = (Da[sel] >= 1).sum(0)[plat].mean(); c_all = (Da[sel] >= 1).sum(0).mean()
                C[(rule, f, og, l)] = c_plat
                rows_c.append(dict(rule=rule, family=f, origin=og, k=l, n_sites=int(sel.sum()), mean_per_plateau_sample=c_plat, mean_per_sample_all908=c_all, n_plateau=int(plat.sum())))
pd.DataFrame(rows_c).to_csv(os.path.join(OUT4F, "yield_class_means.tsv"), sep="\t", index=False)
# homozygous singletons
hz = []
for f in FAMILIES + ["all"]:
    for og in ("ont_only", "panel_seeded"):
        sel = (m.k908.values == 1) & (m.origin.values == og) & ((m.family.values == f) if f != "all" else True)
        hz.append(dict(family=f, origin=og, k1_sites=int(sel.sum()), k1_sites_hom_carrier=int((Da[sel] == 2).any(1).sum())))
pd.DataFrame(hz).to_csv(os.path.join(OUT4F, "yield_hom_singletons.tsv"), sep="\t", index=False)


def yields(rule, f, p1, p2, p35):
    p = {0: 0.0, 1: min(p1, 1.0), 2: min(p2, 1.0), 3: min(p35, 1.0), 4: min(p35, 1.0), 5: min(p35, 1.0), 6: 1.0}
    y2o = sum((p[l] - p[l - 1]) / p[l] * C[(rule, f, "ont_only", l)] for l in range(1, 7))
    c1o, c1p = C[(rule, f, "ont_only", 1)], C[(rule, f, "panel_seeded", 1)]
    return dict(Y1_naive=c1o + c1p, Y2_corrected=y2o + c1p, Y2_ont_only_part=y2o, Y3_latent=c1o / p[1] + c1p)


rows = []
for rule in RULES:
    for f in FAMILIES:
        # assembly design
        for gmv in ("common", "rare"):
            for p2 in (1.0, 0.9, 0.8):
                r = K[(K.rule == rule) & (K.sample_set == "plateau>=15") & (K.filt == "all") & (K.family == f) & (K.hprc_count_class == "c1") & (K.gm_variant == gmv) & (K.pi2_assumed == p2)].iloc[0]
                base = yields(rule, f, r.pi1, p2, 1.0); lo = yields(rule, f, r.pi1_lo, p2, 1.0); hi = yields(rule, f, r.pi1_hi, p2, 1.0)
                rows.append(dict(rule=rule, family=f, design="assembly", source=f"K_{gmv}_pi2={p2}", pi1=min(r.pi1, 1), pi1_lo=r.pi1_lo, pi1_hi=r.pi1_hi, pi2=p2, pi35=1.0, pi1_over_pi2=min(r.pi1, 1) / p2,
                                 **base, Y2_at_pi1_lo=lo["Y2_corrected"], Y2_at_pi1_hi=hi["Y2_corrected"], Y3_at_pi1_lo=lo["Y3_latent"], Y3_at_pi1_hi=hi["Y3_latent"]))
        # parent design
        for est in ("pi_A", "pi_B"):
            q = P[(P.rule == rule) & (P.parent_set == "all33") & (P.family == f) & (P.x_source == "a_measured")].set_index("k_class")
            p1, p2, p35 = q.loc["k1", est], q.loc["k2", est], q.loc["k3-5", est]
            lo_, hi_ = q.loc["k1", est + "_lo"], q.loc["k1", est + "_hi"]
            base = yields(rule, f, p1, p2, p35); lo = yields(rule, f, lo_, p2, p35); hi = yields(rule, f, hi_, p2, p35)
            rows.append(dict(rule=rule, family=f, design="parent", source=est, pi1=min(p1, 1), pi1_lo=lo_, pi1_hi=hi_, pi2=min(p2, 1), pi35=min(p35, 1), pi1_over_pi2=min(p1, 1) / min(p2, 1),
                             **base, Y2_at_pi1_lo=lo["Y2_corrected"], Y2_at_pi1_hi=hi["Y2_corrected"], Y3_at_pi1_lo=lo["Y3_latent"], Y3_at_pi1_hi=hi["Y3_latent"]))
Y = pd.DataFrame(rows)
Y.to_csv(os.path.join(OUT4F, "yield_three_numbers.tsv"), sep="\t", index=False)
# ranges per design
rg = Y.groupby(["rule", "family", "design"]).agg(pi1_min=("pi1", "min"), pi1_max=("pi1", "max"), ratio_min=("pi1_over_pi2", "min"), ratio_max=("pi1_over_pi2", "max"), Y1_naive=("Y1_naive", "first"),
                                                    Y2_min=("Y2_corrected", "min"), Y2_max=("Y2_corrected", "max"), Y3_min=("Y3_latent", "min"), Y3_max=("Y3_latent", "max")).reset_index()
rg.to_csv(os.path.join(OUT4F, "yield_ranges_by_design.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250)
print(rg.round(3).to_string())
