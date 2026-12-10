#!/usr/bin/env python3
"""Reviewer items 1, 2 (and 5 table): Y1 with delete-one-genome jackknife intervals everywhere; Y2 as relative correction with pi non-decreasing in k;
Y3 at plateau only. New tables: yield_final_main.tsv, yield_final_supplement.tsv, *_jackknife.tsv (supersede the bootstrap-interval versions).
Jackknife: delete each of the 908 genomes in turn (carrier counts K recomputed without it), recompute the statistic, SE = sqrt((n-1)/n * sum (theta_j - mean)^2),
interval = point +- 1.96 SE. Intervals treat the 908 as a random draw from a population with this group and depth mix.
Run: python3 -I scripts/phase5b_yield.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase5_lib import *
N = 908; Z = 1.96
sa = samples(); sp = sa.super_pop.values; bins = sa.bin.values; dep = sa.depth.values; plat = dep >= 15

def prep(M):
    K = np.asarray(M.sum(1)).ravel().astype(int)
    r1 = np.nonzero(K == 1)[0]; u = np.asarray(M[r1].sum(0)).ravel().astype(float)
    r2 = np.nonzero(K == 2)[0]; sub = M[r2].tocsr(); ab = np.array([sub.indices[sub.indptr[i]:sub.indptr[i + 1]] for i in range(len(r2))])
    return u, ab
def jk_subset(u, ab, S):
    """Y1 statistic mean of singleton count over genomes in S (cohort K=1); delete-one over all N genomes."""
    S = S.astype(float); nS = S.sum(); US = (u * S).sum()
    d = np.zeros(N)
    if len(ab):
        a, b = ab[:, 0], ab[:, 1]; np.add.at(d, a, S[b]); np.add.at(d, b, S[a])
    th = (US - S * u + d) / (nS - S)
    se = np.sqrt((N - 1) / N * ((th - th.mean()) ** 2).sum())
    pt = US / nS
    return pt, se, pt - Z * se, pt + Z * se
def cell_prep(fam, origin):
    return prep(cell(fam, origin))
PREP = {(f, o): cell_prep(f, o) for f in FAM for o in ("all", "ont_only")}
METHOD = "delete-one-genome jackknife (908 deletions), point +- 1.96 SE"

rows = {"overall": [], "group": [], "bin": [], "group_bin": []}
for (fam, origin), (u, ab) in PREP.items():
    def add(key, S, **kw):
        if S.sum() < 2: return
        pt, se, lo, hi = jk_subset(u, ab, S); rows[key].append(dict(family=fam, origin=origin, **kw, n_genomes=int(S.sum()), yield_mean=pt, jackknife_se=se, lo=lo, hi=hi, interval_method=METHOD))
    allm = np.ones(N, bool); add("overall", allm, stratum="ALL")
    for g in GROUPS5: add("group", sp == g, group=g)
    for b in BINS: add("bin", bins == b, depth_bin=b)
    add("bin", plat, depth_bin="plateau>=15")
    for g in GROUPS5:
        for b in BINS: add("group_bin", (sp == g) & (bins == b), group=g, depth_bin=b)
names = dict(overall="loo_yield_overall_jackknife.tsv", group="loo_yield_by_group_cohort_jackknife.tsv", bin="loo_yield_by_depth_bin_jackknife.tsv", group_bin="loo_yield_by_group_depth_jackknife.tsv")
for k, v in rows.items(): pd.DataFrame(v).round(4).to_csv(os.path.join(OUT5, names[k]), sep="\t", index=False)

# within-group yield at n = 150, delete-one within the group (statistic rarefied to min(150, n_g - 1); EUR has n_g = 150 so 149 is used for its deleted fits)
wg = []
for fam in FAM:
    for origin in ("all", "ont_only"):
        for g in GROUPS5:
            M = cell(fam, origin, group=g).tocsc(); ng = M.shape[1]; A = np.asarray(M.sum(1)).ravel().astype(int)
            pt = rarefy_phi1(A, ng, 150) / 150 if ng > 150 else float(np.bincount(A, minlength=ng + 1)[1]) / 150
            th = []
            for j in range(ng):
                Aj = A - np.asarray(M[:, j].todense()).ravel().astype(int); n1 = min(150, ng - 1)
                th.append(rarefy_phi1(Aj, ng - 1, n1) / n1)
            th = np.array(th); se = np.sqrt((ng - 1) / ng * ((th - th.mean()) ** 2).sum())
            wg.append(dict(family=fam, origin=origin, group=g, n_group=ng, within_group_yield_n150=pt, jackknife_se=se, lo=pt - Z * se, hi=pt + Z * se,
                           interval_method="delete-one-genome jackknife within the group, point +- 1.96 SE; deleted fits rarefied to min(150, n_g-1)"))
pd.DataFrame(wg).round(4).to_csv(os.path.join(OUT5, "within_group_yield_n150_jackknife.tsv"), sep="\t", index=False)

# ------------------------------------------------------------- Y1/Y2/Y3 final (main = loci, flag main)
Y3t = pd.read_csv(os.path.join(ROOT, "results/phase4f/yield_three_numbers.tsv"), sep="\t")
PC = pd.read_csv(os.path.join(ROOT, "results/phase4g/parent_design_pi_a_corrected.tsv"), sep="\t")
SS = pd.read_csv(os.path.join(ROOT, "results/phase4g/site_loss_s_estimates.tsv"), sep="\t"); SS = SS[SS.plateau_ge == 10].set_index("family")
def yields(cl, p1, p2, p35, s):
    g = 1 - s; p = {0: 0.0, 1: g * min(p1, 1), 2: g * min(p2, 1), 3: g * min(p35, 1), 4: g * min(p35, 1), 5: g * min(p35, 1), 6: g}
    y2 = sum((p[l] - p[l - 1]) / p[l] * cl["ont"][l] for l in range(1, 7)) + cl["pan"][1]
    y3 = cl["ont"][1] / p[1] + cl["pan"][1]
    return y2, y3
def mono(p1, p2, p35):
    p1 = min(p1, 1); p2 = max(p1, min(p2, 1)); p35 = max(p2, min(p35, 1)); return p1, p2, p35
main, supp = [], []
for fam in FAM:
    cmix, cpl = {}, {}
    for tag, org in (("ont", "ont_only"), ("pan", "panel_seeded")):
        Mx = cell(fam, org); Kx = np.asarray(Mx.sum(1)).ravel().astype(int); cm, cp = {}, {}
        for l in range(1, 7):
            v = np.asarray(Mx[np.nonzero(Kx == l)[0]].sum(0)).ravel(); cm[l] = v.mean(); cp[l] = v[plat].mean()
        cmix[tag], cpl[tag] = cm, cp
    u, ab = PREP[(fam, "all")]
    des = []
    for r in Y3t[(Y3t.rule == "off") & (Y3t.family == fam) & (Y3t.design == "assembly")].itertuples(): des.append(("assembly", r.source, r.pi1, r.pi2, r.pi35, True))
    for av in ("a_both_parents", "a_parent_delly_carrier"):
        for est in ("pi_A", "pi_B"):
            q = PC[(PC.rule == "off") & (PC.parent_set == "all33") & (PC.family == fam) & (PC.a_variant == av)].set_index("k_class")
            des.append(("parent_corrected_a", f"{av}_{est}", q.loc["k1", est], q.loc["k2", est], q.loc["k3-5", est], fam != "SVA"))
    s, slo, shi = SS.loc[fam, ["s", "s_lo", "s_hi"]]
    res = {}
    for base, cl, S in (("cohort_mix908", cmix, np.ones(N, bool)), ("plateau>=15", cpl, plat)):
        y1 = cl["ont"][1] + cl["pan"][1]; pt, se, lo, hi = jk_subset(u, ab, S); assert abs(pt - y1) < 1e-9, (pt, y1)
        y2c, y2u, y3, y3s = [], [], [], []
        for (dn, src, p1, p2, p35, use2) in des:
            m1, m2, m35 = mono(p1, p2, p35)
            a_c, _ = yields(cl, m1, m2, m35, 0.0); a_u, b3 = yields(cl, p1, p2, p35, 0.0); _, b3s = yields(cl, p1, p2, p35, s)
            viol = (min(p2, 1) < min(p1, 1)) or (min(p35, 1) < min(p2, 1))
            supp.append(dict(family=fam, depth_base=base, design=dn, source=src, pi1=min(p1, 1), pi2=min(p2, 1), pi35=min(p35, 1), pi_non_decreasing_as_measured=not viol, used_for_Y2_main=use2,
                             Y1=y1, Y2_constrained=a_c if use2 else np.nan, Y2_constrained_rel_pct=(a_c / y1 - 1) * 100 if use2 else np.nan, Y2_unconstrained=a_u if use2 else np.nan,
                             Y3_without_s=b3, Y3_with_s=b3s,
                             note=("Y3 valid only at plateau (pi(1), s measured at proxy >= 15); cohort-mix Y3 is not a valid latent count" if base == "cohort_mix908" else "")))
            if use2: y2c.append(a_c); y2u.append(a_u)
            y3.append(b3); y3s.append(b3s)
        res[base] = dict(y1=y1, se=se, lo=lo, hi=hi, y2c=y2c, y2u=y2u, y3=y3, y3s=y3s)
    a, b = res["cohort_mix908"], res["plateau>=15"]
    main.append(dict(family=fam, unit="locus", flag_rule="main",
        Y1_cohort_mix=a["y1"], Y1_cohort_mix_jk_se=a["se"], Y1_cohort_mix_lo=a["lo"], Y1_cohort_mix_hi=a["hi"],
        Y1_plateau=b["y1"], Y1_plateau_jk_se=b["se"], Y1_plateau_lo=b["lo"], Y1_plateau_hi=b["hi"],
        Y2_rel_correction_pct_min_cohort_mix=(min(a["y2c"]) / a["y1"] - 1) * 100, Y2_rel_correction_pct_max_cohort_mix=(max(a["y2c"]) / a["y1"] - 1) * 100,
        Y2_cohort_mix_min=min(a["y2c"]), Y2_cohort_mix_max=max(a["y2c"]),
        Y2_rel_correction_pct_min_plateau=(min(b["y2c"]) / b["y1"] - 1) * 100, Y2_rel_correction_pct_max_plateau=(max(b["y2c"]) / b["y1"] - 1) * 100,
        Y2_plateau_min=min(b["y2c"]), Y2_plateau_max=max(b["y2c"]),
        Y3_plateau_without_s_min=min(b["y3"]), Y3_plateau_without_s_max=max(b["y3"]), Y3_plateau_with_s_min=min(b["y3s"]), Y3_plateau_with_s_max=max(b["y3s"]),
        s=s, s_lo=slo, s_hi=shi, Y1_interval_method=METHOD,
        notes="Y2: pi forced non-decreasing in k (running maximum) so Y2 >= Y1; SVA parent designs excluded from Y2 (unstable ratio) but kept in Y3. Y3 at plateau only. Y2 and Y3 are ranges over pi designs, not intervals."))
    # supplement rows also hold the unconstrained summary
    supp.append(dict(family=fam, depth_base="summary", design="unconstrained_range", source="all designs used for Y2", Y2_unconstrained=np.nan,
                     note=f"cohort_mix Y2 unconstrained {min(a['y2u']):.3f}-{max(a['y2u']):.3f}; plateau Y2 unconstrained {min(b['y2u']):.3f}-{max(b['y2u']):.3f}; cohort_mix Y3 without s {min(a['y3']):.3f}-{max(a['y3']):.3f}, with s {min(a['y3s']):.3f}-{max(a['y3s']):.3f} (not valid as latent counts)"))
pd.DataFrame(main).round(4).to_csv(os.path.join(OUT5, "yield_final_main.tsv"), sep="\t", index=False)
pd.DataFrame(supp).round(4).to_csv(os.path.join(OUT5, "yield_final_supplement.tsv"), sep="\t", index=False)
print("done")
