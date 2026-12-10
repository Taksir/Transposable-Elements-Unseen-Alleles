#!/usr/bin/env python3
"""Phase 5.3 (leave-one-out yield, by group, by depth, equal-n), 5.5 / item E (final Y1,Y2,Y3 table on loci, flag main),
item F (bootstrap diagnostics), item G (flag rule: yield robust, catalogue size not).  Unit locus, flag main; same-pipeline catalogue yields."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase5_lib import *
rng = np.random.default_rng(SEED)
sa = samples(); sp = sa.super_pop.values; bins = sa.bin.values; plat = (sa.depth.values >= 15)
N = 908
def ci_mean(x, B=2000):
    x = np.asarray(x, float); idx = rng.integers(0, len(x), (B, len(x))); m = x[idx].mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)

def per_genome(M, kmax=9):
    """c[i,k] = # loci with K = k carried by genome i (k=1..kmax)."""
    K = np.asarray(M.sum(1)).ravel().astype(int); c = np.zeros((M.shape[1], kmax + 1))
    for k in range(1, kmax + 1): c[:, k] = np.asarray(M[np.nonzero(K == k)[0]].sum(0)).ravel()
    return K, c

# ---------------------------------------------------------------- 5.3 leave-one-out
rows, rows_grp, rows_bin, rows_gb = [], [], [], []
PER = {}
for fam in FAM:
    for origin in ("all", "ont_only"):
        M = cell(fam, origin); K, c = per_genome(M); phi = np.bincount(K, minlength=N + 1).astype(float)
        u = c[:, 1]; d = c[:, 2]
        phi1_loo = phi[1] - u + d
        pred_phi1 = phi1_loo / (N - 1)
        # GT m=1 on the spectrum of the other 907: sum_i -(-t)^i phi_i(-i), t = 1/907, i = 1..8
        t = 1.0 / (N - 1); gt = np.zeros(N)
        for i in range(1, 9):
            phk = phi[i] - c[:, i] + c[:, i + 1] if i < 9 else phi[i] - c[:, i]
            gt += -((-t) ** i) * phk
        PER[(fam, origin)] = pd.DataFrame(dict(sample=sa["sample"], group=sp, bin=bins, depth=sa.depth, realised=u, pred_phi1=pred_phi1, pred_gt=gt))
        P = PER[(fam, origin)]
        def add(lst, key, sel):
            m, lo, hi = ci_mean(P.realised[sel]);
            lst.append(dict(family=fam, origin=origin, **key, n_genomes=int(sel.sum()), realised_mean=m, realised_lo=lo, realised_hi=hi,
                            predicted_phi1_over_n=P.pred_phi1[sel].mean(), predicted_gt_m1=P.pred_gt[sel].mean()))
        add(rows, dict(stratum="ALL"), np.ones(N, bool))
        for g in GROUPS5: add(rows_grp, dict(group=g), sp == g)
        for b in BINS: add(rows_bin, dict(depth_bin=b), bins == b)
        add(rows_bin, dict(depth_bin="plateau>=15"), plat)
        for g in GROUPS5:
            for b in BINS:
                s = (sp == g) & (bins == b)
                if s.sum() >= 5: add(rows_gb, dict(group=g, depth_bin=b), s)
for name, r in (("loo_yield_overall", rows), ("loo_yield_by_group_cohort", rows_grp), ("loo_yield_by_depth_bin", rows_bin), ("loo_yield_by_group_depth", rows_gb)):
    df = pd.DataFrame(r)
    if name == "loo_yield_by_depth_bin":
        cov = {b: sa.coverage[bins == b].median() for b in BINS}; cov["plateau>=15"] = sa.coverage[plat].median(); df["median_coverage"] = df.depth_bin.map(cov)
    if name == "loo_yield_by_group_cohort": df = df.rename(columns={"realised_mean": "cohort_yield_group_genome"})
    df.to_csv(os.path.join(OUT5, name + ".tsv"), sep="\t", index=False)
pd.concat([v.assign(family=k[0], origin=k[1]) for k, v in PER.items()]).to_csv(os.path.join(OUT5, "loo_per_genome.tsv.gz"), sep="\t", index=False, compression="gzip")

# depth gradient: realised yield ratio vs plateau, Poisson-GLM-free (simple ratio of means)
# ---------------------------------------------------------------- equal-n within-group yield (item D i)
eq = []
for fam in FAM:
    for origin in ("all", "ont_only"):
        for g in GROUPS5:
            M = cell(fam, origin, group=g); n = M.shape[1]; Ac = np.asarray(M.sum(1)).ravel().astype(int)
            point = rarefy_phi1(Ac, n, 150) / 150
            reps = []
            for _ in range(200):
                cols = rng.choice(n, 150, replace=False); reps.append(np.bincount(np.asarray(M[:, cols].sum(1)).ravel().astype(int), minlength=151)[1] / 150)
            ne = int(round(0.7 * n)); kap = np.sqrt(ne / (n - ne)); rb = []
            for _ in range(500):
                cols = rng.choice(n, ne, replace=False); rb.append(np.bincount(np.asarray(M[:, cols].sum(1)).ravel().astype(int), minlength=ne + 1)[1] / ne)
            rb = np.array(rb); bs = point * (1 + kap * (rb / rb.mean() - 1))
            eq.append(dict(family=fam, origin=origin, group=g, n_group=n, within_group_yield_n150=point, subset_lo=np.percentile(reps, 2.5), subset_hi=np.percentile(reps, 97.5),
                           boot_lo=np.percentile(bs, 2.5), boot_hi=np.percentile(bs, 97.5), yield_at_full_group_n=np.bincount(Ac, minlength=n + 1)[1] / n))
pd.DataFrame(eq).to_csv(os.path.join(OUT5, "within_group_yield_n150.tsv"), sep="\t", index=False)

# ---------------------------------------------------------------- item E: final Y1, Y2, Y3 (loci, main) + shortfall check
Y3t = pd.read_csv(os.path.join(ROOT, "results/phase4f/yield_three_numbers.tsv"), sep="\t")
PC = pd.read_csv(os.path.join(ROOT, "results/phase4g/parent_design_pi_a_corrected.tsv"), sep="\t")
SS = pd.read_csv(os.path.join(ROOT, "results/phase4g/site_loss_s_estimates.tsv"), sep="\t"); SS = SS[SS.plateau_ge == 10].set_index("family")
SF = pd.read_csv(os.path.join(ROOT, "results/phase4d/shortfall_ont_only.tsv"), sep="\t")
def yields(cl, p1, p2, p35, s):
    g = 1 - s; p = {0: 0.0, 1: g * min(p1, 1), 2: g * min(p2, 1), 3: g * min(p35, 1), 4: g * min(p35, 1), 5: g * min(p35, 1), 6: g}
    y2 = sum((p[l] - p[l - 1]) / p[l] * cl["ont"][l] for l in range(1, 7)) + cl["pan"][1]
    y3 = cl["ont"][1] / p[1] + cl["pan"][1]
    return y2, y3
out, designs_rows = [], []
for fam in FAM:
    cmix, cpl = {}, {}
    Mo, Mp = cell(fam, "ont_only"), cell(fam, "panel_seeded")
    for tag, Mx in (("ont", Mo), ("pan", Mp)):
        Kx = np.asarray(Mx.sum(1)).ravel().astype(int)
        cm, cp = {}, {}
        for l in range(1, 7):
            v = np.asarray(Mx[np.nonzero(Kx == l)[0]].sum(0)).ravel(); cm[l] = v.mean(); cp[l] = v[plat].mean()
        cmix[tag], cpl[tag] = cm, cp
    # per-genome singleton counts, all origins (flag main, loci); K in all-origin cell equals K of the locus
    Ma = cell(fam, "all"); Ka, ca = per_genome(Ma); u = ca[:, 1]
    # designs
    des = []
    a = Y3t[(Y3t.rule == "off") & (Y3t.family == fam) & (Y3t.design == "assembly")]
    for r in a.itertuples(): des.append(("assembly", r.source, r.pi1, r.pi2, r.pi35, True))
    for av in ("a_both_parents", "a_parent_delly_carrier"):
        for est in ("pi_A", "pi_B"):
            q = PC[(PC.rule == "off") & (PC.parent_set == "all33") & (PC.family == fam) & (PC.a_variant == av)].set_index("k_class")
            des.append(("parent_corrected_a", f"{av}_{est}", q.loc["k1", est], q.loc["k2", est], q.loc["k3-5", est], fam != "SVA"))
    s, slo, shi = SS.loc[fam, ["s", "s_lo", "s_hi"]]
    for base, cl, sel in (("cohort_mix908", cmix, np.ones(N, bool)), ("plateau>=15", cpl, plat)):
        y1 = cl["ont"][1] + cl["pan"][1]; m, lo, hi = ci_mean(u[sel], 4000)
        y2l, y3l, y3sl = [], [], []
        for (dn, src, p1, p2, p35, use2) in des:
            y2, y3 = yields(cl, p1, p2, p35, 0.0); _, y3s = yields(cl, p1, p2, p35, s)
            designs_rows.append(dict(family=fam, depth_base=base, design=dn, source=src, pi1=min(p1, 1), pi2=min(p2, 1), pi35=min(p35, 1), used_for_Y2=use2, Y2=y2 if use2 else np.nan, Y3_without_s=y3, Y3_with_s=y3s))
            if use2: y2l.append(y2)
            y3l.append(y3); y3sl.append(y3s)
        out.append(dict(family=fam, unit="locus", flag_rule="main", depth_base=base, n_genomes=int(sel.sum()), Y1=y1, Y1_check_mean_u_i=m, Y1_lo=lo, Y1_hi=hi,
                        Y2_min=min(y2l), Y2_max=max(y2l), Y3_without_s_min=min(y3l), Y3_without_s_max=max(y3l), Y3_with_s_min=min(y3sl), Y3_with_s_max=max(y3sl), s=s, s_lo=slo, s_hi=shi,
                        c1_ont_only=cl["ont"][1], c1_panel_seeded=cl["pan"][1]))
F = pd.DataFrame(out)
F.to_csv(os.path.join(OUT5, "yield_Y1_Y2_Y3_final.tsv"), sep="\t", index=False)
pd.DataFrame(designs_rows).to_csv(os.path.join(OUT5, "yield_Y2_Y3_by_design.tsv"), sep="\t", index=False)
chk = []
for fam in FAM:
    a = F[(F.family == fam) & (F.depth_base == "cohort_mix908")].iloc[0]; b = F[(F.family == fam) & (F.depth_base == "plateau>=15")].iloc[0]
    sf = SF[(SF.family == fam) & (SF.k_class == "k1")].iloc[0]
    chk.append(dict(family=fam, c1_ont_only_mix=a.c1_ont_only, c1_ont_only_plateau=b.c1_ont_only, ratio_mix_over_plateau=a.c1_ont_only / b.c1_ont_only,
                    ratio_Y1=a.Y1 / b.Y1, phase4d_one_minus_shortfall_GLM=1 - sf.shortfall_share, phase4d_ci=f"{1-sf.shortfall_hi:.3f}-{1-sf.shortfall_lo:.3f}",
                    phase4d_one_minus_unadjusted=1 - sf.unadjusted_shortfall_share))
pd.DataFrame(chk).to_csv(os.path.join(OUT5, "yield_mix_vs_plateau_check.tsv"), sep="\t", index=False)

# ---------------------------------------------------------------- item F: bootstrap diagnostics
diag = []
for fam in FAM:
    M = cell(fam, "all"); K, c = per_genome(M); phi = np.bincount(K, minlength=N + 1).astype(float); u = c[:, 1]; d = c[:, 2]
    th = (phi[1] - u + d) / (N - 1)
    jk = np.sqrt((N - 1) / N * ((th - th.mean()) ** 2).sum())
    stat = lambda ph, n: np.array([ph[1] / n])
    gb = BT.genome_bootstrap(M, stat, B=400, seed=SEED, method="subsample", frac=0.7, n_jobs=1)
    ph_mult = [BT.resample(phi, N, "multinomial", rng)[1] / N for _ in range(2000)]
    ph_pois = [BT.resample(phi, N, "poisson", rng)[1] / N for _ in range(2000)]
    vmr = u.var(ddof=1) / u.mean()
    num = den = 0.0; strata = 0; vm = []
    for g in GROUPS5:
        for b in BINS:
            s = (sp == g) & (bins == b)
            if s.sum() >= 5: num += ((u[s] - u[s].mean()) ** 2).sum(); den += u[s].sum() - 0 * 1; strata += 1
    # pooled within-stratum variance / pooled mean (df-weighted)
    ssw = 0; dfw = 0; mean_w = 0
    for g in GROUPS5:
        for b in BINS:
            s = (sp == g) & (bins == b)
            if s.sum() >= 5: ssw += ((u[s] - u[s].mean()) ** 2).sum(); dfw += s.sum() - 1; mean_w += u[s].sum()
    nn = sum(((sp == g) & (bins == b)).sum() for g in GROUPS5 for b in BINS if ((sp == g) & (bins == b)).sum() >= 5)
    vmr_strat = (ssw / dfw) / (mean_w / nn)
    diag += [dict(family=fam, quantity="yield Phi1/n", value=phi[1] / N),
             dict(family=fam, quantity="SE delete-one-genome jackknife", value=jk),
             dict(family=fam, quantity="SE sub0.7 genome bootstrap (B=400)", value=gb["se"][0]),
             dict(family=fam, quantity="SE spectrum bootstrap, multinomial fixed total", value=np.std(ph_mult, ddof=1)),
             dict(family=fam, quantity="SE spectrum bootstrap, independent Poisson cells", value=np.std(ph_pois, ddof=1)),
             dict(family=fam, quantity="SE resampling u_i (mean of per-genome singletons)", value=u.std(ddof=1) / np.sqrt(N)),
             dict(family=fam, quantity="SE sqrt(Phi1)/n (Poisson)", value=np.sqrt(phi[1]) / N),
             dict(family=fam, quantity="VMR of per-genome singleton counts, all 908", value=vmr),
             dict(family=fam, quantity=f"VMR within group x depth-bin strata (pooled, {strata} strata with >=5 genomes)", value=vmr_strat)]
pd.DataFrame(diag).to_csv(os.path.join(OUT5, "bootstrap_diagnostics.tsv"), sep="\t", index=False)

# ---------------------------------------------------------------- item G: flag rule
T3 = pd.read_csv(os.path.join(ROOT, "results/phase3b/T3_flag_and_unit_sensitivity_ALL_group.tsv"), sep="\t")
T3 = T3[(T3.origin == "all") & (T3.unit == "locus")][["family", "flag_rule", "observed", "Phi1", "yield_GT_m1", "new_t1_GT"]]
T3.to_csv(os.path.join(OUT5, "flag_robustness.tsv"), sep="\t", index=False)
print(F.round(3).to_string()); print(pd.DataFrame(chk).round(3).to_string()); print(pd.DataFrame(diag).round(4).to_string())
