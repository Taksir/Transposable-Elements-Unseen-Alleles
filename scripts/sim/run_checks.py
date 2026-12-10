"""Phase-2 simulation checks for theory/detection_theory.tex.

Writes results/phase2/sim_checks.tsv. Every truth in this script is
SIMULATED from a parametric frequency model (unseen_core.powerlaw_grid); no
real data enter except, optionally, as a reminder of scale.

Usage: python3 scripts/sim/run_checks.py [--reps R] [--out PATH] [--only R3,R4] [--procs P]
                                       [--seed-offsets 0,1000]
Each Monte Carlo seed is nominal seed + offset; scenario seeds (fixed depths, allocation classes, R7 latent
variables, the R10 fixed matrix) do not change with the offset. R8-R10 read the observed depth proxies of the
908 phased samples from results/phase1/vienna_sample_depth.tsv (read only). R13 also reads the in_hprc_r2 flag
there (the 40 truth genomes) and uses a step depth curve from the phase4d Alu rate ratios.
Runtime with defaults (1000 reps, offsets 0 and 1000, 2 processes): see results/phase2/run_checks.log.
"""
import argparse
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy import stats, integrate, optimize, special

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unseen_core import (sgt_weights, gt_weights, apply_linear, predicted_count, discovery_spectrum_from_obs,
                         lp_fit, hwe_theta, hwe_p, powerlaw_grid, binom_pmf_matrix)
import models as M

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
KMAX = 1100   # >= largest cohort size used, so spectra are never truncated
ROWS = []

# --------------------------------------------------------------- base scenario (simulated)
SIGMA = 0.5
P_GRID, W_GRID = powerlaw_grid(SIGMA, 96416)   # calibrated so that S(908) ~ 22.8k under d=0.6, g=0.99
TH = hwe_theta(P_GRID)
THS = M.rep(TH, W_GRID)
N0 = 908
M0 = 111      # 908 -> 1019
D0, G0 = 0.6, 0.99
R0 = D0 / G0
PANEL = 44


SEED_OFFSET = 0        # added to every Monte Carlo seed (--seed-offsets); scenario seeds stay fixed
LAST_DRAW = ["none"]   # seed of the most recent mc() call, used as the default draw_id of MC rows


def row(rid, quantity, setting, ttype, theory, sim, se=None, comparator="MC", draw=None):
    theory = float(theory)
    sim = float(sim)
    if se is not None and se > 0:
        z = (sim - theory) / se
    else:
        z = float("nan")
    rel = (sim - theory) / theory if theory != 0 else float("nan")
    if draw is None:
        draw = LAST_DRAW[0] if se is not None else "none"
    ROWS.append(dict(result_id=rid, quantity=quantity, setting=setting, theory_type=ttype,
                     theoretical=theory, sim_mean=sim, mc_se=(se if se is not None else float("nan")),
                     z=z, rel_err=rel, comparator=comparator, seed_set=SEED_OFFSET, draw_id=str(draw)))


def sd(seed):
    """Monte Carlo seed actually used for nominal seed `seed`."""
    return seed + SEED_OFFSET


def mc(fn, reps, seed):
    rng = np.random.default_rng(sd(seed))
    LAST_DRAW[0] = str(sd(seed))
    vals = np.array([fn(rng) for _ in range(reps)], float)
    return vals.mean(0), vals.std(0, ddof=1) / math.sqrt(reps), vals


def var_se(v):
    """Sample variance of v and its large-sample standard error sqrt((m4 - s^4)/R)."""
    v = np.asarray(v, float)
    R = len(v)
    s2 = v.var(ddof=1)
    m4 = np.mean((v - v.mean()) ** 4)
    return s2, math.sqrt(max(m4 - s2 ** 2, 0.0) / R)


def exp_gt_binom(q, w, n, t):
    """Exact E[unsmoothed GT] for Bin(n, q) spectra: sum_k -(-t)^k pmf = (1-q)^n - (1-(1+t)q)^n."""
    return float(np.sum(w * ((1 - q) ** n - (1 - (1 + t) * q) ** n)))


def exp_linear(espec, n, t):
    h = sgt_weights(n, t, len(espec) - 1)
    return apply_linear(espec, h)


# =============================================================== R1 homogeneous thinning
def check_R1(reps):
    n, m, phi = N0, M0, 0.6
    for t in [M0 / N0, 1.0, 3.0]:
        espec = M.exp_spectrum_binom(TH * phi, W_GRID, n, KMAX)
        theo = exp_linear(espec, n, t)
        fa = lambda rng: sgt(M.spectrum(M.sample_onestage(rng, THS, n, phi), KMAX), n, t)
        fb = lambda rng: sgt(M.spectrum(rng.binomial(n, THS * phi), KMAX), n, t)
        ma, sa, va = mc(fa, reps, 11)
        mb, sb, vb = mc(fb, reps, 12)
        row("R1.P1", "E[SGT(t)] carrier-level thinning", f"phi={phi},n={n},t={t:.3f}", "exact", theo, ma, sa)
        row("R1.P1", "E[SGT(t)] direct Bernoulli(theta*phi) minus thinning", f"phi={phi},n={n},t={t:.3f}",
            "exact", 0.0 + ma, mb, math.hypot(sa, sb), "MC vs MC", draw=f"{sd(11)}+{sd(12)}")
        row("R1.P1", "SD[SGT] thinning / SD direct (theory 1)", f"phi={phi},n={n},t={t:.3f}", "exact", 1.0,
            va.std() / vb.std(), 1.0 / math.sqrt(reps), "MC vs MC", draw=f"{sd(11)}+{sd(12)}")
    # LP invariance at t = 1 (fewer reps; LP is slower)
    qgrid = np.geomspace(1e-5, 0.08, 60)
    t = 1.0
    mm = int(round(t * n))

    def lp_pred(spec):
        h = lp_fit(spec, n, qgrid, kfit=60)
        return float(np.sum(h * (1 - qgrid) ** n * (1 - (1 - qgrid) ** mm)))
    la, lsa, _ = mc(lambda rng: lp_pred(M.spectrum(M.sample_onestage(rng, THS, n, phi), KMAX)), max(40, reps // 10), 13)
    lb, lsb, _ = mc(lambda rng: lp_pred(M.spectrum(rng.binomial(n, THS * phi), KMAX)), max(40, reps // 10), 14)
    row("R1.P1", "E[LP prediction] direct vs thinning (difference 0)", f"phi={phi},n={n},t=1", "exact", la, lb,
        math.hypot(lsa, lsb), "MC vs MC", draw=f"{sd(13)}+{sd(14)}")
    # true-count target and follow-up phi
    eu_true = float(np.sum(W_GRID * (1 - TH) ** n * (1 - (1 - TH) ** m)))
    eu_obs = float(np.sum(W_GRID * (1 - TH * phi) ** n * (1 - (1 - TH * phi) ** m)))

    def f_true(rng):
        a = rng.binomial(n, THS)
        b = rng.binomial(m, THS)
        return np.sum((a == 0) & (b > 0))
    mt, st, _ = mc(f_true, reps, 15)
    row("R1.P2", "E U_true(m)", f"n={n},m={m}", "exact", eu_true, mt, st)
    row("R1.P2", "E U_obs(m) / E U_true(m)", f"phi={phi},n={n},m={m}", "exact", eu_obs / eu_true, eu_obs / eu_true, None,
        "definition")
    phi2 = 0.8
    eu_f = float(np.sum(W_GRID * (1 - TH * phi) ** n * (1 - (1 - TH * phi2) ** m)))

    def f_follow(rng):
        a = M.sample_onestage(rng, THS, n, phi)
        b = M.sample_onestage(rng, THS, m, phi2)
        return np.sum((a == 0) & (b > 0))
    mf, sf, _ = mc(f_follow, reps, 16)
    row("R1.P2", "E U_obs(m) with follow-up phi'", f"phi={phi},phi'={phi2},n={n},m={m}", "exact", eu_f, mf, sf)
    # rescaling corrections (Prop. 3): missed-in-cohort and true new
    for ph in [0.6, 0.8]:
        q = TH * ph
        t1 = 1 / ph - 1
        t2 = (n + m) / (n * ph) - 1
        miss = float(np.sum(W_GRID * ((1 - TH * ph) ** n - (1 - TH) ** n)))
        est_miss = exp_gt_binom(q, W_GRID, n, t1)
        row("R1.P3", "E GT(t1) vs missed-in-cohort M(n)", f"phi={ph},n={n},t1={t1:.3f}", "exact(binomial identity)",
            miss, est_miss, None, "exact-numeric")
        eut = float(np.sum(W_GRID * (1 - TH) ** n * (1 - (1 - TH) ** m)))
        est = exp_gt_binom(q, W_GRID, n, t2) - est_miss
        row("R1.P3", "E[GT(t2)-GT(t1)] vs E U_true(m)", f"phi={ph},n={n},m={m}", "approx(Poisson-exact)", eut, est, None,
            "exact-numeric")

        def f_resc(rng, ph=ph, t1=t1, t2=t2):
            sp = M.spectrum(M.sample_onestage(rng, THS, n, ph), KMAX)
            h1 = gt_weights(t1, KMAX)
            h2 = gt_weights(t2, KMAX)
            return apply_linear(sp, h2) - apply_linear(sp, h1)
        mr, sr, _ = mc(f_resc, reps, 17)
        row("R1.P3", "E[GT(t2)-GT(t1)] MC vs exact binomial expectation", f"phi={ph},n={n},m={m}", "exact", est, mr, sr)


def sgt(spec, n, t):
    return apply_linear(spec, sgt_weights(n, t, len(spec) - 1))


# =============================================================== R2 heterogeneous detection
def h_hap(x, x0=18.8):
    return 1 - np.exp(-x / x0)


SDLOG = math.log(20 / 12) / 1.349


def lognormal_mean(fun, median):
    """E fun(X), log X ~ N(log median, SDLOG^2), by quadrature."""
    f = lambda zz: fun(np.exp(math.log(median) + SDLOG * zz)) * stats.norm.pdf(zz)
    return float(integrate.quad(f, -12, 12, limit=200)[0])


def check_R2(reps):
    n = N0
    a, b = 0.55, 0.80
    p = P_GRID
    psi = 2 * p * (1 - p) * a + p * p * b
    espec = M.exp_spectrum_binom(psi, W_GRID, n, KMAX)

    def f(rng):
        K, _ = M.sample_genotype_dep(rng, THS, n, a, b)
        sp = M.spectrum(K, KMAX)
        return [sp[1], sp[2], sp[5], sp[20], sp[1:].sum()]
    mu, se, _ = mc(f, reps, 21)
    for i, k in enumerate([1, 2, 5, 20]):
        row("R2.P4", f"E Phi_{k} genotype-dependent detection", f"a={a},b={b},n={n}", "exact", espec[k], mu[i], se[i])
    row("R2.P4", "E S_obs genotype-dependent detection", f"a={a},b={b},n={n}", "exact", espec[1:].sum(), mu[4], se[4])
    # true-count correction using het rate a versus carrier-averaged rate
    m = M0
    phi_avg = float(np.sum(W_GRID * psi) / np.sum(W_GRID * TH))
    eut = float(np.sum(W_GRID * (1 - TH) ** n * (1 - (1 - TH) ** m)))
    miss = float(np.sum(W_GRID * ((1 - psi) ** n - (1 - TH) ** n)))
    for lab, ph in [("het rate a", a), ("carrier-averaged rate", phi_avg)]:
        t1 = 1 / ph - 1
        t2 = (n + m) / (n * ph) - 1
        e1 = exp_gt_binom(psi, W_GRID, n, t1)
        e2 = exp_gt_binom(psi, W_GRID, n, t2) - e1
        tt = "approx" if lab == "het rate a" else "bias"
        row("R2.C1", f"rescaled GT missed-in-cohort using {lab}", f"a={a},b={b},phi_used={ph:.3f}", tt, miss, e1,
            None, "exact-numeric")
        row("R2.C1", f"rescaled GT true new (m={m}) using {lab}", f"a={a},b={b},phi_used={ph:.3f}", tt, eut, e2,
            None, "exact-numeric")
    # fixed depths: Poisson-binomial (individual-level simulation)
    n2 = 300
    rng0 = np.random.default_rng(22)
    depth = np.exp(rng0.normal(math.log(15), math.log(20 / 12) / 1.349, n2))
    depth[:3] = 1.0
    phis = h_hap(depth)
    pg, wg = powerlaw_grid(SIGMA, 30000)
    thg = hwe_theta(pg)
    kmax = 60
    pb = M.poisson_binomial_pmf(thg[:, None] * phis[None, :], kmax)
    e_pb = (wg[:, None] * pb).sum(0)
    e_bin = M.exp_spectrum_binom(thg * phis.mean(), wg, n2, kmax)
    ths2 = M.rep(thg, wg)

    def f_fixed(rng):
        K = np.zeros(len(ths2), np.int64)
        for i in range(n2):
            K += rng.random(len(ths2)) < ths2 * phis[i]
        sp = M.spectrum(K, kmax)
        return [sp[1], sp[2], sp[5], sp[1:].sum()]
    mu, se, _ = mc(f_fixed, max(100, reps // 4), 23)
    for i, k in enumerate([1, 2, 5]):
        row("R2.P5", f"E Phi_{k} fixed heterogeneous depths (Poisson-binomial)", f"n={n2},mean phi={phis.mean():.3f}",
            "exact", e_pb[k], mu[i], se[i])
        row("R2.P5", f"Poisson-binomial vs Binomial(n, theta*mean phi): Phi_{k}", f"n={n2}", "approx(2nd order)",
            e_bin[k], e_pb[k], None, "exact-numeric")
    row("R2.P5", "E S_obs fixed depths", f"n={n2}", "exact", e_pb[1:].sum(), mu[3], se[3])
    # random depths redrawn each replicate: binomial with E phi exactly
    ephi = lognormal_mean(lambda x: h_hap(x), 15.0)
    e_rand = M.exp_spectrum_binom(thg * ephi, wg, n2, kmax)

    def f_rand(rng):
        dep = np.exp(rng.normal(math.log(15), math.log(20 / 12) / 1.349, n2))
        ph = h_hap(dep)
        K = np.zeros(len(ths2), np.int64)
        for i in range(n2):
            K += rng.random(len(ths2)) < ths2 * ph[i]
        sp = M.spectrum(K, kmax)
        return [sp[1], sp[5], float(np.sum(K > 0))]  # S counts all K >= 1 (spectrum drops K > kmax)
    mu, se, vr = mc(f_rand, max(100, reps // 4), 24)
    row("R2.P5", "E Phi_1 i.i.d. random depths = Binomial(n, theta E phi)", f"n={n2},E phi={ephi:.4f}", "exact", e_rand[1],
        mu[0], se[0])
    row("R2.P5", "E Phi_5 i.i.d. random depths = Binomial(n, theta E phi)", f"n={n2},E phi={ephi:.4f}", "exact", e_rand[5],
        mu[1], se[1])
    # P5(b) variance claim: Var S_obs under i.i.d. random depths (exact double sum over the grid)
    ephi2 = lognormal_mean(lambda x: h_hap(x) ** 2, 15.0)
    p0 = (1 - thg * ephi) ** n2
    var_ind = float(np.sum(wg * p0 * (1 - p0)))
    tj, tl = thg[:, None], thg[None, :]
    joint = (1 - (tj + tl) * ephi + tj * tl * ephi2) ** n2
    cov = joint - p0[:, None] * p0[None, :]
    ww = np.outer(wg, wg).astype(float) - np.diag(wg.astype(float))
    var_rand = var_ind + float(np.sum(ww * cov))
    v_mc, v_se = var_se(vr[:, 2])
    row("R2.P5b", "Var S_obs i.i.d. random depths: exact (with between-site covariance) vs MC",
        f"n={n2},E phi={ephi:.4f},E phi^2={ephi2:.4f}", "exact", var_rand, v_mc, v_se)
    row("R2.P5b", "Var S_obs: independent-sites (homogeneous-model) formula vs MC under random depths",
        f"n={n2}", "bias", var_ind, v_mc, v_se)

    def f_hom(rng):
        K = rng.binomial(n2, ths2 * ephi)
        return [np.sum(K > 0)]
    _, _, vh = mc(f_hom, 4 * reps, 25)  # cheap; more replicates for the variance check
    vh_mc, vh_se = var_se(vh[:, 0])
    row("R2.P5b", "Var S_obs homogeneous model Binomial(n, theta E phi): formula vs MC", f"n={n2}", "exact", var_ind,
        vh_mc, vh_se)
    # follow-up with a different depth distribution (genotype-dependent haplotype model)
    def ab(med):
        return (lognormal_mean(lambda x: h_hap(x), med), lognormal_mean(lambda x: 1 - (1 - h_hap(x)) ** 2, med))
    a1, b1 = ab(15.0)
    a2, b2 = ab(30.0)
    psi1 = 2 * p * (1 - p) * a1 + p * p * b1
    psi2 = 2 * p * (1 - p) * a2 + p * p * b2
    eu = float(np.sum(W_GRID * (1 - psi1) ** n * (1 - (1 - psi2) ** m)))

    def f_fu(rng):
        K1, _ = M.sample_genotype_dep(rng, THS, n, a1, b1)
        K2, _ = M.sample_genotype_dep(rng, THS, m, a2, b2)
        return np.sum((K1 == 0) & (K2 > 0))
    mu, se, _ = mc(f_fu, reps, 26)
    row("R2.P6", "E new detected, follow-up at other depth", f"a={a1:.3f}->{a2:.3f},b={b1:.3f}->{b2:.3f}", "exact", eu,
        mu, se)
    est = exp_gt_binom(psi1, W_GRID, n, m * a2 / (a1 * n))
    row("R2.P6", "GT with effective m' = m a'/a vs exact", f"a={a1:.3f}->{a2:.3f},n={n},m={m}", "approx(rare)", eu, est,
        None, "exact-numeric")


# =============================================================== R3 two-stage
def check_R3(reps):
    n, m, d, g = N0, M0, D0, G0
    r = d / g
    e_nest = M.exp_spectrum_nested(TH, W_GRID, n, d, g, KMAX)

    def f_nest(rng):
        KG, KD, _ = M.sample_nested(rng, THS, n, d, g)
        sp = M.spectrum(np.where(KD > 0, KG, KMAX + 5), KMAX)
        return [sp[1], sp[2], sp[5], (KD > 0).sum()]
    mu, se, _ = mc(f_nest, reps, 31)
    for i, k in enumerate([1, 2, 5]):
        row("R3.P7", f"E Phi^obs_{k} nested two-stage", f"d={d},g={g},n={n}", "exact", e_nest[k], mu[i], se[i])
    row("R3.P8", "E catalogue size", f"d={d},n={n}", "exact", M.exp_catalogue(TH, W_GRID, n, d), mu[3], se[3])
    e_ind = M.exp_spectrum_indep(TH, W_GRID, n, d, g, 10)

    def f_ind(rng):
        KG, KD = M.sample_indep(rng, THS, n, d, g)
        sp = M.spectrum(np.where(KD > 0, KG, KMAX + 5), KMAX)
        return [sp[0], sp[1], sp[2]]
    mu, se, _ = mc(f_ind, reps, 32)
    for i, k in enumerate([0, 1, 2]):
        row("R3.P7", f"E Phi^obs_{k} independent two-stage", f"d={d},g={g},n={n}", "exact", e_ind[k], mu[i], se[i])
    # panel
    e_pan = M.exp_spectrum_nested(TH, W_GRID, n, d, g, KMAX, P=PANEL)

    def f_pan(rng):
        KG, KD, _ = M.sample_nested(rng, THS, n, d, g)
        pan = rng.binomial(PANEL, THS) > 0
        cat = (KD > 0) | pan
        sp = M.spectrum(np.where(cat, KG, KMAX + 5), KMAX)
        return [sp[0], sp[1], sp[2], cat.sum()]
    mu, se, _ = mc(f_pan, reps, 33)
    for i, k in enumerate([0, 1, 2]):
        row("R3.P7", f"E Phi^obs_{k} nested + panel", f"P={PANEL},d={d},g={g},n={n}", "exact", e_pan[k], mu[i], se[i])
    row("R3.P8", "E catalogue size + panel", f"P={PANEL},d={d},n={n}", "exact", M.exp_catalogue(TH, W_GRID, n, d, PANEL),
        mu[3], se[3])
    # new catalogue sites, rescued, final-count distribution of new sites
    for mm in [m, n]:
        e_new = M.exp_new_catalogue(TH, W_GRID, n, mm, d, PANEL)
        e_res = M.exp_rescued(TH, W_GRID, n, mm, d, PANEL)
        e_fc = M.exp_new_by_final_count(TH, W_GRID, n, mm, d, g, 3, PANEL)

        def f_new(rng, mm=mm):
            KG1, KD1, C1 = M.sample_nested(rng, THS, n, d, g)
            KG2, KD2, _ = M.sample_nested(rng, THS, mm, d, g)
            pan = rng.binomial(PANEL, THS) > 0
            new = (~pan) & (KD1 == 0) & (KD2 > 0)
            tot = KG1 + KG2
            return [new.sum(), (new & (C1 > 0)).sum(), (new & (tot == 1)).sum(), (new & (tot == 2)).sum()]
        mu, se, _ = mc(f_new, reps, 34 + mm)
        row("R3.P8", "E new catalogue sites from m genomes", f"n={n},m={mm},d={d},P={PANEL}", "exact", e_new, mu[0], se[0])
        row("R3.P8", "E rescued among new", f"n={n},m={mm},d={d},P={PANEL}", "exact", e_res, mu[1], se[1])
        row("R3.P8", "E new sites with final observed count 1", f"n={n},m={mm}", "exact", e_fc[1], mu[2], se[2])
        row("R3.P8", "E new sites with final observed count 2", f"n={n},m={mm}", "exact", e_fc[2], mu[3], se[3])
    # spectrum correction (no panel)
    e_disc = M.exp_spectrum_binom(TH * d, W_GRID, n, KMAX)

    def f_corr(rng):
        KG, KD, _ = M.sample_nested(rng, THS, n, d, g)
        sp = M.spectrum(np.where(KD > 0, KG, KMAX + 5), KMAX)
        dh = discovery_spectrum_from_obs(sp, r)
        out = [dh[1], dh[2]]
        for t in [M0 / N0, 1.0, 3.0]:
            out.append(sgt(dh, n, t))
            out.append(sgt(sp, n, t))
        return out
    mu, se, _ = mc(f_corr, reps, 35)
    row("R3.P9", "E Phi^(d)_1 corrected spectrum", f"r={r:.3f},n={n}", "exact", e_disc[1], mu[0], se[0])
    row("R3.P9", "E Phi^(d)_2 corrected spectrum", f"r={r:.3f},n={n}", "exact", e_disc[2], mu[1], se[1])
    for i, t in enumerate([M0 / N0, 1.0, 3.0]):
        mm = int(round(t * n))
        T = M.exp_new_catalogue(TH, W_GRID, n, mm, d)
        e_corr = exp_linear(e_disc, n, t)
        e_naive = exp_linear(e_nest, n, t)
        row("R3.P9", "E SGT on corrected spectrum (MC vs exact)", f"t={t:.3f}", "exact", e_corr, mu[2 + 2 * i], se[2 + 2 * i])
        row("R3.P9", "E SGT on observed spectrum (MC vs exact)", f"t={t:.3f}", "exact", e_naive, mu[3 + 2 * i], se[3 + 2 * i])
        row("R3.P10", "catalogue growth: truth vs corrected SGT expectation", f"t={t:.3f},d={d},g={g}", "approx(SGT bias)",
            T, e_corr, None, "exact-numeric")
        row("R3.P10", "catalogue growth: truth vs naive SGT expectation", f"t={t:.3f},d={d},g={g}", "bias", T, e_naive,
            None, "exact-numeric")
        # Poisson-regime closed forms
        lam = n * TH * g
        Nt = float(np.sum(W_GRID * np.exp(-lam * (1 + t * (1 - r))) * (1 - np.exp(-t * r * lam))))
        Tt = float(np.sum(W_GRID * np.exp(-r * lam) * (1 - np.exp(-t * r * lam))))
        if t <= 1:
            # exact binomial expectation of unsmoothed GT on the nested spectrum
            q = TH * g
            ex = float(np.sum(W_GRID * ((1 - q - t * q * (1 - r)) ** n - (1 - (1 + t) * q) ** n)))
            row("R3.P10", "Poisson closed form N(t) vs exact binomial E GT(obs)", f"t={t:.3f}", "approx(Poisson)", Nt, ex,
                None, "exact-numeric")
            row("R3.P10", "Poisson closed form T(t) vs exact catalogue growth", f"t={t:.3f}", "approx(Poisson)", Tt, T,
                None, "exact-numeric")
    # one-step yield ratio
    lam = n * TH * g
    ratio = float(np.sum(W_GRID * lam * np.exp(-lam)) / np.sum(W_GRID * lam * np.exp(-r * lam)))
    row("R3.C2", "Phi^obs_1 / Phi^(d)_1 vs r^(1-sigma)", f"r={r:.3f},sigma={SIGMA}", "approx(power law)",
        r ** (1 - SIGMA), e_nest[1] / e_disc[1], None, "exact-numeric")
    row("R3.C2", "Poisson-regime ratio on the grid vs r^(1-sigma)", f"r={r:.3f},sigma={SIGMA}", "approx(truncation)",
        r ** (1 - SIGMA), ratio, None, "exact-numeric")
    # non-identifiability (Poisson model, continuous power law with cutoff)
    sig, L, rr = 0.5, 50.0, 0.6
    mu_d = lambda lmb: lmb ** (-1 - sig) * np.exp(-lmb / L)
    nu_d = lambda lmb: lmb ** (-1 - sig) * (np.exp(-lmb / L) - (1 - rr) ** sig * np.exp(-lmb * (1 / L + rr) / (1 - rr)))
    for k in [1, 2, 5, 10]:
        two = integrate.quad(lambda x: stats.poisson.pmf(k, x) * (1 - (1 - rr) ** k) * mu_d(x), 0, np.inf, limit=400)[0]
        one = integrate.quad(lambda x: stats.poisson.pmf(k, x) * nu_d(x), 0, np.inf, limit=400)[0]
        row("R3.P11", f"Phi_{k}: two-stage (mu, r) vs one-stage nu", f"sigma={sig},L={L},r={rr}", "exact", two, one, None,
            "quadrature")
    # MC of the Poisson two-stage model on a fine lambda grid (weighted bins) vs quadrature of nu
    lo, hi = 1e-8, 1000.0
    edges = np.geomspace(lo, hi, 3001)
    lam_g = np.sqrt(edges[1:] * edges[:-1])
    wts = np.array([integrate.quad(mu_d, a_, b_)[0] for a_, b_ in zip(edges[:-1], edges[1:])])
    per = 40
    lams = np.repeat(lam_g, per)
    wsite = np.repeat(wts / per, per)
    nu_k = {k: integrate.quad(lambda u: stats.poisson.pmf(k, np.exp(u)) * nu_d(np.exp(u)) * np.exp(u), -40, 12,
                              limit=800)[0] for k in [1, 2, 5]}   # nu on (0, inf), log scale

    def f_pois(rng):
        KG = rng.poisson(lams)
        KD = rng.binomial(KG, rr)
        obs = KD > 0
        return [np.sum(wsite[obs & (KG == k)]) for k in (1, 2, 5)]
    mu, se, _ = mc(f_pois, reps, 36)
    for i, k in enumerate([1, 2, 5]):
        row("R3.P11", f"MC two-stage Poisson (mu, r) Phi_{k} vs one-stage nu quadrature", f"sigma={sig},r={rr},MC lambda in [1e-8,1e3]",
            "exact(+truncation<3e-4)", nu_k[k], mu[i], se[i])
    # LP on two-stage expected spectrum: converges to naive, not to truth
    qgrid = np.geomspace(1e-5, 0.08, 60)
    t = 1.0
    mm = n
    h = lp_fit(e_nest, n, qgrid, kfit=60)
    lp_naive = float(np.sum(h * (1 - qgrid) ** n * (1 - (1 - qgrid) ** mm)))
    thgrid = qgrid / g
    kk = np.arange(61)
    hc = lp_fit(e_nest, n, qgrid, kfit=60, catalogue_factor=1 - (1 - r) ** kk)
    lp_corr = float(np.sum(hc * (1 - thgrid * d) ** n * (1 - (1 - thgrid * d) ** mm)))
    T = M.exp_new_catalogue(TH, W_GRID, n, mm, d)
    row("R3.P10", "LP (one-stage kernel) on expected obs spectrum vs truth", "t=1", "bias", T, lp_naive, None,
        "exact-numeric")
    row("R3.P10", "LP (one-stage kernel) on expected obs spectrum vs naive GT expectation", "t=1", "approx",
        float(np.sum(W_GRID * ((1 - TH * g - TH * g * (1 - r)) ** n - (1 - 2 * TH * g) ** n))),
        lp_naive, None, "exact-numeric")
    row("R3.P12", "LP with two-stage kernel on expected obs spectrum vs truth", "t=1", "approx", T, lp_corr, None,
        "exact-numeric")


# =============================================================== R4 subsample validation
def check_R4(reps):
    N, d, g = N0, D0, G0
    r = d / g
    target = float(M.exp_spectrum_nested(TH, W_GRID, N, d, g, N, P=PANEL)[1:].sum())
    for n in [100, 250, 500]:
        t = N / n - 1
        none_out = (1 - TH * d) ** (N - n)
        e_sub = M.exp_spectrum_nested(TH, W_GRID, n, d, g, KMAX, P=PANEL, extra_none=none_out)
        e_plain = e_sub[1:].sum() + exp_linear(e_sub, n, t)
        e_emul = M.exp_spectrum_nested(TH, W_GRID, n, d, g, KMAX, P=PANEL)
        e_emul_naive = e_emul[1:].sum() + exp_linear(e_emul, n, t)
        # corrected emulated: panel sites (one-stage g) + nonpanel via discovery spectrum
        wp = W_GRID * (1 - (1 - TH) ** PANEL)
        wn = W_GRID * (1 - TH) ** PANEL
        e_pan_sp = M.exp_spectrum_binom(TH * g, wp, n, KMAX)
        e_np_obs = M.exp_spectrum_nested(TH, wn, n, d, g, KMAX)
        e_np_disc = M.exp_spectrum_binom(TH * d, wn, n, KMAX)
        e_emul_corr = (e_pan_sp[1:].sum() + exp_linear(e_pan_sp, n, t) + e_np_obs[1:].sum()
                       + exp_linear(e_np_disc, n, t))

        def f_sub(rng, n=n, t=t):
            KGs, KDs, _ = M.sample_nested(rng, THS, n, d, g)
            _, KDo, _ = M.sample_nested(rng, THS, N - n, d, g)
            pan = rng.binomial(PANEL, THS) > 0
            cat_full = pan | (KDs > 0) | (KDo > 0)
            cat_emul = pan | (KDs > 0)
            sp_plain = M.spectrum(np.where(cat_full, KGs, KMAX + 5), KMAX)
            sp_emul = M.spectrum(np.where(cat_emul, KGs, KMAX + 5), KMAX)
            sp_pan = M.spectrum(np.where(pan, KGs, KMAX + 5), KMAX)
            sp_npo = M.spectrum(np.where((~pan) & (KDs > 0), KGs, KMAX + 5), KMAX)
            sp_npd = M.spectrum(np.where(~pan, KDs, KMAX + 5), KMAX)
            sp_npd_r = discovery_spectrum_from_obs(sp_npo, r)
            plain = predicted_count(sp_plain, n, t)
            emul = predicted_count(sp_emul, n, t)
            corr = sp_pan[1:].sum() + sgt(sp_pan, n, t) + sp_npo[1:].sum() + sgt(sp_npd, n, t)
            corr_r = sp_pan[1:].sum() + sgt(sp_pan, n, t) + sp_npo[1:].sum() + sgt(sp_npd_r, n, t)
            return [sp_plain[1], sp_plain[2], plain, emul, corr, corr_r]
        mu, se, _ = mc(f_sub, reps, 40 + n)
        st = f"n={n},N={N},t={t:.3f},d={d},g={g},P={PANEL}"
        row("R4.P13", "E Phi^sub_1 (subsample of final matrix)", st, "exact", e_sub[1], mu[0], se[0])
        row("R4.P13", "E Phi^sub_2 (subsample of final matrix)", st, "exact", e_sub[2], mu[1], se[1])
        row("R4.P13", "E plain-design prediction (MC vs exact)", st, "exact", e_plain, mu[2], se[2])
        row("R4.P13", "E emulated naive prediction (MC vs exact)", st, "exact", e_emul_naive, mu[3], se[3])
        row("R4.P13", "E emulated corrected (discovery counts) (MC vs exact)", st, "exact", e_emul_corr, mu[4], se[4])
        row("R4.C3", "target S_obs(N) vs plain-design SGT expectation", st, "approx(SGT bias)", target, e_plain, None,
            "exact-numeric")
        row("R4.C3", "target S_obs(N) vs emulated naive SGT expectation", st, "bias", target, e_emul_naive, None,
            "exact-numeric")
        row("R4.C3", "target S_obs(N) vs emulated corrected SGT expectation", st, "approx(SGT bias)", target, e_emul_corr,
            None, "exact-numeric")
        row("R4.P13", "E emulated r-corrected (genotype spectrum + r) (MC vs exact)", st, "exact", e_emul_corr, mu[5], se[5])
        # same-scale reference: the SGT bias of a one-stage problem with the same t
        e1 = M.exp_spectrum_binom(TH * d, W_GRID, n, KMAX)
        one_t = float(np.sum(W_GRID * (1 - (1 - TH * d) ** N)))
        row("R4.C3", "reference: one-stage(d) SGT expectation vs truth", st, "approx(SGT bias)", one_t,
            e1[1:].sum() + exp_linear(e1, n, t), None, "exact-numeric")
        if t <= 1:
            q = TH * g
            c = (1 - TH) ** PANEL * none_out
            ex = float(np.sum(W_GRID * ((1 - (1 - (1 + t) * q) ** n) - c * ((1 - q * r) ** n - (1 - q - t * q * (1 - r)) ** n))))
            row("R4.C3", "target vs plain-design unsmoothed GT (exact binomial)", st, "approx(Poisson-exact)", target, ex,
                None, "exact-numeric")
    # Poisson model: plain design identity exact
    for n in [100, 250, 500]:
        t = N / n - 1
        lam = n * TH * g
        c = (1 - TH) ** PANEL
        tgt = float(np.sum(W_GRID * ((1 - np.exp(-(1 + t) * lam)) - c * (np.exp(-(1 + t) * r * lam) - np.exp(-(1 + t) * lam)))))
        co = c * np.exp(-t * r * lam)
        plain = float(np.sum(W_GRID * ((1 - np.exp(-(1 + t) * lam)) - co * (np.exp(-r * lam) - np.exp(-r * lam - (1 + t) * (1 - r) * lam)))))
        row("R4.P13", "Poisson model: plain-design GT expectation = target", f"n={n},N={N}", "exact", tgt, plain, None,
            "closed-form")


# =============================================================== R5 genome equivalents
def check_R5(reps):
    n = N0
    for d1, d2 in [(0.6, 0.7), (0.6, 0.8), (0.4, 0.8)]:
        target = float(np.sum(W_GRID * (1 - (1 - TH * d2) ** n)))
        fn = lambda D: float(np.sum(W_GRID * (1 - (1 - TH * d1) ** (n + D)))) - target
        Dl = optimize.brentq(fn, 0, 20 * n)
        row("R5.P14", "aggregate genome equivalent Delta vs n(d2/d1-1)", f"n={n},d1={d1},d2={d2}", "approx(Poisson-exact)",
            n * (d2 / d1 - 1), Dl, None, "exact-numeric")
        Dr = int(round(Dl))
        f = lambda rng: [np.sum(rng.binomial(n, THS * d2) > 0) - np.sum(rng.binomial(n + Dr, THS * d1) > 0)]
        mu, se, _ = mc(f, reps, 50)
        row("R5.P14", "MC catalogue(n,d2) - catalogue(n+Delta,d1)", f"n={n},d1={d1},d2={d2},Delta={Dr}", "exact",
            target - float(np.sum(W_GRID * (1 - (1 - TH * d1) ** (n + Dr)))), mu[0], se[0])
        # rare class and common class
        for lab, sel in [("theta<1/n", TH < 1 / n), ("theta in [0.01,0.05)", (TH >= 0.01) & (TH < 0.05))]:
            tg = float(np.sum(W_GRID[sel] * (1 - (1 - TH[sel] * d2) ** n)))
            fc = lambda D: float(np.sum(W_GRID[sel] * (1 - (1 - TH[sel] * d1) ** (n + D)))) - tg
            Dc = optimize.brentq(fc, 0, 50 * n)
            row("R5.P14", f"class genome equivalent ({lab}) vs n(d2/d1-1)", f"n={n},d1={d1},d2={d2}", "approx",
                n * (d2 / d1 - 1), Dc, None, "exact-numeric")
    # genotype-dependent: caller improves het detection only
    p = P_GRID
    a1, b1, a2 = 0.55, 0.80, 0.65
    psi1 = 2 * p * (1 - p) * a1 + p * p * b1
    psi2 = 2 * p * (1 - p) * a2 + p * p * b1
    target = float(np.sum(W_GRID * (1 - (1 - psi2) ** n)))
    Dl = optimize.brentq(lambda D: float(np.sum(W_GRID * (1 - (1 - psi1) ** (n + D)))) - target, 0, 20 * n)
    avg1 = float(np.sum(W_GRID * psi1) / np.sum(W_GRID * TH))
    avg2 = float(np.sum(W_GRID * psi2) / np.sum(W_GRID * TH))
    row("R5.P14", "genotype-dependent: Delta vs n(a2/a1-1) (het rates)", f"a={a1}->{a2},b={b1}", "approx", n * (a2 / a1 - 1),
        Dl, None, "exact-numeric")
    row("R5.P14", "genotype-dependent: Delta vs n(avg2/avg1-1) (carrier-averaged)", f"a={a1}->{a2},b={b1}", "bias",
        n * (avg2 / avg1 - 1), Dl, None, "exact-numeric")


# =============================================================== R6 design rules
def check_R6(reps):
    n, d, g = N0, D0, G0
    r = d / g
    Y = float(np.sum(W_GRID * TH * d * (1 - TH * d) ** (n - 1)))

    def f(rng):
        KG, KD, _ = M.sample_nested(rng, THS, n, d, g)
        sp = M.spectrum(np.where(KD > 0, KG, KMAX + 5), KMAX)
        dh = discovery_spectrum_from_obs(sp, r)
        return [dh[1] / n, sp[1] / n]
    mu, se, _ = mc(f, reps, 61)
    row("R6.P15", "marginal catalogue yield Y(n-1) vs corrected Phi^(d)_1/n", f"n={n},d={d},g={g}", "exact", Y, mu[0], se[0])
    row("R6.P15", "marginal catalogue yield Y(n-1) vs naive Phi^obs_1/n", f"n={n},d={d},g={g}", "bias", Y, mu[1], se[1])
    C = float(np.sum(W_GRID * TH))
    for f0 in [0.001, 0.01, 0.05]:
        for nn in [908, 3000, 10000]:
            sel = TH >= f0
            Yf = float(np.sum(W_GRID[sel] * TH[sel] * d * (1 - TH[sel] * d) ** nn))
            Cf = float(np.sum(W_GRID[sel] * TH[sel]))
            bnd = d * Cf * (1 - f0 * d) ** nn
            row("R6.P16", "yield of class theta>=f0 (sim) vs bound d C_f0 (1-f0 d)^n", f"f0={f0},n={nn}", "bound(>=)",
                bnd, Yf, None, "exact-numeric")
        # genomes needed before the class yield drops below c = 0.1 per genome: bound vs truth
        cc = 0.1
        sel = TH >= f0
        Cf = float(np.sum(W_GRID[sel] * TH[sel]))
        n_bound = math.log(d * Cf / cc) / (-math.log(1 - f0 * d))
        yf = lambda nn: float(np.sum(W_GRID[sel] * TH[sel] * d * (1 - TH[sel] * d) ** nn)) - cc
        n_true = optimize.brentq(yf, 0, 1e7) if yf(0) > 0 else 0.0
        row("R6.P16", "stopping n from bound vs n where true class yield < 0.1", f"f0={f0},c=0.1", "bound(>=)", n_bound,
            n_true, None, "exact-numeric")
        # same quantity from a two-stage-kernel LP fit to the expected observed spectrum
        if f0 >= 0.001:
            qgrid = np.concatenate([np.geomspace(1e-5, 0.08, 60), np.linspace(0.09, 0.99, 40)])
            kk = np.arange(n + 1)
            e_obs = M.exp_spectrum_nested(TH, W_GRID, n, d, g, n)
            hfit = lp_fit(e_obs, n, qgrid, kfit=n, catalogue_factor=1 - (1 - r) ** kk)
            thf = qgrid / g
            s2 = thf >= f0
            yl = lambda nn: float(np.sum(hfit[s2] * thf[s2] * d * (1 - thf[s2] * d) ** nn)) - cc
            n_lp = optimize.brentq(yl, 0, 1e7) if yl(0) > 0 else 0.0
            row("R6.P16", "stopping n from two-stage LP fit (expected spectrum) vs truth", f"f0={f0},c=0.1",
                "approx(LP)", n_true, n_lp, None, "exact-numeric")
    # two-population allocation (exact expectations, brute force)
    rng0 = np.random.default_rng(62)
    th1 = TH.copy()
    kind = rng0.choice(3, size=len(TH), p=[0.5, 0.3, 0.2])  # per grid point: private1 / private2 / shared
    thp1 = np.where(kind != 1, th1, 0.0)
    thp2 = np.where(kind == 0, 0.0, np.where(kind == 1, th1, th1 * 0.7))
    n1, n2 = 600, 200
    d0 = 0.6
    pre = (1 - thp1 * d0) ** n1 * (1 - thp2 * d0) ** n2
    x0 = 18.8
    dfun = lambda x: 1 - np.exp(-x / x0)
    cfun = lambda x: 10.0 + x  # fixed cost 10 units + 1 unit per x of depth
    xs = np.arange(8, 30.01, 0.5)
    xstar = xs[np.argmax(dfun(xs) / cfun(xs))]
    B = 300 * cfun(15.0)

    def yield_(m1, x1, m2, x2):
        return float(np.sum(W_GRID * pre * (1 - (1 - thp1 * dfun(x1)) ** m1 * (1 - thp2 * dfun(x2)) ** m2)))
    best = (-1, None)
    for x1 in xs:
        for x2 in xs:
            for frac in np.linspace(0, 1, 41):
                m1 = frac * B / cfun(x1)
                m2 = (1 - frac) * B / cfun(x2)
                v = yield_(m1, x1, m2, x2)
                if v > best[0]:
                    best = (v, (m1, x1, m2, x2))
    v, (m1, x1, m2, x2) = best
    row("R6.P17", "brute-force optimal depth pop1 vs argmax d(x)/c(x)", f"B={B},c(x)=10+x", "approx(Poisson-exact)", xstar,
        x1, None, "exact-numeric")
    row("R6.P17", "brute-force optimal depth pop2 vs argmax d(x)/c(x)", f"B={B},c(x)=10+x", "approx(Poisson-exact)", xstar,
        x2, None, "exact-numeric")
    # equal marginal yield per unit cost at the optimum (refine allocation at x*)
    res = optimize.minimize_scalar(lambda fr: -yield_(fr * B / cfun(xstar), xstar, (1 - fr) * B / cfun(xstar), xstar),
                                   bounds=(0, 1), method="bounded", options={"xatol": 1e-10})
    fr = res.x
    m1, m2 = fr * B / cfun(xstar), (1 - fr) * B / cfun(xstar)
    eps = 1e-3
    g1 = (yield_(m1 + eps, xstar, m2, xstar) - yield_(m1 - eps, xstar, m2, xstar)) / (2 * eps)
    g2 = (yield_(m1, xstar, m2 + eps, xstar) - yield_(m1, xstar, m2 - eps, xstar)) / (2 * eps)
    row("R6.P17", "marginal yield ratio pop1/pop2 at optimum (theory 1)", f"x*={xstar}", "exact", 1.0, g1 / g2, None,
        "numeric optimum")
    # population-attributed singletons
    ths1 = M.rep(thp1, W_GRID)
    ths2 = M.rep(thp2, W_GRID)
    Y1 = float(np.sum(W_GRID * thp1 * d0 * (1 - thp1 * d0) ** (n1 - 1) * (1 - thp2 * d0) ** n2))

    def fpa(rng):
        k1 = rng.binomial(n1, ths1 * d0)
        k2 = rng.binomial(n2, ths2 * d0)
        return [np.sum((k1 == 1) & (k2 == 0)) / n1]
    mu, se, _ = mc(fpa, reps, 63)
    row("R6.P17", "population-attributed singletons / n_1 vs Y_1(n_1-1)", f"n1={n1},n2={n2},d={d0}", "exact", Y1, mu[0], se[0])


# =============================================================== R7 capture-recapture
def check_R7(reps):
    rng0 = np.random.default_rng(71)
    U = 20000
    z = rng0.normal(size=U)
    expit = lambda x: 1 / (1 + np.exp(-x))
    for (aA, bA, aB, bB, lab) in [(3.0, 1.0, 0.4, 1.0, "assembly-like A, positive dependence"),
                                  (3.0, -1.0, 0.4, 1.0, "negative dependence"),
                                  (0.4, 1.0, 0.4, 1.0, "two runs of the same technology")]:
        pA = expit(aA + bA * z)
        pB = expit(aB + bB * z)
        if lab.startswith("two runs"):
            pA = pB
        EA, EB = pA.mean(), pB.mean()
        cov = np.mean(pA * pB) - EA * EB
        theo = EB + cov / EA

        def f(rng):
            A = rng.random(U) < pA
            B = rng.random(U) < pB
            return [np.sum(A & B), np.sum(A), np.sum(B)]
        mu, se, vals = mc(f, reps, 72)
        ratio = mu[0] / mu[1]
        se_r = np.std(vals[:, 0] / vals[:, 1], ddof=1) / math.sqrt(reps)
        row("R7.P18", f"E n_AB / E n_A = E pi_B + Cov/E pi_A ({lab})", f"E pi_A={EA:.3f},E pi_B={EB:.3f}", "exact", theo,
            ratio, se_r)
        row("R7.P18", f"naive p_B|A minus true mean E pi_B ({lab})", f"E pi_A={EA:.3f}", "definition", EB, ratio, se_r)
        bound = 0.5 * math.sqrt((1 - EA) / EA)
        row("R7.P18", f"|bias| <= 0.5 sqrt((1-E pi_A)/E pi_A) ({lab})", f"E pi_A={EA:.3f}", "bound(<=)", bound,
            abs(cov / EA), None, "exact-numeric")
        lp = vals[:, 1] * vals[:, 2] / vals[:, 0]
        ch = (vals[:, 1] + 1) * (vals[:, 2] + 1) / (vals[:, 0] + 1) - 1
        row("R7.P18", f"E Lincoln-Petersen N_hat vs U ({lab})", f"U={U}", "bias", U, lp.mean(), lp.std(ddof=1) / math.sqrt(reps))
        row("R7.P18", f"E Chapman N_hat vs U ({lab})", f"U={U}", "bias", U, ch.mean(), ch.std(ddof=1) / math.sqrt(reps))
        # population-level LP limit: U * E pi_A E pi_B / E[pi_A pi_B]
        row("R7.P18", f"LP limit U E pi_A E pi_B / E[pi_A pi_B] ({lab})", f"U={U}", "approx(ratio of expectations)", U * EA * EB / np.mean(pA * pB),
            lp.mean(), lp.std(ddof=1) / math.sqrt(reps))
    # selection on catalogue membership
    N, d, g = N0, D0, G0
    for P in [0, PANEL]:
        num = float(np.sum(W_GRID * N * TH * d))
        den = float(np.sum(W_GRID * N * TH * (1 - (1 - TH) ** P * (1 - d) * (1 - TH * d) ** (N - 1))))

        def f(rng, P=P):
            C = rng.binomial(N, THS)
            KD = rng.binomial(C, d)
            pan = rng.binomial(P, THS) > 0 if P > 0 else np.zeros(len(THS), bool)
            cat = pan | (KD > 0)
            return [KD[cat].sum() / C[cat].sum(), KD[pan].sum() / max(C[pan].sum(), 1)]
        mu, se, _ = mc(f, reps, 73 + P)
        row("R7.P19", "P(D | carrier, catalogued) carrier-pooled", f"N={N},d={d},P={P}", "exact(ratio of expectations)",
            num / den, mu[0], se[0])
        for lab, sel in [("theta<1/N", TH < 1 / N), ("1/N<=theta<10/N", (TH >= 1 / N) & (TH < 10 / N))]:
            nm = float(np.sum(W_GRID[sel] * N * TH[sel] * d))
            dn = float(np.sum(W_GRID[sel] * N * TH[sel] * (1 - (1 - TH[sel]) ** P * (1 - d) * (1 - TH[sel] * d) ** (N - 1))))
            row("R7.P19", f"P(D | carrier, catalogued), class {lab}: inflation over d", f"N={N},d={d},P={P}", "bias",
                d, nm / dn, None, "exact-numeric")
        if P > 0:
            row("R7.P19", "P(D | carrier, panel-seeded site) = d", f"N={N},d={d},P={P}", "exact", d, mu[1], se[1])
        # g-inflation (nested model): P(G | carrier, catalogued) = [g - delta (g-d) Q] / [1 - delta (1-d) Q]
        dl = (1 - TH) ** P
        Q = (1 - TH * d) ** (N - 1)
        gnum = W_GRID * N * TH * (g - dl * (g - d) * Q)
        gden = W_GRID * N * TH * (1 - dl * (1 - d) * Q)
        cls = [("all", np.ones(len(TH), bool), np.ones(len(THS), bool)),
               ("theta<1/N", TH < 1 / N, THS < 1 / N),
               ("1/N<=theta<10/N", (TH >= 1 / N) & (TH < 10 / N), (THS >= 1 / N) & (THS < 10 / N))]

        def fg(rng, P=P):
            C = rng.binomial(N, THS)
            KG = rng.binomial(C, g)
            KD = rng.binomial(KG, d / g)
            pan = rng.binomial(P, THS) > 0 if P > 0 else np.zeros(len(THS), bool)
            cat = pan | (KD > 0)
            return [KG[cat & m].sum() / C[cat & m].sum() for _, _, m in cls]
        mg, sg, _ = mc(fg, reps, 78 + P)
        for ci, (lab, sel, _) in enumerate(cls):
            row("R7.P19g", f"P(G | carrier, catalogued), class {lab} (pooled over carriers)", f"N={N},d={d},g={g},P={P}",
                "exact(ratio of expectations)", gnum[sel].sum() / gden[sel].sum(), mg[ci], sg[ci])
    # r from panel sites (nested): fraction of genotyped carriers with stage-1 call

    def f(rng):
        KG, KD, _ = M.sample_nested(rng, THS, N, d, g)
        pan = rng.binomial(PANEL, THS) > 0
        return [KD[pan].sum() / KG[pan].sum()]
    mu, se, _ = mc(f, reps, 75)
    row("R7.P19", "r_hat = sum K_D / sum K_G over panel sites", f"d={d},g={g}", "exact", d / g, mu[0], se[0])


# =============================================================== carrier-level simulator (R8-R10)
# Depth-dependent per-carrier rates. Saturating forms (stated in the theory note and README):
#   d_het(x) = 0.85 (1 - exp(-x/10)),  d_hom(x) = 0.85 (1 - exp(-2x/10))
#   g_het(x) = 0.99 (1 - exp(-x/3)),   g_hom(x) = 0.99 (1 - exp(-2x/3))
# x is the per-sample depth proxy (median DR+DV) of the 908 phased samples, read from
# results/phase1/vienna_sample_depth.tsv. Nested model: r_i = d_i / g_i.
def d_het(x):
    return 0.85 * (1 - np.exp(-x / 10.0))


def d_hom(x):
    return 0.85 * (1 - np.exp(-2 * x / 10.0))


def g_het(x):
    return 0.99 * (1 - np.exp(-x / 3.0))


def g_hom(x):
    return 0.99 * (1 - np.exp(-2 * x / 3.0))


def load_depths():
    path = os.path.join(ROOT, "results", "phase1", "vienna_sample_depth.tsv")
    xs = []
    with open(path) as fh:
        head = fh.readline().rstrip("\n").split("\t")
        ix, iy = head.index("median_dr_dv"), head.index("in_phased_908")
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if f[iy] == "1":
                xs.append(float(f[ix]))
    return np.array(xs)


P_REP = M.rep(P_GRID, W_GRID)
HOMP = P_REP / (2 - P_REP)          # P(hom | carrier) under HWE
HOMG = P_GRID / (2 - P_GRID)


def draw_carriers(rng, ths, n, cut=0.05):
    """Independent Bernoulli(theta_j) carrier status for n genomes, returned as (site, sample) pairs.
    Rare sites: Poisson(n * -log(1-theta)) uniform hits, deduplicated (exact Bernoulli(theta) per genome).
    Common sites: dense Bernoulli matrix."""
    rare = np.nonzero(ths < cut)[0]
    Mn = rng.poisson(-np.log1p(-ths[rare]) * n)
    site = np.repeat(rare, Mn).astype(np.int64)
    key = np.unique(site * n + rng.integers(0, n, site.size))
    com = np.nonzero(ths >= cut)[0]
    a, b = np.nonzero(rng.random((com.size, n)) < ths[com][:, None])
    return np.concatenate([key // n, com[a]]), np.concatenate([key % n, b])


def sim_cohort(rng, x, nested=True):
    n = len(x)
    s, i = draw_carriers(rng, THS, n)
    hom = rng.random(s.size) < HOMP[s]
    xi = x[i]
    gp = np.where(hom, g_hom(xi), g_het(xi))
    dp = np.where(hom, d_hom(xi), d_het(xi))
    G = rng.random(s.size) < gp
    if nested:
        D = G & (rng.random(s.size) < dp / gp)
    else:
        D = rng.random(s.size) < dp
    return s, i, hom, G, D


def bc(s, mask, w, S):
    return np.bincount(s[mask], weights=(w[mask] if w is not None else None), minlength=S)


def ht_parts(s, mask, rc, S, ts):
    """Per-site P0 = prod(1-r_i), PB_A(1), PB_A(2) and the GT closed forms prod(1-r) - prod(1-(1+t)r)
    over the carriers flagged by mask, with per-carrier rates rc."""
    u = rc / (1 - rc)
    P0 = np.exp(bc(s, mask, np.log1p(-rc), S))
    S1 = bc(s, mask, u, S)
    S2 = bc(s, mask, u * u, S)
    f1 = P0 * S1
    f2 = P0 * (S1 ** 2 - S2) / 2
    gts = []
    for t in ts:
        v = 1 - (1 + t) * rc
        la = bc(s, mask, np.log(np.abs(v)), S)
        neg = np.round(bc(s, mask, (v < 0).astype(float), S)).astype(np.int64)
        gts.append(P0 - np.exp(la) * np.where(neg % 2 == 1, -1.0, 1.0))
    return P0, f1, f2, gts


def one_r_parts(k, r, ts):
    k = k.astype(float)
    pi = 1 - (1 - r) ** k
    f1 = k * r * (1 - r) ** np.maximum(k - 1, 0)
    f2 = k * (k - 1) / 2 * r ** 2 * (1 - r) ** np.maximum(k - 2, 0)
    gts = [(1 - r) ** k - (1 - (1 + t) * r) ** k for t in ts]
    return pi, f1, f2, gts


def gt_obs(K, t, mask):
    """Unsmoothed GT sum_{sites in mask, K>=1} -(-t)^K."""
    Kk = K[mask & (K >= 1)].astype(float)
    return float(np.sum(-((-t) ** Kk)))


def depth_bin_rates(x, s, i, hom, called, disc, use, nb=10):
    """Analyst's r(x, genotype): fraction of called carriers with a discovery call, by depth decile and
    genotype, using carriers at sites flagged by `use` (externally discovered sites)."""
    qs = np.quantile(x, np.linspace(0, 1, nb + 1)[1:-1])
    xb = np.searchsorted(qs, x, side="right")
    b = xb[i] * 2 + hom.astype(int)
    m = called & use[s]
    num = np.bincount(b[m & disc], minlength=2 * nb)
    den = np.bincount(b[m], minlength=2 * nb)
    rb = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    pooled = num.sum() / den.sum()
    rb = np.where(np.isnan(rb), pooled, np.clip(rb, 1e-3, 0.999))
    return rb, xb, pooled


TS = (M0 / N0, 1.0)


def exact_pb_targets(x, ts, mult=None):
    """Exact E Phi^(d)_1, E Phi^(d)_2 and E GT_t on the discovery spectrum (fixed depths x, all sites),
    times optional per-grid multiplier."""
    q = TH[:, None] * ((1 - HOMG)[:, None] * d_het(x)[None, :] + HOMG[:, None] * d_hom(x)[None, :])
    P0 = np.exp(np.log1p(-q).sum(1))
    u = q / (1 - q)
    e1 = P0 * u.sum(1)
    e2 = P0 * (u.sum(1) ** 2 - (u * u).sum(1)) / 2
    w = W_GRID * (mult if mult is not None else 1.0)
    gts = [float(np.sum(w * (P0 - np.prod(1 - (1 + t) * q, axis=1)))) for t in ts]
    return float(np.sum(w * e1)), float(np.sum(w * e2)), gts, q


# =============================================================== R8 Horvitz-Thompson (correct model)
def check_R8(reps):
    x = load_depths()
    n = len(x)
    S = len(THS)
    reps8 = max(100, reps // 3)
    rh, rH = d_het(x) / g_het(x), d_hom(x) / g_hom(x)
    rbar_het = float(d_het(x).sum() / g_het(x).sum())          # het-carrier-weighted one r
    r_med = float(d_het(np.median(x)) / g_het(np.median(x)))  # r at the median depth
    pmin = 0.35
    ext = 1 - (1 - THS) ** PANEL
    E1, E2, EG, q = exact_pb_targets(x, TS)
    mult0 = (1 - TH) ** PANEL
    Ey0 = float(np.sum(W_GRID * mult0 * np.exp(np.log1p(-q).sum(1)) * (q / (1 - q)).sum(1))) / n
    Ynext = float(np.sum(W_GRID * mult0 * np.exp(np.log1p(-q).sum(1)) * q.mean(1)))

    def f(rng):
        s, i, hom, G, D = sim_cohort(rng, x, nested=True)
        KG = np.bincount(s[G], minlength=S)
        KD = np.bincount(s[D], minlength=S)
        E = rng.random(S) < ext
        cat = E | (KD > 0)
        rc = np.where(hom, rH[i], rh[i])
        P0, f1, f2, gts = ht_parts(s, G, rc, S, TS)
        pi = 1 - P0
        has = KG > 0
        w = np.where(E, 1.0, 1.0 / np.where(has, pi, 1.0))
        use = cat & has
        out = []
        fs = [f1, f2] + gts
        for fv in fs:                                            # HT estimates and same-replicate Y_A
            out += [np.sum(fv[use] * w[use]), np.sum(fv)]
        ne = use & ~E
        for fv in (f1, gts[1]):                                  # conditional variance and its estimator
            out += [np.sum(fv[has & ~E] ** 2 * (1 - pi[has & ~E]) / pi[has & ~E]),
                    np.sum(fv[ne] ** 2 * (1 - pi[ne]) / pi[ne] ** 2)]
        # truncated HT and its predicted bias (computed on the same replicate)
        wt = np.where(E, 1.0, 1.0 / np.maximum(np.where(has, pi, 1.0), pmin))
        for fv in (f1, gts[0]):
            lo = has & ~E & (pi < pmin)
            out += [np.sum(fv[use] * wt[use]) - np.sum(fv), -np.sum(fv[lo] * (1 - pi[lo] / pmin))]
        out.append(np.mean(pi[has & (KG == 1) & ~E] < pmin))
        # realised discovery spectrum (P9(a))
        out += [np.sum(KD == 1), np.sum(KD == 2)] + [gt_obs(KD, t, KD >= 0) for t in TS]
        # one-r comparators
        rpan = KD[E].sum() / KG[E].sum()
        out.append(rpan)
        for rr, lab in ((rpan, "pan"), (rbar_het, "het"), (r_med, "med")):
            pi1, g1, g2, g3 = one_r_parts(KG, rr, TS)
            w1 = np.where(E, 1.0, 1.0 / np.where(has, pi1, 1.0))
            out += [np.sum(v[use] * w1[use]) for v in [g1, g2] + g3]
            if lab == "pan":                                      # delta = 1: ignore the external label
                w2 = 1.0 / np.where(has, pi1, 1.0)
                out += [np.sum(v[use] * w2[use]) for v in [g1, g2] + g3]
        # naive
        out += [np.sum(use & (KG == 1)), np.sum(use & (KG == 2))] + [gt_obs(KG, t, cat) for t in TS]
        # HT with r(x, genotype) estimated from externally discovered sites
        rb, xb, _ = depth_bin_rates(x, s, i, hom, G, D, E)
        rce = rb[xb[i] * 2 + hom.astype(int)]
        P0e, f1e, f2e, gtse = ht_parts(s, G, rce, S, TS)
        we = np.where(E, 1.0, 1.0 / np.where(has, 1 - P0e, 1.0))
        out += [np.sum(v[use] * we[use]) for v in [f1e, f2e] + gtse]
        # plug-in marginal yield (sites not externally discovered) with genome bootstrap
        u = np.bincount(i[D & (KD[s] == 1) & ~E[s]], minlength=n).astype(float)
        est = u.mean()
        bm = u[rng.integers(0, n, (200, n))].mean(1)
        lo_, hi_ = np.percentile(bm, [2.5, 97.5])
        out += [est, float(abs(est - Ey0) <= 1.96 * bm.std(ddof=1)), float(lo_ <= Ey0 <= hi_)]
        return out
    mu, se, v = mc(f, reps8, 81)
    st = f"n={n} observed depths,panel={PANEL},nested r_i(x,geno)"
    names = ["Phi^(d)_1", "Phi^(d)_2", f"GT(t={TS[0]:.3f}) on discovery spectrum", "GT(t=1) on discovery spectrum"]
    exact = [E1, E2] + EG
    for k in range(4):
        row("R8.HT", f"E HT estimate of {names[k]} (true r_i, external label)", st, "exact", exact[k], mu[2 * k], se[2 * k])
        row("R8.HT", f"E Y_A = sum_j f(A_j) for {names[k]} (same replicate)", st, "exact", exact[k], mu[2 * k + 1],
            se[2 * k + 1])
    c = 8
    for k, nm in ((0, names[0]), (3, names[3])):
        dif = v[:, 2 * k] - v[:, 2 * k + 1]
        vm, vs = var_se(dif)
        row("R8.HTvar", f"Var(HT - Y_A) MC vs E sum f^2 (1-pi)/pi, {nm}", st, "exact", mu[c], vm, vs, "MC vs MC")
        row("R8.HTvar", f"E variance estimator sum_cat f^2 (1-pi)/pi^2 vs Var(HT - Y_A), {nm}", st, "exact", vm,
            mu[c + 1], math.hypot(se[c + 1], vs), "MC vs MC")
        c += 2
    for nm in (names[0], names[2]):
        row("R8.HTtrunc", f"E (truncated HT - Y_A) vs predicted truncation bias, {nm}", st + f",pi_min={pmin}", "exact",
            mu[c + 1], mu[c], se[c], "MC vs MC")
        row("R8.HTtrunc", f"truncation bias relative to target, {nm}", st + f",pi_min={pmin}", "bias",
            exact[0 if nm == names[0] else 2], exact[0 if nm == names[0] else 2] + mu[c], None, "MC mean")
        c += 2
    row("R8.HTtrunc", "fraction of non-external singleton sites with pi < pi_min", st, "definition", mu[c], mu[c], se[c])
    c += 1
    for k in range(4):
        row("R8.P9a", f"E realised {names[k]} (per-sample discovery calls)", st, "exact", exact[k], mu[c + k], se[c + k])
    c += 4
    row("R8.oneR", "mean r_hat from externally discovered sites (pooled carriers)", st, "definition", rbar_het, mu[c], se[c])
    c += 1
    labs = [("r_hat pooled over external sites, external label used", "bias"),
            ("r_hat pooled over external sites, delta=1 (label ignored)", "bias"),
            (f"het-carrier-weighted r = sum d_het/sum g_het = {rbar_het:.4f}", "approx(Poisson regime)"),
            (f"r at median depth = {r_med:.4f}", "bias")]
    for lab, tt in labs:
        for k in range(4):
            row("R8.oneR", f"one-r estimate of {names[k]}: {lab}", st, tt, exact[k], mu[c + k], se[c + k])
        c += 4
    for k in range(4):
        row("R8.naive", f"naive (observed genotype spectrum) {names[k]}", st, "bias", exact[k], mu[c + k], se[c + k])
    c += 4
    for k in range(4):
        row("R8.HTest", f"HT with r(x,geno) estimated by depth decile from external sites: {names[k]}", st,
            "approx(estimated pi)", exact[k], mu[c + k], se[c + k])
    c += 4
    row("R8.yield", "E plug-in yield Phi^(d,ext=0)_1/n vs exact", st, "exact", Ey0, mu[c], se[c])
    row("R8.yield", "plug-in estimand vs expected yield of one further genome (random depth)", st, "approx(Poisson)",
        Ynext, Ey0, None, "exact-numeric")
    row("R8.yield", "genome-bootstrap coverage, normal interval (nominal 0.95)", st + ",B=200", "approx(bootstrap)", 0.95,
        mu[c + 1], math.sqrt(0.95 * 0.05 / reps8))
    row("R8.yield", "genome-bootstrap coverage, percentile interval (nominal 0.95)", st + ",B=200", "approx(bootstrap)",
        0.95, mu[c + 2], math.sqrt(0.95 * 0.05 / reps8))


# =============================================================== R9 misspecified run
EPS_FP = 2e-5     # false-positive genotype calls per non-carrier genome per catalogued site
NU_FS = 0.3       # false sites discovered per genome (stage-1 false calls)
N_EXT = 119       # 59 related genomes genotyped outside the 908 + 60 discovery-only genomes


def misspecified_world(rng, x):
    """Non-nested D and G given carrier status, depth-dependent rates, external sources (panel and 119 genomes),
    false-positive genotypes and false sites. Returns analyst-visible carrier-level data and truths."""
    n = len(x)
    S = len(THS)
    s, i, hom, G, D = sim_cohort(rng, x, nested=False)
    KD_true = np.bincount(s[D], minlength=S)
    qbar = THS * ((1 - HOMP) * d_het(x).mean() + HOMP * d_hom(x).mean())
    E = (rng.random(S) < 1 - (1 - THS) ** PANEL) | (rng.binomial(N_EXT, qbar) > 0)
    cat_true = E | (KD_true > 0)
    F = rng.poisson(NU_FS * n)
    fs_samp = rng.integers(0, n, F)
    fs_called = rng.random(F) < 0.5
    Stot = S + F
    catm = np.concatenate([cat_true, np.ones(F, bool)])
    Eall = np.concatenate([E, np.zeros(F, bool)])
    nfp = rng.poisson(n * EPS_FP, Stot) * catm
    fp_site = np.repeat(np.arange(Stot), nfp)
    fp_samp = rng.integers(0, n, fp_site.size)
    # analyst-visible records: one per (site, sample) with a genotype call or a discovery call
    rs = np.concatenate([s, np.arange(S, Stot), fp_site])
    ri = np.concatenate([i, fs_samp, fp_samp])
    rhom = np.concatenate([hom, np.zeros(F, bool), np.zeros(fp_site.size, bool)])
    rG = np.concatenate([G, fs_called, np.ones(fp_site.size, bool)])
    rD = np.concatenate([D, np.ones(F, bool), np.zeros(fp_site.size, bool)])
    keep = catm[rs] & (rG | rD)
    rs, ri, rhom, rG, rD = rs[keep], ri[keep], rhom[keep], rG[keep], rD[keep]
    return dict(S=S, Stot=Stot, s=rs, i=ri, hom=rhom, G=rG, D=rD, cat=catm, E=Eall, qbar=qbar,
                KD_true=KD_true, cat_true=cat_true, Etrue=E, F=F, nfp=int(nfp.sum()))


def check_R9(reps):
    x = load_depths()
    n = len(x)
    reps9 = max(100, reps // 5)
    ms = (M0, N0)

    def f(rng):
        w = misspecified_world(rng, x)
        S, Stot, s, i, hom, G, D, cat, E = (w[k] for k in ("S", "Stot", "s", "i", "hom", "G", "D", "cat", "E"))
        KG = np.bincount(s[G], minlength=Stot)
        KD = np.bincount(s[D], minlength=Stot)
        has = cat & (KG > 0)
        # truths (true sites only)
        KDt, Et = w["KD_true"], w["Etrue"]
        out = [np.sum(KDt == 1)]
        und = ~Et & (KDt == 0)
        out += [np.sum((1 - (1 - w["qbar"][und]) ** m)) for m in ms]
        # naive
        out += [np.sum(cat & (KG == 1))] + [gt_obs(KG, m / n, cat) for m in ms]
        # nested one-r P9(b), delta = 1, r_hat pooled over externally discovered sites
        rpan = (G & D & E[s]).sum() / (G & E[s]).sum()
        pi1, g1, _, g3 = one_r_parts(KG, rpan, [m / n for m in ms])
        w1 = 1.0 / np.where(has, pi1, 1.0)
        out += [rpan, np.sum(g1[has] * w1[has])] + [np.sum(v[has] * w1[has]) for v in g3]
        # HT with external label, r(x, geno) by depth decile from external sites
        rb, xb, _ = depth_bin_rates(x, s, i, hom, G, D, E)
        rc = rb[xb[i] * 2 + hom.astype(int)]
        P0, f1, _, gts = ht_parts(s, G, rc, Stot, [m / n for m in ms])
        wh = np.where(E, 1.0, 1.0 / np.where(has, 1 - P0, 1.0))
        ne = has & ~E
        out += [np.sum(f1[has] * wh[has])] + [np.sum(v[ne] * wh[ne]) for v in gts]
        # P9(a): per-sample discovery calls, sites without external discovery
        out += [np.sum(cat & (KD == 1))] + [gt_obs(KD, m / n, cat & ~E) for m in ms]
        # oracle: true sites, no false positives, cohort discovery spectrum restricted to ext = 0
        out += [gt_obs(KDt, m / n, ~Et) for m in ms]
        out += [w["F"], w["nfp"], np.sum(KG[S:] > 0), np.sum(w["cat_true"] & (KG[:S] == 0) & (KDt > 0))]
        return out
    mu, se, v = mc(f, reps9, 91)
    st = (f"n={n},non-nested,ext=panel {PANEL}+{N_EXT} genomes,eps={EPS_FP},false sites/genome={NU_FS}")
    tgt = {"Phi1": (v[:, 0], "Phi^(d)_1 of true sites"), M0: (v[:, 1], f"true new catalogue sites from m={M0}"),
           N0: (v[:, 2], f"true new catalogue sites from m={N0}")}
    est = {"naive": (3, "naive (genotype spectrum, no correction)"),
           "oner": (7, "nested one-r P9(b), delta=1"),
           "ht": (10, "HT, external label, r(x,geno) estimated"),
           "p9a": (13, "P9(a) per-sample discovery calls, ext=0 sites")}
    for key, (c0, lab) in est.items():
        for j, tk in enumerate(["Phi1", M0, N0]):
            tv, tlab = tgt[tk]
            ev = v[:, c0 + j]
            row("R9.mis", f"{lab}: {tlab}", st, "bias", tv.mean(), ev.mean(),
                (ev - tv).std(ddof=1) / math.sqrt(reps9), "MC (same-replicate truth)")
    for j, tk in enumerate([M0, N0]):
        tv, tlab = tgt[tk]
        ev = v[:, 16 + j]
        row("R9.mis", f"oracle GT on true ext=0 discovery spectrum: {tlab}", st, "approx(GT bias)", tv.mean(), ev.mean(),
            (ev - tv).std(ddof=1) / math.sqrt(reps9), "MC (same-replicate truth)")
    row("R9.mis", "mean r_hat (pooled, external sites) vs carrier-averaged d", st, "definition",
        float(np.mean(d_het(x))), mu[6], se[6])
    row("R9.mis", "false sites per replicate", st, "definition", NU_FS * n, mu[18], se[18])
    row("R9.mis", "false-positive genotype calls per replicate (eps x n x catalogue size)", st, "definition", mu[19],
        mu[19], se[19])
    row("R9.mis", "false sites with a genotype call (enter HT with weight about 1)", st, "definition", mu[20], mu[20], se[20])
    row("R9.mis", "true discovered sites with no genotype call (lost to HT and P9(b))", st, "definition", mu[21], mu[21],
        se[21])


# =============================================================== R10 design-based subsample (P13)
def check_R10(reps):
    x = load_depths()
    N = len(x)
    w = misspecified_world(np.random.default_rng(101), x)      # one fixed final matrix (scenario seed)
    s, i, G, cat = w["s"], w["i"], w["G"], w["cat"]
    cs, ci = s[G], i[G]                                        # called genotypes in the final matrix
    Stot = w["Stot"]
    A = np.bincount(cs, minlength=Stot)
    target = float(np.sum(A >= 1))
    A2 = float(np.sum(A == 2))
    av, ac = np.unique(A[A >= 1], return_counts=True)
    st0 = f"N={N},fixed matrix from the misspecified world (R9),sites with A>=1={int(target)}"
    for n in (100, 250, 454, 800):
        t = N / n - 1
        # exact conditional expectation of the unsmoothed GT prediction under fixed-size sampling
        rem = 0.0
        for a_, c_ in zip(av, ac):
            k = np.arange(0, min(a_, n) + 1)
            pmf = stats.hypergeom.pmf(k, N, a_, n)
            rem += c_ * (-np.sum(pmf * (-t) ** k.astype(float)))
        st = st0 + f",n={n},t={t:.3f}"
        row("R10.P13", "fixed-size design: exact remainder E[S_sub + GT] - target", st, "exact-numeric", 0.0, rem, None,
            "hypergeometric")
        if t <= 1:
            row("R10.P13", "fixed-size remainder vs A_2 (N-n)/(n(N-1))", st, "approx(a=2 term)",
                A2 * (N - n) / (n * (N - 1)), rem, None, "exact-numeric")

        def f(rng, n=n, t=t):
            inb = rng.random(N) < n / N
            Kb = np.bincount(cs[inb[ci]], minlength=Stot)
            ins = np.zeros(N, bool)
            ins[rng.choice(N, n, replace=False)] = True
            Kf = np.bincount(cs[ins[ci]], minlength=Stot)
            out = []
            for K in (Kb, Kf):
                sp = M.spectrum(K, KMAX)
                out += [np.sum(K >= 1) + (gt_obs(K, t, K >= 0) if t <= 1 else float("nan")),
                        predicted_count(sp, n, t)]
            return out
        mu, se, _ = mc(f, reps, 102 + n)
        if t <= 1:
            row("R10.P13", "Bernoulli row sampling: E[S_sub + GT] vs target (exact, any catalogue)", st, "exact",
                target, mu[0], se[0])
            row("R10.P13", "fixed-size sampling: E[S_sub + GT] vs target + exact remainder", st, "exact", target + rem,
                mu[2], se[2])
        else:   # for t <= 1 the smoothed and unsmoothed predictions coincide
            row("R10.P13", "Bernoulli row sampling: E[S_sub + SGT] vs target", st, "approx(SGT bias)", target, mu[1],
                se[1])
            row("R10.P13", "fixed-size sampling: E[S_sub + SGT] vs target", st, "approx(SGT bias)", target, mu[3], se[3])


# =============================================================== R11 naive bias when r is close to 1 (remark)
def naive_ratio_powerlaw(r, t, sig):
    """Pure power law, Poisson regime, delta = 1: E naive GT / catalogue growth."""
    return ((1 + t) ** sig - (1 + t - t * r) ** sig) / (r ** sig * ((1 + t) ** sig - 1))


def check_R11(reps):
    n, g = N0, G0
    for sig in (0.3, 0.5, 0.7):
        pg, wg = powerlaw_grid(sig, 100000)
        th = hwe_theta(pg)
        for r in (0.9, 0.95):
            d = r * g
            e_nest = M.exp_spectrum_nested(th, wg, n, d, g, KMAX)
            e_disc = M.exp_spectrum_binom(th * d, wg, n, KMAX)
            for t in (M0 / N0, 1.0, 3.0):
                ratio = exp_linear(e_nest, n, t) / exp_linear(e_disc, n, t)
                row("R11.r09", "naive/corrected (S)GT expectation on the grid vs pure-power-law formula",
                    f"sigma={sig},r={r},t={t:.3f},n={n}", "approx(pure power law)", naive_ratio_powerlaw(r, t, sig),
                    ratio, None, "exact-numeric")


# =============================================================== R12 general ascertainment function pi(k)
KPI = 400   # binomial sums for the targets run to KPI; pi(k) = 1 - O(1e-160) beyond it in every case


def pi_cases():
    """(label, pi(k) for k = 0..KMAX, nested r or None, first k1 with pi(k) = 1 for all k >= k1)."""
    k = np.arange(KMAX + 1)
    nested = 1 - (1 - R0) ** k
    small1 = np.ones(KMAX + 1)
    small1[:4] = [0.0, 0.05, 0.6, 0.9]
    svarp = np.ones(KMAX + 1)
    svarp[:2] = [0.0, 0.0]
    return [("nested r=0.606", nested, R0, None, G0), ("pi(1)=0.05,pi(2)=0.6,pi(3)=0.9", small1, None, 4, G0),
            ("SVarp-like pi(1)=0", svarp, None, 2, G0),
            ("pi(1)=0.05,pi(2)=0.6,pi(3)=0.9", small1, None, 4, 0.9)]   # g = 0.9: identification check only


def pi_weights(pi, t, r=None, k1=None, lmax=KMAX):
    """Weights h_l = a_l(t)/pi(l) of the corrected growth estimator sum_l h_l Phi^obs_l, where
    a_l(t) = sum_{k=1}^{l} pi(k) C(l,k) (1+t)^k (-t)^(l-k) - pi(l).
    Nested pi = 1-(1-r)^k: a_l = (1-r)^l - (1-(1+t)r)^l (closed form).
    Otherwise pi(k) = 1 for k >= k1 and a_l = 1 - (-t)^l - pi(l) - sum_{k<k1} (1-pi(k)) C(l,k) (1+t)^k (-t)^(l-k),
    which avoids cancellation. Useful only for t < 1 (a_l grows like l^(k1-1) at t = 1)."""
    l = np.arange(lmax + 1).astype(float)
    if r is not None:
        a = (1 - r) ** l - (1 - (1 + t) * r) ** l
    else:
        a = 1 - (-t) ** l - pi[:lmax + 1]
        for k in range(1, k1):
            lc = special.gammaln(l + 1) - special.gammaln(k + 1) - special.gammaln(np.maximum(l - k, 0) + 1)
            term = np.where(l >= k, np.exp(lc + k * math.log1p(t)) * (-t) ** np.maximum(l - k, 0), 0.0)
            a -= (1 - pi[k]) * term
    a[0] = 0.0
    p = pi[:lmax + 1]
    return np.where(p > 0, a / np.where(p > 0, p, 1.0), 0.0)


def exp_catalogue(pi, psi, w, n):
    """E catalogue size sum_j sum_k pi(k) Bin(n, psi_j)(k) (pi(0) = 0), with pi(k) = pi(KPI) beyond KPI."""
    k = np.arange(1, KPI + 1)
    pm = stats.binom.pmf(k[:, None], n, psi[None, :])
    tail = 1 - (1 - psi) ** n - pm.sum(0)
    return float(np.sum(w * ((pi[1:KPI + 1, None] * pm).sum(0) + pi[KPI] * tail)))


def pi_hat_truth(K, C, hh, Gt, k1):
    """pi(k), k < k1, and g from genomes with assemblies (no per-sample discovery calls needed).
    N1[k]: truth-genome carriers genotyped as carriers at catalogued sites with K_-i = k;
    N0[k]: truth-genome carriers not genotyped at catalogued sites with K_-i = k; Ntot: all truth carriers.
    E N1[k] = Ntot g v(k) pi(k+1), E N0[k] = Ntot (1-g) v(k) pi(k), sum_k v(k) = 1."""
    N1 = np.bincount(np.maximum(K[C] - 1, 0), weights=Gt[C], minlength=KMAX + 1)[:KMAX + 1]
    N0 = np.bincount(K[C], weights=(hh - Gt)[C], minlength=KMAX + 1)[:KMAX + 1]
    Ntot = float(hh.sum())
    gh = N1[k1:].sum() / (N1[k1:].sum() + N0[k1:].sum())
    pih = np.ones(KMAX + 1)
    pih[0] = 0.0
    for k in range(k1 - 1, 1, -1):            # ratio identity pi(k)/pi(k+1) = g N0[k] / ((1-g) N1[k])
        pih[k] = pih[k + 1] * gh * N0[k] / ((1 - gh) * N1[k]) if N1[k] > 0 else np.nan
    v = np.array([N1[k] / (gh * Ntot * pih[k + 1]) for k in range(1, k1)])
    v0 = 1 - v.sum() - N1[k1:].sum() / (gh * Ntot)
    pih[1] = N1[0] / (gh * Ntot * v0)        # singleton entry from the carried-but-not-catalogued remainder
    return gh, pih


def check_R12(reps):
    n = N0
    ts = (M0 / N0, 0.5)
    T = 40   # cohort genomes with phased assemblies (40 of the 908 are in HPRC release 2)
    kk = np.arange(KMAX + 1)
    for ci, (lab, pi, r, k1, g) in enumerate(pi_cases()):
        psi = TH * g
        e_lat = M.exp_spectrum_binom(psi, W_GRID, n, KMAX)
        base = exp_catalogue(pi, psi, W_GRID, n)
        targ = [exp_catalogue(pi, psi, W_GRID, int(round(n * (1 + t)))) - base for t in ts]
        Y = exp_catalogue(pi, psi, W_GRID, n + 1) - base
        H = [pi_weights(pi, t, r, k1) for t in ts]
        dpi = np.concatenate([[0.0], np.diff(pi)])
        hy = np.where(pi > 0, kk * dpi / np.where(pi > 0, pi, 1.0), 0.0) / n
        hn = [np.where(kk >= 1, -((-t) ** kk), 0.0) for t in ts]
        e_obs = pi * e_lat
        e_obs[0] = 0.0
        e_corr = [float(np.sum(H[q] * e_obs)) for q in range(len(ts))]
        e_naive = [float(np.sum(hn[q] * e_obs)) for q in range(len(ts))]
        e_yield = float(np.sum(hy * e_obs))

        def f(rng, pi=pi, k1=k1, H=H, hy=hy, hn=hn, g=g):
            Kc = rng.binomial(n, THS)
            hh = rng.hypergeometric(T, n - T, Kc)
            Gt = rng.binomial(hh, g)
            K = Gt + rng.binomial(Kc - hh, g)
            C = rng.random(len(K)) < pi[K]
            sp = np.bincount(K[C], minlength=KMAX + 1)[:KMAX + 1].astype(float)
            out = [sp[1], sp[2]] + [float(np.sum(x * sp)) for x in H] + [float(np.sum(x * sp)) for x in hn]
            out += [float(np.sum(hy * sp))]
            if k1 is None:
                return out + [np.nan] * (3 + len(ts))
            gh, pih = pi_hat_truth(K, C, hh, Gt, k1)
            pc = np.clip(pih, 1e-3, 1.0)
            pc[0] = 0.0
            return out + [gh, pih[1], pih[2]] + [float(np.sum(pi_weights(pc, t, None, k1) * sp)) for t in ts]
        mu, se, v = mc(f, max(100, reps // 4), 170 + ci)   # seeds 170-173 are not used by R1-R11
        st = f"n={n},g={g},{lab}"
        row("R12.pi", "E Phi^obs_1 = pi(1) E Phi^lat_1", st, "exact", e_obs[1], mu[0], se[0])
        row("R12.pi", "E Phi^obs_2 = pi(2) E Phi^lat_2", st, "exact", e_obs[2], mu[1], se[1])
        for q, t in enumerate(ts):
            sq = st + f",t={t:.3f}"
            row("R12.pi", "E corrected growth sum_l a_l(t)/pi(l) Phi^obs_l (MC vs exact)", sq, "exact", e_corr[q],
                mu[2 + q], se[2 + q])
            row("R12.pi", "corrected growth expectation vs catalogue growth (pipeline rerun on n+m genomes)", sq,
                "approx(Poisson regime)", targ[q], e_corr[q], None, "exact-numeric")
            row("R12.pi", "naive GT on observed spectrum vs catalogue growth", sq, "bias", targ[q], e_naive[q], None,
                "exact-numeric")
            row("R12.pi", "E naive GT (MC vs exact)", sq, "exact", e_naive[q], mu[4 + q], se[4 + q])
            row("R12.pi", "SD over replicates of corrected growth estimate (true pi)", sq, "definition",
                se[2 + q] * math.sqrt(len(v)), se[2 + q] * math.sqrt(len(v)))
        row("R12.yield", "E yield estimate (1/n) sum_l l[pi(l)-pi(l-1)] Phi^obs_l/pi(l) (MC vs exact)", st, "exact",
            e_yield, mu[6], se[6])
        row("R12.yield", "yield estimate expectation vs catalogue growth from one more genome", st,
            "approx(Poisson regime)", Y, e_yield, None, "exact-numeric")
        row("R12.yield", "naive Phi^obs_1/n vs catalogue growth from one more genome", st, "bias", Y, e_obs[1] / n,
            None, "exact-numeric")
        if k1 is not None:
            sdv = np.nanstd(v, axis=0, ddof=1)
            R_ = np.sum(np.isfinite(v[:, 9]))
            row("R12.id", f"g_hat from {T} truth genomes (bins K_-i >= {k1})", st, "approx(ratio estimator)", g,
                mu[7], se[7])
            row("R12.id", f"pi_hat(1) from {T} truth genomes", st, "approx(ratio estimator)", pi[1],
                np.nanmean(v[:, 8]), sdv[8] / math.sqrt(R_))
            row("R12.id", f"SD of pi_hat(1) over replicates ({T} truth genomes)", st, "definition", sdv[8], sdv[8])
            if k1 > 2:
                row("R12.id", f"pi_hat(2) from {T} truth genomes (ratio identity)", st, "approx(ratio estimator)",
                    pi[2], np.nanmean(v[:, 9]), sdv[9] / math.sqrt(R_))
                row("R12.id", f"SD of pi_hat(2) over replicates ({T} truth genomes)", st, "definition", sdv[9], sdv[9])
            for q, t in enumerate(ts):
                sq = st + f",t={t:.3f}"
                row("R12.id", "growth estimate with pi_hat from truth genomes vs catalogue growth", sq,
                    "approx(estimated pi)", targ[q], np.nanmean(v[:, 10 + q]), sdv[10 + q] / math.sqrt(R_))
                row("R12.id", "SD over replicates of growth estimate with pi_hat", sq, "definition", sdv[10 + q],
                    sdv[10 + q])

# =============================================================== R13 pi(1) from truth genomes with matching error
# Family scales: sigma from the f2..f5 fit of the ONT-only spectrum (results/phase2b/chiu_chao_singletons.tsv,
# rounded); latent cohort singletons chosen so that about 350 (Alu), 85 (L1) and 55 (SVA) truth pairs sit at
# latent cohort singletons (40/908 of Phi_1^lat).
R13_FAM = (("Alu", 0.5, 7950.0), ("L1", 0.65, 1930.0), ("SVA", 0.55, 1250.0))
R13_STEP = ((5.5, 0.27), (9.5, 0.76), (14.5, 0.93))   # phase4d Alu ONT-only k1 rate ratios by depth-proxy bin


def load_depths_truth():
    """Depth proxy of the 908 phased samples and the flag for the 40 with HPRC release 2 assemblies (read only)."""
    path = os.path.join(ROOT, "results", "phase1", "vienna_sample_depth.tsv")
    xs, tr = [], []
    with open(path) as fh:
        head = fh.readline().rstrip("\n").split("\t")
        ix, iy, ih = head.index("median_dr_dv"), head.index("in_phased_908"), head.index("in_hprc_r2")
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if f[iy] == "1":
                xs.append(float(f[ix]))
                tr.append(f[ih] == "1")
    return np.array(xs), np.array(tr)


def r13_curve(x, s=1.0):
    """Share of the plateau discovery rate at depth proxy x (bin steps), weakened by s: 1 - s (1 - f)."""
    f = np.ones_like(x)
    for cut, v in reversed(R13_STEP):
        f = np.where(x < cut, v, f)
    return 1 - s * (1 - f)


def r13_world(sig, phi1):
    p, w = powerlaw_grid(sig, 10 ** 6)
    th = hwe_theta(p)
    e1 = float(np.sum(w * stats.binom.pmf(1, N0, th)))
    p, w = powerlaw_grid(sig, int(round(10 ** 6 * phi1 / e1)))
    return hwe_theta(p), w


def r13_solve(inv_fun, target, rg):
    """Root in r of sum 1/c(r) = target on the grid rg (sum is decreasing in r); clipped to the grid ends."""
    lhs = inv_fun
    if lhs[-1] >= target:
        return rg[-1]
    if lhs[0] <= target:
        return rg[0]
    k = int(np.argmax(lhs <= target))
    a, b = lhs[k - 1], lhs[k]
    return rg[k - 1] + (rg[k] - rg[k - 1]) * (a - target) / (a - b)


def check_R13(reps):
    n = N0
    g = G0
    x, truth = load_depths_truth()
    tix = np.nonzero(truth)[0]
    T = len(tix)
    tpos = -np.ones(n, int)
    tpos[tix] = np.arange(T)
    rg = np.linspace(0.05, 1.0, 381)
    KC = 40
    kk = np.arange(KC + 1)
    Bb = 200
    settings = []
    for fam, sig, phi1 in R13_FAM:
        for pi1 in (0.8, 0.9, 0.95):
            for m in (0.03, 0.2):
                settings.append((fam, sig, phi1, pi1, m, m))
    settings.append(("Alu", 0.5, 7950.0, 0.9, 0.03, 0.06))   # misspecified: rare pairs mismatch twice as often
    worlds = {fam: r13_world(sig, phi1) for fam, sig, phi1 in R13_FAM}
    for si, (fam, sig, phi1, pi1, m, m_rare) in enumerate(settings):
        th, w = worlds[fam]
        ths = M.rep(th, w)
        s_w = 1.0 if pi1 < 0.94 else 0.47           # pi(1) = 0.95: r_inf = 0.98 with a weaker curve
        fx = r13_curve(x, s_w)
        rinf = pi1 / fx.mean() if pi1 < 0.94 else 0.98
        ri = rinf * fx
        pi1_true = float(ri.mean())
        fbar_oth = float(np.delete(fx, tix).mean())
        fbar = float(fx.mean())
        # exact target: E new catalogue sites from one more genome with a depth drawn from the cohort
        lp = np.log1p(-np.outer(th * g, ri)).sum(1)
        EY = float(np.sum(w * th * g * ri.mean() * np.exp(lp)))
        lat1 = float(np.sum(w * stats.binom.pmf(1, n, th * g)))

        def hy(p1):
            pl = 1 - (1 - p1) ** kk
            d = np.concatenate([[0.0], np.diff(pl)])
            return np.where(kk > 0, kk * d / np.where(pl > 0, pl, 1.0), 0.0) / n

        def f(rng):
            s, i = draw_carriers(rng, ths, n)
            S = len(ths)
            G = rng.random(s.size) < g
            D = G & (rng.random(s.size) < ri[i])
            K = np.bincount(s, weights=G, minlength=S).astype(int)
            cat = np.bincount(s, weights=D, minlength=S) > 0
            phi = np.bincount(np.minimum(K[cat], KC + 1), minlength=KC + 2)[:KC + 1].astype(float)
            # per-genome counts c[i, k] of genotyped carriers at catalogued sites with K = k <= KC
            e = G & cat[s] & (K[s] <= KC)
            cmat = np.bincount(i[e] * (KC + 1) + K[s[e]], minlength=n * (KC + 1)).reshape(n, KC + 1).astype(float)
            # truth pairs
            tp = tpos[i] >= 0
            ps, pg, pt = s[tp], G[tp], tpos[i[tp]]
            a = np.bincount(ps, minlength=S)[ps]
            j = K[ps] - pg
            mp = np.where(a <= 2, m_rare, m)
            matched = cat[ps] & (rng.random(ps.size) >= mp)
            sel_m = a >= 5
            sel_g = matched & (j >= 5)
            s1 = a == 1
            u_true = 1 - cat[ps][s1].mean()
            Kc = np.bincount(s, minlength=S)
            n_lat1 = int(np.sum(Kc[ps] == 1))
            fi = fx[tix][pt]
            pm1 = s1 & matched
            A = 1 - (1 - fi[pm1][:, None] * rg[None, :]) * (1 - fbar_oth * rg[None, :]) ** j[pm1][:, None]
            Bm = 1 - (1 - fbar_oth * rg[None, :]) ** j[pm1][:, None]
            tg1 = pt[pm1]

            def est(wt):
                mh = 1 - np.sum(wt[pt][sel_m] * matched[sel_m]) / np.sum(wt[pt][sel_m])
                gh = np.sum(wt[pt][sel_g] * pg[sel_g]) / np.sum(wt[pt][sel_g])
                Ns = np.sum(wt[pt][s1])
                inv = (wt[tg1][:, None] / (gh * A + (1 - gh) * Bm)).sum(0)
                rh = r13_solve(inv, (1 - mh) * Ns, rg)
                obs_unm = 1 - np.sum(wt[pt][s1] * matched[s1]) / Ns
                return mh, gh, rh, (obs_unm - mh) / (1 - mh)
            mh, gh, rh, uh = est(np.ones(T))
            p1h = rh * fbar
            Yh = float(hy(p1h) @ phi)
            Ytrue = float(hy(pi1_true) @ phi)
            # bootstrap: truth genomes for pi_hat, cohort genomes plus site term for the spectrum (as on the data)
            Wt = rng.multinomial(T, np.ones(T) / T, size=Bb).astype(float)
            idx = rng.integers(0, n, size=(Bb, n))
            p1b = np.empty(Bb)
            Yb = np.empty(Bb)
            Yc = np.empty(Bb)
            yk = np.where(kk > 0, 1.0 / np.maximum(kk, 1), 0.0)
            hh = hy(p1h)
            y0 = cmat @ (hh * yk)
            rem0 = float(np.sum(hh ** 2 * phi * (1 - yk)))
            for b in range(Bb):
                p1b[b] = est(Wt[b])[2] * fbar
                h = hy(p1b[b])
                y = cmat @ (h * yk)
                rem = float(np.sum(h ** 2 * phi * (1 - yk)))
                Yb[b] = float(h @ phi) + y[idx[b]].sum() - y.sum() + rng.normal(0.0, math.sqrt(rem))
                Yc[b] = Yh + y0[idx[b]].sum() - y0.sum() + rng.normal(0.0, math.sqrt(rem0))
            lo, hi = np.percentile(p1b, [2.5, 97.5])
            ylo, yhi = np.percentile(Yb, [2.5, 97.5])
            clo, chi = np.percentile(Yc, [2.5, 97.5])
            return [p1h, Yh, Ytrue, phi[1] / n, mh, gh, uh, u_true, float(s1.sum()), float(n_lat1),
                    float(lo <= pi1_true <= hi), float(ylo <= EY <= yhi), float(clo <= EY <= chi), hi - lo, yhi - ylo]
        R = max(100, reps // 5)
        mu, se, v = mc(f, R, 180 + si)
        sdv = v.std(0, ddof=1)
        st = f"{fam},n={n},T={T},pi(1)={pi1},m={m}" + (f",m_rare(a<=2)={m_rare}" if m_rare != m else "") + \
            f",r_inf={rinf:.3f},curve_weight={s_w}"
        row("R13.m", "m_hat: unmatched share of truth pairs with a >= 5 assemblies", st, "approx(u = 0 at a >= 5)", m,
            mu[4], se[4])
        row("R13.m", "g_hat from matched truth pairs with >= 5 other genotyped carriers", st, "approx(ratio)", g,
            mu[5], se[5])
        row("R13.m", "u_hat = (unmatched share - m_hat)/(1 - m_hat), a = 1 pairs, vs true uncatalogued share", st,
            "approx(delta method)", mu[7], mu[6], se[6])
        row("R13.m", "number of a = 1 truth pairs", st, "definition", mu[8], mu[8])
        row("R13.m", "truth pairs at latent cohort singletons", st, "definition", mu[9], mu[9])
        row("R13.pi", "pi_hat(1): HT estimating equation on a = 1 truth pairs (m_hat, g_hat, depth curve)", st,
            "approx(estimating equation)", pi1_true, mu[0], se[0])
        row("R13.pi", "SD of pi_hat(1) over replicates", st, "definition", sdv[0], sdv[0])
        row("R13.pi", "coverage of 95% truth-genome bootstrap interval for pi(1)", st, "nominal", 0.95, mu[10],
            math.sqrt(0.95 * 0.05 / R))
        row("R13.pi", "mean width of that interval", st, "definition", mu[13], mu[13])
        row("R13.yield", "yield with pi_hat vs E yield of one more genome (exact, heterogeneous depth)", st,
            "approx(estimated pi)", EY, mu[1], se[1])
        row("R13.yield", "SD of yield with pi_hat over replicates", st, "definition", sdv[1], sdv[1])
        row("R13.yield", "yield with true pi(1) vs E yield", st, "approx(Poisson regime, nested pi)", EY, mu[2], se[2])
        row("R13.yield", "naive Phi_1/n vs E yield", st, "bias", EY, mu[3], se[3])
        row("R13.yield", "coverage of 95% bootstrap (truth genomes + cohort genomes + site term) for E yield", st,
            "nominal", 0.95, mu[11], math.sqrt(0.95 * 0.05 / R))
        row("R13.yield", "coverage of cohort-only bootstrap with pi_hat held fixed", st, "nominal", 0.95, mu[12],
            math.sqrt(0.95 * 0.05 / R))
        row("R13.yield", "mean width of the full bootstrap interval", st, "definition", mu[14], mu[14])
        row("R13.yield", "E Phi_1 of genotyped latent singletons (scale check)", st, "definition", lat1, lat1)


CHECKS = dict(R1=check_R1, R2=check_R2, R3=check_R3, R4=check_R4, R5=check_R5, R6=check_R6, R7=check_R7, R8=check_R8, R9=check_R9,
              R10=check_R10, R11=check_R11, R12=check_R12, R13=check_R13)


def _run(job):
    global SEED_OFFSET
    name, reps, off = job
    SEED_OFFSET = off
    t0 = time.time()
    del ROWS[:]
    CHECKS[name](reps)
    print(f"{name} (seed offset {off}) done in {time.time() - t0:.1f}s", file=sys.stderr, flush=True)
    return list(ROWS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "phase2", "sim_checks.tsv"))
    ap.add_argument("--only", default="")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--seed-offsets", default="0,1000",
                    help="comma-separated offsets added to every Monte Carlo seed; one full run per offset")
    a = ap.parse_args()
    names = [x for x in (a.only.split(",") if a.only else CHECKS.keys()) if x]
    offs = [int(v) for v in a.seed_offsets.split(",") if v != ""]
    jobs = [(nm, a.reps, o) for o in offs for nm in names]
    # longest jobs first so that the pool finishes evenly
    order = {"R3": 0, "R2": 1, "R4": 2, "R1": 3, "R8": 4, "R10": 5, "R9": 6}
    jobs.sort(key=lambda j: order.get(j[0], 9))
    with Pool(min(a.procs, len(jobs))) as pool:
        parts = pool.map(_run, jobs, chunksize=1)
    rank = {(nm, o): k for k, (nm, o) in enumerate((nm, o) for o in offs for nm in names)}
    parts = [p for _, p in sorted(zip([rank[(j[0], j[2])] for j in jobs], parts), key=lambda z: z[0])]
    rows = [r for p in parts for r in p]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    cols = ["result_id", "quantity", "setting", "theory_type", "theoretical", "sim_mean", "mc_se", "z", "rel_err",
            "comparator", "seed_set", "draw_id"]
    with open(a.out, "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r_ in rows:
            fh.write("\t".join(f"{r_[c]:.6g}" if isinstance(r_[c], float) else str(r_[c]) for c in cols) + "\n")
    print(f"wrote {len(rows)} rows to {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
