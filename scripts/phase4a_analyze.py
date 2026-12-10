#!/usr/bin/env python3
"""Phase 4a tasks 3-5: discovery share vs k, estimates of r, nesting checks.
Usage: python3 -I phase4a_analyze.py            (needs phase4a_extract.py and phase4a_build_D.py outputs)
Primary configuration: window 200 bp, length ratio >= 0.7 (chosen before looking at results, the middle of the grid);
cohort 908 unrelated samples; autosomal sites; carrier = dosage >= 1 in final unphased VCF (missing = non-carrier).
Writes TSVs to results/phase4a/."""
import os, sys, itertools, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4a_lib import *

PRIM_TAG = "W200_R0.7"
NB_FULL, NB_LIGHT, NB_MULTI = 500, 200, 100
rng = np.random.default_rng(20261210)

sites = pd.read_csv(os.path.join(WORK, "mei_matrix_sites.tsv"), sep="\t")
orig = pd.read_csv(os.path.join(REPO, "results", "phase1b", "mei_site_origin.tsv.gz"), sep="\t")[["id", "origin"]]
sites = sites.merge(orig, on="id", how="left"); assert sites.origin.notna().all() and len(sites) == 31302
universe = load_universe(); uix = {s: i for i, s in enumerate(universe)}
s967 = open(os.path.join(P, "geno967_samples.txt")).read().split()
s908 = pd.read_csv(os.path.join(WORK, "mei_matrix_samples.tsv"), sep="\t")["sample"].tolist()
G967 = np.load(os.path.join(P, "geno967_dosage.npy"))
Gu = np.zeros((len(sites), len(universe)), dtype=np.int8)
for j, s in enumerate(s967): Gu[:, uix[s]] = G967[:, j]
geno_mask = np.zeros(len(universe), bool); geno_mask[[uix[s] for s in s967]] = True
cohorts = {"908": np.array([uix[s] for s in s908]), "967": np.array([uix[s] for s in s967])}
# sanity: the 908 columns of the 967 matrix equal the phase-1 dosage matrix (missing -> 0 there)
import scipy.sparse as sp
_a = sp.load_npz(os.path.join(WORK, "mei_dosage_sites_x_samples.npz")).toarray()
assert (np.clip(Gu[:, cohorts["908"]], 0, None) == _a).all()
del _a
depth = pd.read_csv(os.path.join(REPO, "results", "phase1", "vienna_sample_depth.tsv"), sep="\t").set_index("sample").median_dr_dv
DEPTH_BINS = [("1-5", 0, 5), ("6-10", 5, 10), ("11-20", 10, 20), ("21-30", 20, 30), ("30+", 30, 1e9)]
dep_u = np.array([depth.get(s, np.nan) for s in universe])
aut = sites.autosome.values == 1
fam = sites.family.values; org = sites.origin.values


def variants_for(tag):
    L = {}
    L["sn_strong"] = load_D("sn_strong", "sniffles_unfiltered", tag, universe)
    L["sn_any"] = load_D("sn_any", "sniffles_unfiltered", tag, universe)
    L["sn_dv3"] = load_D("sn_dv3", "sniffles_unfiltered", tag, universe)
    L["sn_strong_graphvcf"] = load_D("sn_strong", "sniffles_graph", tag, universe)
    L["dl_pass"] = load_D("dl_pass", "delly_graph", tag, universe)
    L["sv_gt"] = load_D("sv_gt", "svarp_graph", tag, universe)
    L["joined"] = L["sn_strong"] | L["dl_pass"] | L["sv_gt"]
    L["joined_nodelly"] = L["sn_strong"] | L["sv_gt"]
    L["joined_weak"] = L["sn_any"] | L["dl_pass"] | L["sv_gt"]
    return L


def site_stats(D, cohort):
    cols = cohorts[cohort]
    g = Gu[:, cols]; d = D[:, cols]
    carrier = g >= 1; mc = carrier & d
    st = pd.DataFrame({"k": carrier.sum(1), "m": mc.sum(1), "k_het": (g == 1).sum(1), "k_hom": (g == 2).sum(1),
                       "m_het": (mc & (g == 1)).sum(1), "m_hom": (mc & (g == 2)).sum(1),
                       "calls_in_cohort": d.sum(1), "calls_total": D.sum(1)})
    dp = dep_u[cols]
    for name, lo, hi in DEPTH_BINS:
        mask = (dp > lo) & (dp <= hi) if name != "1-5" else (dp <= 5)
        st["k_d" + name] = carrier[:, mask].sum(1); st["m_d" + name] = mc[:, mask].sum(1)
    return st


def kbin(k):
    k = np.asarray(k)
    lab = np.where(k <= 10, k.astype(str), np.where(k <= 20, "11-20", np.where(k <= 50, "21-50", "51+")))
    return lab
KBINS = [str(i) for i in range(1, 11)] + ["11-20", "21-50", "51+"]
FREQ = [("k=1", 1, 1), ("k=2-5", 2, 5), ("k=6-20", 6, 20), ("k>=21", 21, 10**9)]


def curve_rows(st, variant, cohort, tag, nboot=1000):
    rows = []
    sel0 = aut & (st.k.values >= 1)
    for f in FAMILIES:
        for o in ("ont_only", "panel_seeded"):
            sel = sel0 & (fam == f) & (org == o)
            K = st.k.values[sel]; M = st.m.values[sel]
            ztb = o == "ont_only"
            r_hat = fit_r(*aggregate(K[:, None], M[:, None]), ztb=ztb)[0]
            kb = kbin(K)
            for b in KBINS:
                ii = np.where(kb == b)[0]
                if len(ii) == 0:
                    rows.append((variant, cohort, tag, f, o, b, 0, 0, 0, np.nan, np.nan, np.nan, r_hat, np.nan)); continue
                k_, m_ = K[ii], M[ii]
                obs = m_.sum() / k_.sum()
                bs = []
                for _ in range(nboot):
                    jj = rng.integers(0, len(ii), len(ii))
                    bs.append(m_[jj].sum() / k_[jj].sum())
                lo, hi = np.percentile(bs, [2.5, 97.5])
                mod = (k_ * model_share(k_, r_hat, ztb)).sum() / k_.sum() if not np.isnan(r_hat) else np.nan
                rows.append((variant, cohort, tag, f, o, b, len(ii), int(k_.sum()), int(m_.sum()), obs, lo, hi, r_hat, mod))
    return rows


def r_rows(st, variant, cohort, tag, nb, full=True):
    rows = []
    sel0 = aut & (st.k.values >= 1)
    def add(estimator, o, f, stype, stratum, K, M, n_total, ztb):
        r, lo, hi = fit_with_ci(K, M, ztb, nboot=nb if K.shape[1] == 1 else min(nb, NB_MULTI))
        for g in range(len(r)):
            sub = stratum if len(r) == 1 else stratum[g]
            kk = int(K[:, g].sum()); mm = int(M[:, g].sum())
            n_used = int((M.sum(1) >= 1).sum()) if ztb else n_total
            rows.append((variant, cohort, tag, estimator, o, f, stype, sub, n_total, n_used, kk, mm, r[g], lo[g], hi[g]))
    for o in ("ont_only", "panel_seeded"):
        ztb = o == "ont_only"; est = "zero_truncated_binomial_MLE" if ztb else "binomial_MLE"
        for f in FAMILIES:
            base = sel0 & (fam == f) & (org == o)
            kv = st.k.values; mv = st.m.values
            for sname, lo_, hi_ in [("all", 1, 10**9), ("k<=5", 1, 5)] + FREQ:
                if not full and sname not in ("all", "k<=5"): continue
                s = base & (kv >= lo_) & (kv <= hi_)
                stype = {"all": "all", "k<=5": "rare_k<=5"}.get(sname, "freq_class")
                add(est, o, f, stype, sname, kv[s][:, None], mv[s][:, None], int(s.sum()), ztb)
            if not full: continue
            for sname, lo_, hi_ in [("all", 1, 10**9), ("k<=5", 1, 5)]:
                s = base & (kv >= lo_) & (kv <= hi_)
                add(est, o, f, "genotype_het_hom_" + sname, ["het", "hom"], np.column_stack([st.k_het.values[s], st.k_hom.values[s]]),
                    np.column_stack([st.m_het.values[s], st.m_hom.values[s]]), int(s.sum()), ztb)
                names = [b[0] for b in DEPTH_BINS]
                add(est, o, f, "depth_proxy_" + sname, names, np.column_stack([st["k_d" + n].values[s] for n in names]),
                    np.column_stack([st["m_d" + n].values[s] for n in names]), int(s.sum()), ztb)
    return rows


def nesting_rows(st, D, variant, cohort, tag):
    """P(carrier | call) per family x origin; singleton and outside-cohort checks."""
    cols = cohorts[cohort]
    out_c, out_s, out_o = [], [], []
    g = Gu[:, cols]; d = D[:, cols]
    outside = np.ones(len(universe), bool); outside[cols] = False
    d_out = D[:, outside]
    for f in FAMILIES:
        for o in ("ont_only", "panel_seeded"):
            s = aut & (fam == f) & (org == o)
            cells = int(d[s].sum()); cc = int((d[s] & (g[s] >= 1)).sum())
            out_c.append((variant, cohort, tag, f, o, int(s.sum()), cells, cc, cc / cells if cells else np.nan))
            s1 = s & (st.k.values == 1)
            n1 = int(s1.sum()); nocall = int((s1 & (st.m.values == 0)).sum())
            nocall_any = int((s1 & (st.m.values == 0) & (D.sum(1) == 0)).sum())
            nocall_out = int((s1 & (st.m.values == 0) & (d_out.sum(1) > 0)).sum())
            out_s.append((variant, cohort, tag, f, o, n1, nocall, nocall / n1 if n1 else np.nan, nocall_out, nocall_any))
            s2 = s & (st.k.values >= 1)
            n = int(s2.sum()); m0 = s2 & (st.m.values == 0)
            out_o.append((variant, cohort, tag, f, o, n, int(m0.sum()), int((m0 & (d_out.sum(1) > 0)).sum()),
                          int((m0 & (D.sum(1) == 0)).sum()), int((m0 & (d.sum(1) > 0)).sum())))
    return out_c, out_s, out_o


def main():
    Dp = variants_for(PRIM_TAG)
    sub_list = ["sn_strong", "sn_any", "joined", "joined_nodelly"]
    curves, rr, nc, ns, no = [], [], [], [], []
    for cohort in ("908", "967"):
        for v, D in Dp.items():
            st = site_stats(D, cohort)
            full = v in sub_list and cohort == "908"
            if cohort == "908": curves += curve_rows(st, v, cohort, PRIM_TAG, nboot=1000 if v in sub_list else 300)
            rr += r_rows(st, v, cohort, PRIM_TAG, NB_FULL if full else NB_LIGHT, full=full)
            a, b, c = nesting_rows(st, D, v, cohort, PRIM_TAG); nc += a; ns += b; no += c
            print("primary", cohort, v, flush=True)
    cols_c = ["variant", "cohort", "config", "family", "origin", "k_bin", "n_sites", "n_carriers", "n_carriers_with_call", "share_obs",
              "share_ci_lo", "share_ci_hi", "r_fit", "share_model_at_r_fit"]
    pd.DataFrame(curves, columns=cols_c).to_csv(os.path.join(OUTR, "discovery_share_vs_k.tsv"), sep="\t", index=False)
    cols_r = ["variant", "cohort", "config", "estimator", "origin", "family", "stratum_type", "stratum", "n_sites_stratum", "n_sites_used_in_likelihood",
              "n_carriers", "n_carriers_with_call", "r_hat", "ci_lo", "ci_hi"]
    # sensitivity grid
    sens = []
    for W, R in itertools.product([50, 200, 500], [0.5, 0.7, 0.0]):
        tag = f"W{W}_R{R}"
        Dg = variants_for(tag)
        for v in sub_list:
            st = site_stats(Dg[v], "908")
            sens += r_rows(st, v, "908", tag, NB_LIGHT, full=False)
            _, b, _ = nesting_rows(st, Dg[v], v, "908", tag); ns += b
            print("sens", tag, v, flush=True)
    pd.DataFrame(rr, columns=cols_r).to_csv(os.path.join(OUTR, "r_estimates.tsv"), sep="\t", index=False)
    pd.DataFrame(sens, columns=cols_r).to_csv(os.path.join(OUTR, "r_sensitivity_window_ratio.tsv"), sep="\t", index=False)
    pd.DataFrame(nc, columns=["variant", "cohort", "config", "family", "origin", "n_autosomal_sites", "cells_with_call", "cells_with_call_and_carrier", "p_carrier_given_call"]).to_csv(
        os.path.join(OUTR, "nesting_p_carrier_given_call.tsv"), sep="\t", index=False)
    pd.DataFrame(ns, columns=["variant", "cohort", "config", "family", "origin", "n_sites_k1", "n_k1_carrier_without_call", "share_k1_carrier_without_call",
                              "n_k1_nocall_but_call_outside_cohort", "n_k1_nocall_and_no_call_in_any_sample"]).to_csv(
        os.path.join(OUTR, "nesting_singletons.tsv"), sep="\t", index=False)
    pd.DataFrame(no, columns=["variant", "cohort", "config", "family", "origin", "n_sites_k_ge1", "n_sites_m0", "n_m0_call_only_outside_cohort",
                              "n_m0_no_call_in_any_sample", "n_m0_call_in_cohort_noncarrier_only"]).to_csv(
        os.path.join(OUTR, "nesting_calls_outside_cohort.tsv"), sep="\t", index=False)


if __name__ == "__main__":
    main()
