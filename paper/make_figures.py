#!/usr/bin/env python3
"""Redraw the main-text figures of the paper from the result tables.

Run from the repository root:  python3 paper/make_figures.py
Writes vector PDFs to paper/figures/. Reads only files in results/.
Depth is shown as x coverage, coverage = 0.28 + 1.09 x median read support
(results/phase4d/proxy_to_coverage_regression.tsv); bin positions use the
median coverage of each bin (results/phase4d/proxy_bin_to_coverage.tsv).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "paper", "figures")
os.makedirs(OUT, exist_ok=True)

# Okabe-Ito hues (checked for colour-vision deficiency); markers differ too.
COL = {"Alu": "#0072B2", "L1": "#D55E00", "SVA": "#009E73"}
MRK = {"Alu": "o", "L1": "s", "SVA": "^"}
GREY = "#555555"
FAMS = ["Alu", "L1", "SVA"]

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "lines.linewidth": 1.2,
})


def rt(path):
    return pd.read_csv(os.path.join(RES, path), sep="\t")


bins = rt("phase4d/proxy_bin_to_coverage.tsv").set_index("bin")["coverage_median"]


# Figure 1: marginal yield against cohort size --------------------------------
def fig_marginal():
    obs = rt("phase6/marginal_yield_observed_rarefaction.tsv")
    pred = rt("phase6/marginal_yield_predicted_monotone.tsv")  # slopes forced non-increasing
    y1 = rt("phase5/yield_final_main.tsv").set_index("family")
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4))
    for ax, f in zip(axs, FAMS):
        o = obs[(obs.family == f) & (obs.group == "ALL")]
        ax.plot(o.n, o.marginal_yield, color=COL[f], lw=1.2, label="observed (rarefied)")
        ax.errorbar([908], [y1.loc[f, "Y1_cohort_mix"]],
                    yerr=[[y1.loc[f, "Y1_cohort_mix"] - y1.loc[f, "Y1_cohort_mix_lo"]],
                          [y1.loc[f, "Y1_cohort_mix_hi"] - y1.loc[f, "Y1_cohort_mix"]]],
                    fmt=MRK[f], color=COL[f], ms=4, capsize=2, label="$Y_1$ at 908")
        p = pred[(pred.family == f) & (pred.group == "ALL") & (pred.t <= 1)]
        for est, off, mk, lab in [("sgt_b", 0.97, "D", "GT (t$\\leq$1)"), ("zou", 1.03, "v", "Zou LP")]:
            q = p[p.estimator == est]
            ax.errorbar(q.cohort_size * off, q.marginal_yield,
                        yerr=[q.marginal_yield - q.lo, q.hi - q.marginal_yield],
                        fmt=mk, color=GREY, mfc="white", ms=3.5, capsize=2, lw=0.8, label=lab)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(15, 2500)
        ax.set_title(f)
        ax.set_xlabel("genomes in the cohort")
        ax.axvline(908, color=GREY, lw=0.5, ls=":")
    axs[0].set_ylabel("new loci per added genome")
    axs[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_marginal_yield.pdf"))
    plt.close(fig)


# Figure 2: split validation ------------------------------------------------
def fig_validation():
    v = rt("phase5/validation_split_summary.tsv")
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [1.1, 1]})
    designs = [("300to600", "gt", "300$\\to$600\nGT, t=1"),
               ("450to908", "sgt_b", "450$\\to$908\nSGT-bin, t=1.02"),
               ("300to900", "sgt_b", "300$\\to$900\nSGT-bin, t=2")]
    ax = axs[0]
    for j, f in enumerate(FAMS):
        for i, (d, e, lab) in enumerate(designs):
            r = v[(v.family == f) & (v.design == d) & (v.estimator == e)].iloc[0]
            x = i + (j - 1) * 0.22
            ax.errorbar([x], [100 * r.rel_err_mean],
                        yerr=[[100 * (r.rel_err_mean - r.rel_err_p2_5)], [100 * (r.rel_err_p97_5 - r.rel_err_mean)]],
                        fmt=MRK[f], color=COL[f], ms=4, capsize=2, label=f if i == 0 else None)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xticks(range(3)); ax.set_xticklabels([d[2] for d in designs])
    ax.set_ylabel("relative error of predicted count (%)")
    ax.set_title("mean and 2.5-97.5% range over 200 splits")
    ax.legend(frameon=False, loc="lower left", ncol=3)
    ax = axs[1]
    ests = [("sgt_p", "SGT-Poisson"), ("sgt_b", "SGT-binomial"), ("zou", "Zou LP"),
            ("gravel_lo", "Gravel lower"), ("gravel_hi", "Gravel upper")]
    for j, f in enumerate(FAMS):
        for i, (e, lab) in enumerate(ests):
            r = v[(v.family == f) & (v.design == "300to900") & (v.estimator == e)].iloc[0]
            ax.plot([i + (j - 1) * 0.2], [100 * r.rel_err_mean], MRK[f], color=COL[f], ms=4)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xticks(range(5)); ax.set_xticklabels([e[1] for e in ests], rotation=25, ha="right")
    ax.set_ylabel("mean relative error (%)")
    ax.set_title("300$\\to$900 (t=2), five estimators")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_validation.pdf"))
    plt.close(fig)


# Figure 3: realised yield by coverage ---------------------------------------
def fig_yield_depth():
    d = rt("phase5/loo_yield_by_depth_bin_jackknife.tsv")
    y1 = rt("phase5/yield_final_main.tsv").set_index("family")
    order = ["1-5", "6-9", "10-14", "15-19", "20-29", "30+"]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3))
    for ax, f in zip(axs, FAMS):
        q = d[(d.family == f) & (d.origin == "all") & (d.depth_bin.isin(order))].set_index("depth_bin").loc[order]
        x = bins.loc[order].values
        ax.errorbar(x, q.yield_mean, yerr=[q.yield_mean - q.lo, q.hi - q.yield_mean],
                    fmt=MRK[f], color=COL[f], ms=4, capsize=2, label="genomes in coverage bin")
        ax.axhline(y1.loc[f, "Y1_cohort_mix"], color=GREY, ls="--", lw=0.8, label="cohort mean $Y_1$")
        ax.set_xscale("log"); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks([5, 10, 20, 40]); ax.set_xticklabels(["5", "10", "20", "40"])
        ax.set_xlabel("median coverage of bin (x)")
        ax.set_title(f)
    axs[0].set_ylabel("new loci per genome (leave-one-out)")
    axs[0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_yield_by_coverage.pdf"))
    plt.close(fig)


# Figure 4: depth-by-carrier-count signature ---------------------------------
def fig_depth_by_k():
    r = rt("phase4d/depth_by_k_rate_ratios.tsv")
    r = r[r.genotype == "any"]
    kcl = ["k1", "k2", "k3-5", "k6-20", "k>20"]
    klab = ["1", "2", "3-5", "6-20", ">20"]
    bstyle = {"1-5": ("#000000", "o", "4.5x"), "6-9": ("#56B4E9", "s", "9.7x"), "10-14": ("#999999", "D", "13.4x")}
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.2), sharey=True)
    for col, f in enumerate(FAMS):
        for row, (orig, olab) in enumerate([("ont_only", "found by the cohort only"),
                                             ("panel_seeded", "in the assembly panel")]):
            ax = axs[row, col]
            for b, (c, m, lab) in bstyle.items():
                q = r[(r.family == f) & (r.origin == orig) & (r.depth_bin == b)].set_index("k_class")
                q = q.reindex(kcl)
                # cells with zero carrier counts give degenerate ratios (about 1e-9): not drawn
                ok = (q.total_count.fillna(0) > 0).values & (q.rate_ratio.fillna(0).values > 0.01)
                x = np.arange(5) + {"1-5": -0.18, "6-9": 0.0, "10-14": 0.18}[b]
                lo = np.clip(q.ci_lo.values, 0.05, 8); hi = np.clip(q.ci_hi.values, 0.05, 8)
                y = q.rate_ratio.values
                ax.errorbar(x[ok], y[ok], yerr=[np.maximum(y - lo, 0)[ok], np.maximum(hi - y, 0)[ok]], fmt=m, color=c,
                            mfc=c if b != "10-14" else "white", ms=3.5, capsize=1.5, lw=0.8,
                            label=f"bin median {lab}")
            ax.axhline(1, color=GREY, ls="--", lw=0.6)
            ax.set_yscale("log"); ax.set_ylim(0.1, 4); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_yticks([0.1, 0.25, 0.5, 1, 2, 4]); ax.set_yticklabels(["0.1", "0.25", "0.5", "1", "2", "4"])
            ax.set_xticks(range(5)); ax.set_xticklabels(klab)
            ax.set_title(f"{f}, {olab}")
            if row == 1:
                ax.set_xlabel("carriers among the 908 genomes (k)")
        axs[0, 0].set_ylabel("rate ratio vs $\\geq$15x")
        axs[1, 0].set_ylabel("rate ratio vs $\\geq$15x")
    axs[0, 0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_depth_by_k.pdf"))
    plt.close(fig)


# Figure 5: Y1 interval and Y2 / Y3 ranges -----------------------------------
def fig_ranges():
    y = rt("phase5/yield_final_main.tsv").set_index("family")
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.2))
    rows = [("$Y_1$, cohort mix", "Y1_cohort_mix_lo", "Y1_cohort_mix_hi", "Y1_cohort_mix", "ci"),
            ("$Y_1$, $\\geq$15x", "Y1_plateau_lo", "Y1_plateau_hi", "Y1_plateau", "ci"),
            ("$Y_2$, cohort mix", "Y2_cohort_mix_min", "Y2_cohort_mix_max", None, "range"),
            ("$Y_2$, $\\geq$15x", "Y2_plateau_min", "Y2_plateau_max", None, "range"),
            ("$Y_3$, $\\geq$15x", "Y3_plateau_without_s_min", "Y3_plateau_without_s_max", None, "range"),
            ("$Y_3$ with $s$, $\\geq$15x", "Y3_plateau_with_s_min", "Y3_plateau_with_s_max", None, "range")]
    for ax, f in zip(axs, FAMS):
        for i, (lab, lo, hi, pt, kind) in enumerate(rows):
            yy = len(rows) - 1 - i
            if kind == "ci":
                ax.errorbar([y.loc[f, pt]], [yy], xerr=[[y.loc[f, pt] - y.loc[f, lo]], [y.loc[f, hi] - y.loc[f, pt]]],
                            fmt=MRK[f], color=COL[f], ms=4, capsize=2)
            else:
                ax.plot([y.loc[f, lo], y.loc[f, hi]], [yy, yy], color=COL[f], lw=4, alpha=0.45,
                        solid_capstyle="butt")
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[0] for r in rows][::-1] if f == "Alu" else [""] * len(rows))
        ax.set_title(f)
        ax.set_xlabel("new loci per added genome")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_yield_ranges.pdf"))
    plt.close(fig)


# Figure 6: depth against number ----------------------------------------------
def fig_depth_number():
    d = rt("phase6/depth_vs_number.tsv")
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.2), sharey=True)
    for ax, rho in zip(axs, [0, 5, 10]):
        for f in FAMS:
            q = d[(d.family == f) & (d.fixed_cost_rho == rho)].sort_values("coverage_x")
            best = q.yield_per_cost_unit.max()
            ax.errorbar(q.coverage_x, q.yield_per_cost_unit / best,
                        yerr=[(q.yield_per_cost_unit - q.yield_per_cost_lo) / best,
                              (q.yield_per_cost_hi - q.yield_per_cost_unit) / best],
                        fmt=MRK[f] + "-", color=COL[f], ms=3.5, capsize=1.5, lw=1, label=f)
        ax.set_title(f"fixed cost $\\rho$ = {rho}x")
        ax.set_xticks([5, 10, 15, 20, 30])
        ax.set_xlabel("coverage per genome (x)")
        ax.set_ylim(0.2, 1.2)
    axs[0].set_ylabel("new loci per unit cost\n(relative to best of five)")
    axs[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig6_depth_vs_number.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    fig_marginal()
    fig_validation()
    fig_yield_depth()
    fig_depth_by_k()
    fig_ranges()
    fig_depth_number()
    print("figures written to", OUT)
