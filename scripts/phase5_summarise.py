"""Phase 5.1/5.2 summaries and figures from per-draw files in /home/user/tp2/work/phase5/val.
Run: python3 -I scripts/phase5_summarise.py
Relative error = (predicted - observed)/observed, over repeated draws. Same-pipeline catalogue predictions only."""
import os, glob, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from phase5_lib import OUT5, W5, FAM
VAL = os.path.join(W5, "val")
OI = {"Alu": "#0072B2", "L1": "#D55E00", "SVA": "#009E73", "k": "#444444"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})

def relstats(pred, obs):
    e = (np.asarray(pred, float) - np.asarray(obs, float)) / np.asarray(obs, float)
    e = e[np.isfinite(e)]
    if len(e) == 0: return dict(n_draws=0)
    return dict(n_draws=len(e), rel_err_mean=e.mean(), rel_err_sd=e.std(ddof=1) if len(e) > 1 else np.nan,
                rel_err_p2_5=np.percentile(e, 2.5), rel_err_p97_5=np.percentile(e, 97.5), rel_err_rmse=np.sqrt((e ** 2).mean()))

# ---------- main split validation (item B) ----------
sp = pd.concat([pd.read_csv(f, sep="\t") for f in sorted(glob.glob(os.path.join(VAL, "split__*.tsv.gz")))])
rows = []
for (fam, des), g in sp.groupby(["family", "design"]):
    t = g.t.iloc[0]
    if des == "300to600": ests = [("gt", g.boot_point)]
    elif des == "450to908": ests = [("sgt_b", g.sgt_b), ("zou", g.zou)]
    else: ests = [("sgt_b", g.sgt_b), ("sgt_p", g.sgt_p), ("zou", g.zou), ("gravel_lo", g.gravel_lo), ("gravel_hi", g.gravel_hi)]
    for name, p in ests:
        r = dict(family=fam, design=des, n0=g.n0.iloc[0], n_target=int(g.n_target.iloc[0]), t=round(t, 3), estimator=name,
                 observed_mean=g.observed.mean(), predicted_mean=p.mean()); r.update(relstats(p, g.observed))
        if name in ("gt", "sgt_b") and g.boot_lo.notna().all() and (name == "gt") == (g.boot_kind.iloc[0] == "gt"):
            hold = ((g.boot_lo <= g.observed) & (g.observed <= g.boot_hi)).values
            r.update(sub07_interval_holds_share=hold.mean(), sub07_interval_rel_halfwidth=((g.boot_hi - g.boot_lo) / 2 / g.observed).mean(),
                     interval_note="sub0.7 genome bootstrap 95%; for t>1 it covers the estimator expectation, not the truth")
        if name == "gravel_lo": r["note"] = "lower bound; relative error of the bound itself"
        if name == "gravel_hi": r["note"] = "upper bound; relative error of the bound itself"
        rows.append(r)
    if des == "300to900":
        lo, hi = g.gravel_lo, g.gravel_hi
        rows.append(dict(family=fam, design=des, n0=g.n0.iloc[0], n_target=int(g.n_target.iloc[0]), t=2.0, estimator="gravel_bounds_hold_observed",
                         sub07_interval_holds_share=((lo <= g.observed) & (g.observed <= hi)).mean(), note="share of draws with observed count inside [lower, upper] (unvalidated bounds)"))
        rows.append(dict(family=fam, design=des, n0=g.n0.iloc[0], n_target=int(g.n_target.iloc[0]), t=2.0, estimator="range_sgtb_zou_gravel_mid",
                         **relstats(pd.concat([g.sgt_b, g.zou, (g.gravel_lo + g.gravel_hi) / 2], axis=1).mean(axis=1), g.observed),
                         note="mean of SGT-b, Zou, Gravel midpoint (convenience only; report the range)"))
SPL = pd.DataFrame(rows); SPL.round(5).to_csv(os.path.join(OUT5, "validation_split_summary.tsv"), sep="\t", index=False)
# unrestricted GT is reported only to show why it is not used
ur = []
for (fam, des), g in sp.groupby(["family", "design"]):
    d = dict(family=fam, design=des, estimator="gt_unrestricted"); d.update(relstats(g.gt_unrestricted, g.observed)); ur.append(d)
pd.DataFrame(ur).round(5).to_csv(os.path.join(OUT5, "validation_gt_unrestricted_note.tsv"), sep="\t", index=False)

# ---------- long horizon (100/250/500 -> targets), locus and allele ----------
L = pd.concat([pd.read_csv(f, sep="\t") for f in sorted(glob.glob(os.path.join(VAL, "long__*.tsv.gz")))])
bt = L[L.estimator.str.startswith("boot_")]; L = L[~L.estimator.str.startswith("boot_")]
L = L[~((L.estimator == "gt") & (L.t > 1.0000001))]   # GT is only valid for t <= 1
rows = []
for k, g in L.groupby(["unit", "family", "origin", "n0", "scheme", "n_target", "t", "estimator"]):
    r = dict(zip(["unit", "family", "origin", "n0", "scheme", "n_target", "t", "estimator"], k))
    r["t"] = round(r["t"], 3); r["observed"] = g.observed.mean(); r["predicted_mean"] = g.predicted.mean(); r.update(relstats(g.predicted, g.observed)); rows.append(r)
LS = pd.DataFrame(rows)
LS["tier"] = np.where(LS.t <= 2.0001, "main (t<=2)", "supplement, model-dependent (t>2)")
LS["note"] = np.where(LS.estimator.isin(["gravel_lo", "gravel_hi"]), "bound; unvalidated interval", "")
cols = ["unit", "family", "origin", "n0", "scheme", "n_target", "t", "estimator", "observed", "predicted_mean", "n_draws", "rel_err_mean", "rel_err_sd", "rel_err_p2_5", "rel_err_p97_5", "rel_err_rmse", "tier", "note"]
LS = LS[cols].sort_values(["unit", "family", "origin", "scheme", "n0", "n_target", "estimator"])
LS[(LS.unit == "locus") & (LS.tier.str.startswith("main"))].round(5).to_csv(os.path.join(OUT5, "validation_long_horizon.tsv"), sep="\t", index=False)
LS[(LS.unit == "locus") & (~LS.tier.str.startswith("main"))].round(5).to_csv(os.path.join(OUT5, "validation_long_horizon_supplement_model_dependent.tsv"), sep="\t", index=False)
LS[LS.unit == "allele"].round(5).to_csv(os.path.join(OUT5, "validation_allele_unit.tsv"), sep="\t", index=False)

# bootstrap coverage on the first 50 plain all-origin draws
bt = bt[(bt.unit == "locus")]
rows = []
for k, g in bt.groupby(["family", "n0", "n_target", "t"]):
    hold = ((g.boot_lo <= g.observed) & (g.observed <= g.boot_hi))
    rows.append(dict(family=k[0], n0=k[1], n_target=k[2], t=round(k[3], 3), n_draws=len(g), interval_holds_share=hold.mean(),
                     rel_halfwidth=((g.boot_hi - g.boot_lo) / 2 / g.observed).mean(), estimator="gt" if k[3] <= 1.0000001 else "sgt_b",
                     tier="main (t<=2)" if k[3] <= 2.0001 else "supplement, model-dependent (t>2)",
                     note="sub0.7 bootstrap, B=100, plain draws, origin all; observed = mean rarefaction (n_target<908) or full count"))
pd.DataFrame(rows).round(4).to_csv(os.path.join(OUT5, "validation_long_bootstrap_coverage.tsv"), sep="\t", index=False)

# accumulation curve: predicted mean vs observed mean rarefaction (plain, all origin, SGT-b / GT at t<=1)
acc = LS[(LS.unit == "locus") & (LS.scheme == "plain") & (LS.origin == "all") & (LS.estimator.isin(["gt", "sgt_b"]))][["family", "n0", "n_target", "t", "estimator", "observed", "predicted_mean", "rel_err_mean", "tier"]]
acc.round(5).to_csv(os.path.join(OUT5, "accumulation_curve_check.tsv"), sep="\t", index=False)

# ---------- within group (5.2) ----------
G = pd.concat([pd.read_csv(f, sep="\t") for f in sorted(glob.glob(os.path.join(VAL, "group__*.tsv.gz")))])
G = G[~((G.estimator == "gt") & (G.t > 1.0000001))]
rows = []
for k, g in G.groupby(["family", "origin", "group", "n_group", "n0", "t", "estimator"]):
    r = dict(zip(["family", "origin", "group", "n_group", "n0", "t", "estimator"], k)); r["t"] = round(r["t"], 3)
    r["observed"] = g.observed.iloc[0]; r["predicted_mean"] = g.predicted.mean(); r.update(relstats(g.predicted, g.observed)); rows.append(r)
GS = pd.DataFrame(rows); GS["tier"] = np.where(GS.t <= 2.0001, "main (t<=2)", "supplement, model-dependent (t>2)")
GS.round(5).to_csv(os.path.join(OUT5, "validation_within_group.tsv"), sep="\t", index=False)

# ---------- figures ----------
# validation_coverage.png
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
des = ["300to600", "450to908", "300to900"]; lab = {"300to600": "300>600\n(t=1)", "450to908": "450>908\n(t=1.02)", "300to900": "300>900\n(t=2)"}
main_est = {"300to600": "gt", "450to908": "sgt_b", "300to900": "sgt_b"}
for i, f in enumerate(FAM):
    for j, d in enumerate(des):
        r = SPL[(SPL.family == f) & (SPL.design == d) & (SPL.estimator == main_est[d])].iloc[0]
        x = j + (i - 1) * 0.25
        ax[0].errorbar(x, r.rel_err_mean * 100, yerr=[[ (r.rel_err_mean - r.rel_err_p2_5) * 100], [(r.rel_err_p97_5 - r.rel_err_mean) * 100]], fmt="o", color=OI[f], ms=3, capsize=2, label=f if j == 0 else None)
        z = SPL[(SPL.family == f) & (SPL.design == d) & (SPL.estimator == "zou")].iloc[0] if d != "300to600" else None
        if z is not None: ax[0].plot(x, z.rel_err_mean * 100, marker="x", color=OI[f], ms=4, ls="")
        ax[1].bar(x, r.sub07_interval_holds_share * 100, width=0.22, color=OI[f], label=f if j == 0 else None)
ax[0].axhline(0, color="k", lw=0.6); ax[0].set_xticks(range(3)); ax[0].set_xticklabels([lab[d] for d in des]); ax[0].set_ylabel("relative error (%)"); ax[0].set_title("Error, 2.5-97.5% over draws", fontsize=8)
ax[0].plot([], [], "x", color="k", label="Zou LP (mean)"); ax[0].legend(frameon=False, fontsize=6)
ax[1].axhline(95, color="k", lw=0.6, ls="--"); ax[1].set_xticks(range(3)); ax[1].set_xticklabels([lab[d] for d in des]); ax[1].set_ylim(0, 105); ax[1].set_ylabel("intervals holding observed (%)"); ax[1].set_title("sub0.7 95% interval", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT5, "validation_coverage.png")); plt.close(fig)

# validation_error.png: long horizon, plain, all origin, main estimator (GT t<=1, SGT-b otherwise)
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
sty = {100: "o", 250: "s", 500: "^"}
for a, f in zip(ax, FAM):
    for n0 in (100, 250, 500):
        g = LS[(LS.unit == "locus") & (LS.family == f) & (LS.origin == "all") & (LS.scheme == "plain") & (LS.n0 == n0)]
        g = g[((g.t <= 1.0000001) & (g.estimator == "gt")) | ((g.t > 1.0000001) & (g.estimator == "sgt_b"))].sort_values("t")
        a.errorbar(g.t, g.rel_err_mean * 100, yerr=[(g.rel_err_mean - g.rel_err_p2_5) * 100, (g.rel_err_p97_5 - g.rel_err_mean) * 100], marker=sty[n0], ms=3, capsize=1.5, lw=0.8, color=OI[f], alpha=0.45 + 0.25 * (n0 > 100) + 0.0, label=f"n0={n0}")
    a.axhline(0, color="k", lw=0.6); a.axvline(2, color="grey", lw=0.6, ls=":"); a.set_title(f, fontsize=8); a.set_xlabel("t = (n - n0)/n0"); a.legend(frameon=False, fontsize=6)
ax[0].set_ylabel("relative error (%)"); fig.tight_layout(); fig.savefig(os.path.join(OUT5, "validation_error.png")); plt.close(fig)

# yield_by_depth.png
D = pd.read_csv(os.path.join(OUT5, "loo_yield_by_depth_bin.tsv"), sep="\t"); D = D[(D.origin == "all") & (D.depth_bin != "plateau>=15")]
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
for a, f in zip(ax, FAM):
    g = D[D.family == f]
    a.errorbar(g.median_coverage, g.realised_mean, yerr=[g.realised_mean - g.realised_lo, g.realised_hi - g.realised_mean], fmt="o", color=OI[f], ms=3, capsize=1.5, label="realised")
    a.axhline(g.predicted_phi1_over_n.mean(), color="k", lw=0.8, ls="--", label="predicted, cohort mean")
    a.set_xscale("log"); a.set_xticks([5, 10, 20, 40]); a.set_xticklabels(["5", "10", "20", "40"]); a.minorticks_off(); a.set_title(f, fontsize=8); a.set_xlabel("median coverage (x)"); a.legend(frameon=False, fontsize=6, loc="lower right")
ax[0].set_ylabel("new loci per genome"); fig.tight_layout(); fig.savefig(os.path.join(OUT5, "yield_by_depth.png")); plt.close(fig)
print("done")
