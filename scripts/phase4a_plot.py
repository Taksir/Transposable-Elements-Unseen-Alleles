#!/usr/bin/env python3
"""Plot observed share of genotyped carriers with a discovery call vs k, with model curve at the fitted r.
Input results/phase4a/discovery_share_vs_k.tsv. Output results/phase4a/discovery_share_vs_k.png"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, FAMILIES
d = pd.read_csv(os.path.join(REPO, "results", "phase4a", "discovery_share_vs_k.tsv"), sep="\t")
d = d[d.cohort == 908]
KB = [str(i) for i in range(1, 11)] + ["11-20", "21-50", "51+"]
VAR = [("sn_strong", "Sniffles alone (GT carrier)", "#1b6ca8"), ("joined", "All callers joined", "#d1601f")]
fig, axes = plt.subplots(3, 2, figsize=(11, 10), sharex=True, sharey=True)
for i, f in enumerate(FAMILIES):
    for j, o in enumerate(["ont_only", "panel_seeded"]):
        ax = axes[i, j]; rs = []
        for v, lab, col in VAR:
            s = d[(d.variant == v) & (d.family == f) & (d.origin == o)].set_index("k_bin").reindex(KB)
            x = np.arange(len(KB)) + (-0.1 if v == "sn_strong" else 0.1)
            ok = s.n_sites.fillna(0) > 0
            ax.errorbar(x[ok], s.share_obs[ok], yerr=[(s.share_obs - s.share_ci_lo)[ok], (s.share_ci_hi - s.share_obs)[ok]],
                        fmt="o", ms=4, color=col, capsize=2, lw=1, label=f"{lab}: observed (95% bootstrap over sites)")
            ax.plot(x[ok], s.share_model_at_r_fit[ok], "-", color=col, lw=1.2, alpha=0.8, label=f"{lab}: model at fitted r")
            rs.append(f"r={s.r_fit.dropna().iloc[0]:.2f}" if s.r_fit.notna().any() else "r=NA")
        ax.set_title(f"{f}, {o.replace('_', ' ')}   (fitted {rs[0]} Sniffles, {rs[1]} joined)", fontsize=9)
        ax.set_ylim(0, 1.05); ax.grid(alpha=0.25)
        ax.set_xticks(range(len(KB))); ax.set_xticklabels(KB, rotation=45, fontsize=8)
        if j == 0: ax.set_ylabel("share of genotyped carriers\nwith a discovery call")
        if i == 2: ax.set_xlabel("genotyped carriers k among 908 (site bin)")
fig.suptitle("Discovery share vs number of genotyped carriers (908 unrelated, 200 bp / ratio 0.7 match); bars: 95% bootstrap over sites", fontsize=10)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(os.path.join(REPO, "results", "phase4a", "discovery_share_vs_k.png"), dpi=150)
