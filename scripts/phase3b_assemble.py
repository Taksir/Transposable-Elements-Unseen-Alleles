#!/usr/bin/env python3
"""Phase 3b: assemble the per-cell results (scratch) into the tables of results/phase3b/ and draw the figure."""
import os, sys, glob, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import phase3b_lib as L

OUT = os.path.join(L.ROOT, "results", "phase3b")
CELLS = "/home/user/tp2/work/phase3b/cells"
LABEL = "prediction of growth of the genotype spectrum of this pipeline (loci called as carried, dosage>=1), NOT of the latent allele count"
ACC = ("t>=2 accuracy limits from results/phase3/README.md (simulation, n=300): sgt_poisson -16.5%/-23.7% (neutral) and -22.2%/-33.1% (real_like) at t=5/9; "
       "zou_lp about -20% at t=9, -10% to -14% at t=5; gravel_lp mid +22% at t=9 (beta_mixture) with bounds +34..68% / -24..-30% wide at t=9; "
       "sgt_binomial -3..-18% from t=2 to 9. phase 3 tested t=2,5,9, not t=4,8: values at t=4,8 lie between/near those. "
       "Intervals describe sampling variation only, not these biases (see README).")


def load():
    fs = sorted(glob.glob(os.path.join(CELLS, "*.tsv")))
    return pd.concat([pd.read_csv(f, sep="\t") for f in fs], ignore_index=True)


def fmt(e, lo, hi, dig=1):
    if not np.isfinite(e):
        return ""
    return f"{e:.{dig}f} ({lo:.{dig}f}-{hi:.{dig}f})" if np.isfinite(lo) else f"{e:.{dig}f}"


def main():
    os.makedirs(OUT, exist_ok=True)
    d = load()
    d["target"] = LABEL
    d["t_ge2_accuracy_note"] = np.where(d.statistic.str.contains("__t2|__t4|__t8"), ACC, "")
    d.to_csv(os.path.join(OUT, "estimates_long.tsv.gz"), sep="\t", index=False, float_format="%.6g")
    d = d.drop(columns=["target", "t_ge2_accuracy_note"])
    # wide, human-readable table per (unit, flag): rows = cell, columns = quantities, 'est (lo-hi)'
    keys = ["unit", "flag_rule", "family", "group", "origin", "n_genomes", "n_units_with_carrier"]
    cols = (["observed_loci"] + [f"Phi{i}" for i in range(1, 6)] + ["yield_phi1_over_n", "gt_plain__next_genome"]
            + [f"gt_plain__t{t:g}" for t in (0.1, 0.5, 1)]
            + [f"{e}__t{t:g}" for t in (2, 4, 8) for e in ("sgt_poisson", "sgt_binomial", "zou_lp", "gravel_lower", "gravel_upper", "gravel_mid")])
    rows = []
    for k, g in d.groupby(keys, sort=False):
        s = g.set_index("statistic")
        r = dict(zip(keys, k))
        for c in cols:
            if c in s.index:
                x = s.loc[c]
                dig = 2 if c.startswith(("yield", "gt_plain__next")) else 0
                r[c] = fmt(x.estimate, x.ci_low, x.ci_high, dig)
        r["bootstrap"] = g.bootstrap.iloc[0]; r["B"] = g.B.iloc[0]
        rows.append(r)
    W = pd.DataFrame(rows)
    W["target"] = "genotype-spectrum growth of this pipeline, not latent allele count"
    for (u, f), g in W.groupby(["unit", "flag_rule"]):
        g.to_csv(os.path.join(OUT, f"table_{u}_{f}.tsv"), sep="\t", index=False)
    # compact: yield and new loci at t=1 (ALL origins) by family and group, main rule, loci
    g = d[(d.unit == "locus") & (d.flag_rule == "main") & (d.origin == "all")]
    sel = g[g.statistic.isin(["gt_plain__next_genome", "yield_phi1_over_n", "gt_plain__t1", "observed_loci", "Phi1"])]
    sel.drop(columns=["unit", "flag_rule", "origin"]).to_csv(os.path.join(OUT, "yield_and_t1_by_family_group_main_loci.tsv"), sep="\t", index=False, float_format="%.6g")
    # flag sensitivity of the next-genome yield and t = 1 (all units/rules)
    s2 = d[d.statistic.isin(["gt_plain__next_genome", "gt_plain__t1", "observed_loci"])]
    s2.to_csv(os.path.join(OUT, "flag_and_unit_sensitivity.tsv"), sep="\t", index=False, float_format="%.6g")
    # estimator disagreement (point estimates, locus main, origin all): ratio to sgt_binomial, t = 2, 4, 8
    p = d[(d.unit == "locus") & (d.flag_rule == "main")].pivot_table(index=["family", "group", "origin"], columns="statistic", values="estimate")
    rows = []
    for idx, r in p.iterrows():
        for t in (1, 2, 4, 8):
            ests = {"sgt_poisson": r.get(f"sgt_poisson__t{t}"), "sgt_binomial": r.get(f"sgt_binomial__t{t}"), "zou_lp": r.get(f"zou_lp__t{t}"),
                    "gravel_lower": r.get(f"gravel_lower__t{t}"), "gravel_upper": r.get(f"gravel_upper__t{t}"), "gravel_mid": r.get(f"gravel_mid__t{t}")}
            v = np.array([x for k, x in ests.items() if k != "gravel_mid"], float)
            rows.append(dict(family=idx[0], group=idx[1], origin=idx[2], t=t, **ests,
                             max_over_min_of_point_estimates=np.nanmax(v) / np.nanmin(v) if np.isfinite(v).any() and np.nanmin(v) > 0 else np.nan))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "estimator_disagreement_locus_main.tsv"), sep="\t", index=False, float_format="%.6g")
    figure(d)
    print("assembled", len(d), "rows;", d.groupby(["unit", "flag_rule"]).size().to_dict())


def figure(d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pal = {"all": "#0072B2", "ont_only": "#D55E00", "panel_seeded": "#009E73"}
    g = d[(d.unit == "locus") & (d.flag_rule == "main") & (d.statistic == "gt_plain__next_genome") & (d.origin == "all")]
    fig, axs = plt.subplots(1, 3, figsize=(9.5, 3.3), sharex=True)
    for ax, fam in zip(axs, L.FAMILIES):
        s = g[g.family == fam].set_index("group").reindex(L.GROUPS)
        x = np.arange(len(L.GROUPS))
        ax.errorbar(x, s.estimate, yerr=[s.estimate - s.ci_low, s.ci_high - s.estimate], fmt="o", color=pal["all"], capsize=3, ms=5)
        ax.set_xticks(x); ax.set_xticklabels([f"{gg}\nn={int(nn)}" for gg, nn in zip(L.GROUPS, s.n_genomes)], fontsize=7)
        ax.set_ylim(0, None)
        ax.set_title(fam, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("new loci from one more genome")
    fig.suptitle("Next-genome yield (new loci per extra genome), 95% genome-bootstrap interval", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "yield_by_family_group.png"), dpi=200)


if __name__ == "__main__":
    main()
