#!/usr/bin/env python3
"""Phase 3b: write the compact tables quoted in results/phase3b/README.md (every number there comes from these files)."""
import os, sys, glob, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import phase3b_lib as L

OUT = os.path.join(L.ROOT, "results", "phase3b")
d = pd.read_csv(os.path.join(OUT, "estimates_long.tsv.gz"), sep="\t")
d = d.drop(columns=[c for c in ("target", "t_ge2_accuracy_note") if c in d])
TARGET = "growth of the genotype spectrum of this pipeline (not latent allele count)"


def f(r, dig):
    if not np.isfinite(r.estimate):
        return ""
    s = f"{r.estimate:.{dig}f}"
    return s + (f" ({r.ci_low:.{dig}f}-{r.ci_high:.{dig}f})" if np.isfinite(r.ci_low) else "")


def cell(u, fl, fam, grp, org, stat, dig=0):
    x = d[(d.unit == u) & (d.flag_rule == fl) & (d.family == fam) & (d.group == grp) & (d.origin == org) & (d.statistic == stat)]
    return f(x.iloc[0], dig) if len(x) else ""


# T1: yield and t=1, loci, main rule, all origins, by family and group
rows = []
for fam in L.FAMILIES:
    for grp in L.GROUPS:
        x = d[(d.unit == "locus") & (d.flag_rule == "main") & (d.family == fam) & (d.group == grp) & (d.origin == "all")]
        rows.append(dict(target=TARGET, family=fam, group=grp, n_genomes=int(x.n_genomes.iloc[0]),
                         observed_loci=cell("locus", "main", fam, grp, "all", "observed_loci"),
                         yield_phi1_over_n=cell("locus", "main", fam, grp, "all", "yield_phi1_over_n", 2),
                         yield_GT_m1=cell("locus", "main", fam, grp, "all", "gt_plain__next_genome", 2),
                         new_loci_t1_GT=cell("locus", "main", fam, grp, "all", "gt_plain__t1")))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "T1_yield_and_t1_by_family_group.tsv"), sep="\t", index=False)

# T2: GT new loci t=0.1,0.5,1 and estimators at t=2,4,8, group ALL, all origins, loci main
rows = []
for fam in L.FAMILIES:
    for org in L.ORIGINS:
        r = dict(target=TARGET, family=fam, origin=org)
        for st, nm in [("gt_plain__t0.1", "GT_t0.1"), ("gt_plain__t0.5", "GT_t0.5"), ("gt_plain__t1", "GT_t1")]:
            r[nm] = cell("locus", "main", fam, "ALL", org, st)
        for t in (2, 4, 8):
            for e in ("sgt_poisson", "sgt_binomial", "zou_lp", "gravel_lower", "gravel_upper"):
                r[f"{e}_t{t}"] = cell("locus", "main", fam, "ALL", org, f"{e}__t{t}")
        rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "T2_new_loci_ALL_group.tsv"), sep="\t", index=False)

# T3: flag / unit sensitivity of the yield (GT m=1) and observed loci, group ALL, all origins
rows = []
for fam in L.FAMILIES:
    for org in L.ORIGINS:
        for u, fl in [("locus", "none"), ("locus", "main"), ("locus", "sens005"), ("allele", "none"), ("allele", "main")]:
            rows.append(dict(target=TARGET, family=fam, origin=org, unit=u, flag_rule=fl,
                             observed=cell(u, fl, fam, "ALL", org, "observed_loci"),
                             Phi1=cell(u, fl, fam, "ALL", org, "Phi1"),
                             yield_GT_m1=cell(u, fl, fam, "ALL", org, "gt_plain__next_genome", 2),
                             new_t1_GT=cell(u, fl, fam, "ALL", org, "gt_plain__t1"),
                             sgt_binomial_t4=cell(u, fl, fam, "ALL", org, "sgt_binomial__t4"),
                             zou_t4=cell(u, fl, fam, "ALL", org, "zou_lp__t4")))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "T3_flag_and_unit_sensitivity_ALL_group.tsv"), sep="\t", index=False)

# T4: simulation coverage
rows = []
for fl in sorted(glob.glob(os.path.join(OUT, "sim", "coverage_*.tsv"))) + sorted(glob.glob(os.path.join(OUT, "sim_extra", "coverage_*.tsv"))):
    rows.append(pd.read_csv(fl, sep="\t").assign(run=os.path.basename(os.path.dirname(fl))))
pd.concat(rows).to_csv(os.path.join(OUT, "T4_simulated_coverage_all.tsv"), sep="\t", index=False)
print("ok")

# T5: cells where an estimator is undefined or its bootstrap replicates failed (locus, main rule)
rows = []
x = d[(d.unit == "locus") & (d.flag_rule == "main")]
for st in ("gt_plain__t1", "sgt_poisson__t8", "sgt_binomial__t8", "zou_lp__t8", "gravel_mid__t8"):
    s = x[x.statistic == st]
    for _, r in s.iterrows():
        issue = []
        if not np.isfinite(r.estimate):
            issue.append("point estimate undefined (LP returned no optimum: infeasible or numerical failure)")
        elif not np.isfinite(r.ci_low):
            issue.append("point estimate finite, no valid bootstrap replicate")
        elif np.isfinite(r.n_valid_replicates) and r.n_valid_replicates < 0.9 * r.B:
            issue.append(f"only {int(r.n_valid_replicates)} of {int(r.B)} replicates valid")
        if st == "gt_plain__t1" and np.isfinite(r.estimate) and r.estimate <= 0:
            issue.append("negative estimate")
        if issue:
            rows.append(dict(family=r.family, group=r.group, origin=r.origin, statistic=st, issue="; ".join(issue)))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "T5_undefined_or_unstable_cells.tsv"), sep="\t", index=False)
print("T5 rows", len(rows))

# T6: sites removed by each flag rule, locus origin composition, f_missing range
dd = __import__("phase3b_lib").load_all()
rows = []
for fl in L.FLAG_MODES:
    km = L.keep_mask(dd, fl)
    for fam in L.FAMILIES:
        for o in ("ont_only", "panel_seeded"):
            m = (dd["family"] == fam) & (dd["site_origin"] == o)
            rows.append(dict(flag_rule=fl, rule=L.FLAG_MODES[fl], family=fam, site_origin=o, sites=int(m.sum()), removed=int((m & ~km).sum()),
                             max_f_missing=float(dd["f_missing"][m].max())))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "T6_flag_rules_sites_removed.tsv"), sep="\t", index=False)
lab = pd.DataFrame({"locus": dd["locus"], "o": dd["site_origin"]}).groupby("locus").o.agg(lambda s: "+".join(sorted(set(s))))
lab.value_counts().rename_axis("member_site_origins").reset_index(name="loci").to_csv(os.path.join(OUT, "T6b_locus_origin_composition.tsv"), sep="\t", index=False)
print("T6 done")
