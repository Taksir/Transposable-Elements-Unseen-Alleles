#!/usr/bin/env python3
"""Task 3: SFS for MEI sites by family and super-population on the 908 unrelated samples."""
import os, sys, argparse, gzip
import numpy as np, pandas as pd
from scipy import sparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import sfs_lib


def main(a):
    os.makedirs(a.res, exist_ok=True); os.makedirs(a.work, exist_ok=True)
    sites = pd.read_csv(a.sites, sep="\t", dtype={"chrom": str})
    samples = [l.split()[0] for l in open(a.samples) if l.strip()]
    lab = pd.read_csv(a.labels, sep="\t", dtype=str).set_index("sample")
    sp = np.array([lab.loc[s, "super_pop"] for s in samples])
    ids = sites["id"].tolist()
    fam = sites["family"].values
    auto = sites["autosome"].values == 1

    Dg, found_g = sfs_lib.load_dosage(a.unphased, ids, samples)
    Dp, found_p = sfs_lib.load_dosage(a.phased, ids, samples)
    print("sites", len(ids), "found unphased", len(found_g), "found phased", len(found_p), flush=True)

    # carrier matrix for later phases
    sparse.save_npz(os.path.join(a.work, "mei_dosage_sites_x_samples.npz"), sparse.csr_matrix(np.clip(Dg, 0, None)))
    sparse.save_npz(os.path.join(a.work, "mei_missing_sites_x_samples.npz"), sparse.csr_matrix((Dg < 0).astype(np.int8)))
    sites.assign(row=range(len(sites))).to_csv(os.path.join(a.work, "mei_matrix_sites.tsv"), sep="\t", index=False)
    pd.DataFrame({"col": range(len(samples)), "sample": samples, "super_pop": sp}).to_csv(
        os.path.join(a.work, "mei_matrix_samples.tsv"), sep="\t", index=False)

    groups = {"ALL": np.ones(len(samples), bool)}
    for g in SUPERPOPS:
        groups[g] = sp == g
    famsets = {f: auto & (fam == f) for f in FAMILIES}
    famsets["all"] = auto.copy()

    inc_rows, ac_rows, sum_rows, mis_rows, ph_rows = [], [], [], [], []
    for f, rmask in famsets.items():
        for g, cmask in groups.items():
            n = int(cmask.sum())
            if n == 0:
                continue
            sub = Dg[np.ix_(rmask, cmask)]
            for k, c in enumerate(sfs_lib.incidence_spectrum(sub)):
                inc_rows.append((f, g, n, k, int(c)))
            for k, c in enumerate(sfs_lib.allele_count_spectrum(sub)):
                ac_rows.append((f, g, 2 * n, k, int(c)))
            sm = sfs_lib.summary(sub)
            sum_rows.append((f, g, sm["n_samples"], sm["n_sites"], sm["segregating"], sm["singletons"], sm["doubletons"],
                             sm["mean_carried"], sm["mean_het"], sm["mean_hom"]))
            subp = Dp[np.ix_(rmask, cmask)]
            for k, c in enumerate(sfs_lib.incidence_spectrum(subp)):
                ph_rows.append((f, g, n, k, int(c)))
            # missingness per site within group
            mr = (sub < 0).mean(axis=1)
            q = np.quantile(mr, [0.5, 0.9, 0.99]) if len(mr) else [np.nan] * 3
            mis_rows.append((f, g, n, len(mr), (float(mr.mean()) if len(mr) else float('nan')), float(q[0]), float(q[1]), float(q[2]), (float(mr.max()) if len(mr) else float('nan')),
                             int((mr == 0).sum()), int((mr > 0.01).sum()), int((mr > 0.02).sum()), int((mr > 0.05).sum()),
                             (float((sub < 0).sum() / sub.size) if sub.size else float('nan'))))
    R = a.res
    pd.DataFrame(inc_rows, columns=["family", "group", "n_samples", "k", "n_sites"]).to_csv(f"{R}/sfs_incidence.tsv", sep="\t", index=False)
    pd.DataFrame(ac_rows, columns=["family", "group", "n_chromosomes", "ac", "n_sites"]).to_csv(f"{R}/sfs_allele_count.tsv", sep="\t", index=False)
    pd.DataFrame(ph_rows, columns=["family", "group", "n_samples", "k", "n_sites"]).to_csv(f"{R}/sfs_incidence_phased.tsv", sep="\t", index=False)
    pd.DataFrame(sum_rows, columns=["family", "group", "n_samples", "n_sites_total", "segregating", "singletons", "doubletons",
                                    "mean_carried_per_ind", "mean_het_per_ind", "mean_hom_per_ind"]).to_csv(f"{R}/sfs_summary.tsv", sep="\t", index=False, float_format="%.4f")
    pd.DataFrame(mis_rows, columns=["family", "group", "n_samples", "n_sites", "mean_site_missing", "median", "p90", "p99", "max",
                                    "n_sites_zero_missing", "n_sites_gt1pct", "n_sites_gt2pct", "n_sites_gt5pct", "overall_missing_fraction"]).to_csv(
        f"{R}/missingness_by_family.tsv", sep="\t", index=False, float_format="%.5f")
    # chrX/Y counts
    xy = sites[~auto].groupby(["chrom", "family"]).size().reset_index(name="n_sites")
    xy.to_csv(f"{R}/sfs_nonautosomal_site_counts.tsv", sep="\t", index=False)
    # phased vs unphased agreement (ALL group, autosomal)
    kg = (Dg >= 1).sum(1); kp = (Dp >= 1).sum(1)
    chk = []
    for f, rmask in famsets.items():
        chk.append((f, int(rmask.sum()), int((kg[rmask] != kp[rmask]).sum()), int(np.abs(kg[rmask] - kp[rmask]).sum()),
                    int(kg[rmask].sum()), int(kp[rmask].sum()), int(sum(1 for i in np.where(rmask)[0] if ids[i] not in found_p))))
    pd.DataFrame(chk, columns=["family", "n_sites", "n_sites_k_differs", "sum_abs_diff_k", "sum_k_unphased", "sum_k_phased",
                               "n_sites_absent_from_phased_vcf"]).to_csv(f"{R}/sfs_phased_vs_unphased_check.tsv", sep="\t", index=False)
    print("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default=os.path.join(RES, "mei_sites.tsv.gz"))
    ap.add_argument("--unphased", default=GT_UNPHASED)
    ap.add_argument("--phased", default=GT_PHASED)
    ap.add_argument("--samples", default=os.path.join(WORK, "samples", "phased908.txt"))
    ap.add_argument("--labels", default=os.path.join(RES, "sample_table.tsv"))
    ap.add_argument("--res", default=RES)
    ap.add_argument("--work", default=WORK)
    main(ap.parse_args())
