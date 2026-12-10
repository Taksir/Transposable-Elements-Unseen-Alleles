"""Shared code for phase 3b: carrier matrices for the real data, flag rules, statistic vector.

Prediction target (everywhere in phase 3b): growth of the GENOTYPE SPECTRUM of this pipeline (loci called as
carried by at least one genome, dosage >= 1, in the 908 unrelated genomes), NOT growth of the latent allele count.
"""
import gzip, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
import scipy.sparse as sp
from unseen import bootstrap as BT

WORK = "/home/user/tp2/work"
FAMILIES = ["Alu", "L1", "SVA"]
GROUPS = ["ALL", "AFR", "AMR", "EAS", "EUR", "SAS"]
ORIGINS = ["all", "ont_only", "panel_seeded"]
TS = [0.1, 0.5, 1.0, 2.0, 4.0, 8.0]
FLAG_MODES = {
    "none": "no sites removed",
    "main": "ont_only: flag_any (HWE or f_missing > 0.005, as built in phase 4e); panel_seeded: HWE flag only",
    "sens005": "ont_only: flag_any; panel_seeded: HWE or f_missing > 0.005",
    "sens05": "ont_only: flag_any; panel_seeded: HWE or f_missing > 0.05 (flags no extra site: max f_missing of panel_seeded is below 0.05)",
}


def load_all():
    """Autosomal sites: dict with carrier CSR (sites x 908), family, origin, locus id, flag columns, super_pop."""
    sites = pd.read_csv(os.path.join(WORK, "mei_matrix_sites.tsv"), sep="\t", usecols=["id", "family", "autosome", "f_missing"])
    smp = pd.read_csv(os.path.join(WORK, "mei_matrix_samples.tsv"), sep="\t")
    org = pd.read_csv(os.path.join(ROOT, "results/phase1b/mei_site_origin.tsv.gz"), sep="\t", usecols=["id", "origin"])
    loc = pd.read_csv(os.path.join(ROOT, "results/phase1b/mei_locus_map_50bp.tsv.gz"), sep="\t", usecols=["id", "locus_id"])
    fl = pd.read_csv(os.path.join(ROOT, "results/phase4e/site_quality_flags.tsv.gz"), sep="\t")
    for t in (org, loc, fl):
        assert (t.id.values == sites.id.values).all()
    Z = sp.load_npz(os.path.join(WORK, "mei_dosage_sites_x_samples.npz")).tocsr()
    C = (Z >= 1).astype(np.int8).tocsr()
    C.eliminate_zeros()
    keep = (sites.autosome.values == 1) & np.isin(sites.family.values, FAMILIES)
    d = dict(family=sites.family.values, site_origin=org.origin.values, locus=loc.locus_id.values,
             flag_any=fl.flag_any.values.astype(bool), flag_hwe=fl.flag_hwe.values.astype(bool),
             f_missing=sites.f_missing.values, super_pop=smp.super_pop.values)
    # locus origin: panel_seeded if any member site (before flag removal) is panel_seeded, else ont_only
    lo = pd.Series(org.origin.values == "panel_seeded").groupby(loc.locus_id.values).transform("max").values
    d["locus_origin"] = np.where(lo, "panel_seeded", "ont_only")
    for k in list(d):
        if k != "super_pop":
            d[k] = d[k][keep]
    d["C"] = C[np.nonzero(keep)[0]]
    d["id"] = sites.id.values[keep]
    return d


def keep_mask(d, flag):
    """Boolean mask over sites kept under the flag rule (see FLAG_MODES)."""
    ont = d["site_origin"] == "ont_only"
    if flag == "none":
        return np.ones(len(ont), bool)
    if flag == "main":
        bad = np.where(ont, d["flag_any"], d["flag_hwe"])
    elif flag == "sens005":
        bad = np.where(ont, d["flag_any"], d["flag_hwe"] | (d["f_missing"] > 0.005))
    elif flag == "sens05":
        bad = np.where(ont, d["flag_any"], d["flag_hwe"] | (d["f_missing"] > 0.05))
    else:
        raise ValueError(flag)
    return ~bad


def cell_matrix(d, unit, family, origin, flag, group):
    """Binary CSR (units x genomes of the group) for one cell; units with no carrier in the group are dropped."""
    cols = np.arange(len(d["super_pop"])) if group == "ALL" else np.nonzero(d["super_pop"] == group)[0]
    uo = d["locus_origin"] if unit == "locus" else d["site_origin"]
    m = (d["family"] == family) & keep_mask(d, flag)
    if origin != "all":
        m &= uo == origin
    idx = np.nonzero(m)[0]
    M = d["C"][idx][:, cols]
    if unit == "locus":
        lab = pd.factorize(d["locus"][idx])[0]
        A = sp.csr_matrix((np.ones(len(idx), np.int8), (lab, np.arange(len(idx)))), shape=(lab.max() + 1 if len(idx) else 0, len(idx)))
        M = (A @ M).tocsr()
        M.data[:] = 1
    M = M.astype(np.int8).tocsr()
    keep = np.asarray(M.sum(1)).ravel() > 0
    return M[np.nonzero(keep)[0]]


EST_ROWS = ["gt_plain", "sgt_poisson", "sgt_binomial", "zou_lp", "gravel_lower", "gravel_upper", "gravel_mid"]
TL = ["next_genome"] + [f"t{t:g}" for t in TS]


def stat_names():
    nm = ["observed_loci"] + [f"Phi{i}" for i in range(1, 6)] + ["yield_phi1_over_n"]
    return nm + [f"{e}__{t}" for e in EST_ROWS for t in TL]


def make_stat(estimators=("gt", "zou", "gravel")):
    def stat(phi, n):
        ms = np.array([1] + [int(round(t * n)) for t in TS])
        v = {"observed_loci": float(phi[1:].sum())}
        for i in range(1, 6):
            v[f"Phi{i}"] = float(phi[i]) if i <= n else np.nan
        v["yield_phi1_over_n"] = float(phi[1]) / n
        def put(e, arr):
            for t, x in zip(TL, arr):
                v[f"{e}__{t}"] = float(x)
        if "gt" in estimators:
            r = BT.suite(phi, n, ms, estimators=("gt_plain", "sgt_poisson", "sgt_binomial"), r_list=(1,), marginal=False)
            for e in ("gt_plain", "sgt_poisson", "sgt_binomial"):
                put(e, r[(e, "U")])
        for key, ests in (("zou", ("zou_lp",)), ("gravel", ("gravel_lp",))):
            if key in estimators:
                try:
                    r = BT.suite(phi, n, ms, estimators=ests, r_list=(1,), marginal=False)
                    if key == "zou":
                        put("zou_lp", r[("zou_lp", "U")])
                    else:
                        put("gravel_lower", r[("gravel_lp_lower", "U")])
                        put("gravel_upper", r[("gravel_lp_upper", "U")])
                        put("gravel_mid", r[("gravel_lp", "U")])
                except Exception:
                    pass
        return np.array([v.get(k, np.nan) for k in stat_names()])
    return stat
