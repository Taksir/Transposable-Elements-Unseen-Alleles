"""Shared code for phase 4f: site masks (flag rule), bootstrap helpers, sample sets, panel-parent table."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
W4F = os.path.join(WORK, "phase4f"); OUT4F = os.path.join(REPO, "results", "phase4f")
os.makedirs(W4F, exist_ok=True); os.makedirs(OUT4F, exist_ok=True)
FLAGS = os.path.join(REPO, "results", "phase4e", "site_quality_flags.tsv.gz")
RULES = ["off", "main", "sens"]      # flag rule: off = all sites; main = ont_only: flag_any, panel_seeded: HWE only; sens = panel_seeded: HWE or f_missing > 0.05
RNG_SEED = 20261210
PLATEAU, PLATEAU_SENS = 15, 10


def keep_mask(ids, origin, rule):
    """bool array: site kept in the catalogue under the flag rule. ids/origin aligned arrays."""
    if rule == "off":
        return np.ones(len(ids), bool)
    f = pd.read_csv(FLAGS, sep="\t").set_index("id").reindex(ids)
    hwe = f.flag_hwe.astype(bool).values; fm = f.flag_fmissing.astype(bool).values; anyf = f.flag_any.astype(bool).values
    fm05 = (f.f_missing.values > 0.05)
    ont = np.asarray(origin) == "ont_only"
    flagged = np.where(ont, anyf, hwe if rule == "main" else (hwe | fm05))
    return ~flagged


def pctile(x, lo=2.5, hi=97.5):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return (np.percentile(x, lo), np.percentile(x, hi)) if len(x) else (np.nan, np.nan)


def panel_parents():
    """DataFrame of the 78 parents of the 39 panel children in the 1KG pedigree: parent, child, in_908."""
    ps = pd.read_csv(os.path.join(REPO, "results", "phase4e", "panel_samples.tsv"), sep="\t")
    ped = pd.read_csv(PED3202, sep=r"\s+", dtype=str)
    ch = ped[ped.SampleID.isin(ps.panel_sample) & ((ped.FatherID != "0") | (ped.MotherID != "0"))]
    s908 = set(pd.read_csv(os.path.join(WORK, "mei_matrix_samples.tsv"), sep="\t")["sample"])
    rows = []
    for r in ch.itertuples():
        for role, p in (("father", r.FatherID), ("mother", r.MotherID)):
            if p != "0": rows.append(dict(parent=p, child=r.SampleID, role=role, in_908=p in s908, pop=r.Population))
    return pd.DataFrame(rows)
