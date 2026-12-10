#!/usr/bin/env python3
"""Phase 1b task B: catalogue origin of each MEI site (panel_seeded vs ont_only).

Source: giggles-panel-biallelic.vcf.gz. Join key: INFO/ID of the panel record == ID of the final VCF record.
Named assemblies = the 44 non-path sample columns; pseudohaplotype paths = columns containing 'path'.
Label from INFO (when the panel record has HPRC_AC; 7,256 sites lack it, then genotype label is used):  panel_seeded if HPRC_AC > 0 ; ont_only if HPRC_AC == 0 (PSEUDO_AC > 0).
Check: same label rebuilt from the panel genotypes (any ALT allele in a named column).
"""
import os, sys, subprocess, gzip
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

R1B = os.path.join(REPO, "results", "phase1b")
os.makedirs(R1B, exist_ok=True)
PANEL_VCF = os.path.join(VIENNA, "giggles-panel-biallelic.vcf.gz")

sites = pd.read_csv(os.path.join(RES, "mei_sites.tsv.gz"), sep="\t", dtype={"chrom": str})
want = dict(zip(sites["id"], sites["family"]))
cols = vcf_samples(PANEL_VCF)
is_path = np.array(["path" in c for c in cols])
print("panel columns", len(cols), "named", int((~is_path).sum()), "paths", int(is_path.sum()), flush=True)

fmt = "%INFO/ID\t%INFO/HPRC_AC\t%INFO/PSEUDO_AC\t%INFO/HPRC_NS\t%INFO/PSEUDO_NS\t%INFO/AC[\t%GT]\n"
p = subprocess.Popen(["bcftools", "query", "-f", fmt, PANEL_VCF], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
recs = {}
n_all = 0
def alts(t):
    return sum(1 for a in t.replace("|", "/").split("/") if a not in ("0", "."))
for line in p.stdout:
    n_all += 1
    f = line.rstrip("\n").split("\t")
    ids = f[0]
    if ids not in want:
        continue
    gts = f[6:]
    named = sum(alts(t) for t, ip in zip(gts, is_path) if not ip)
    path = sum(alts(t) for t, ip in zip(gts, is_path) if ip)
    recs[ids] = (f[1], f[2], f[3], f[4], f[5], named, path)
if p.wait() != 0:
    raise SystemExit("bcftools failed")
print("panel records", n_all, "MEI ids found in panel", len(recs), flush=True)

def num(x):
    return np.nan if x in (".", "") else float(x)
rows = []
for i, fam in zip(sites["id"], sites["family"]):
    r = recs.get(i)
    if r is None:
        rows.append((i, fam, "not_in_panel", np.nan, np.nan, np.nan, np.nan, np.nan, np.nan))
    else:
        rows.append((i, fam, None, num(r[0]), num(r[1]), num(r[2]), num(r[3]), r[5], r[6]))
d = pd.DataFrame(rows, columns=["id", "family", "origin", "hprc_ac", "pseudo_ac", "hprc_ns", "pseudo_ns", "gt_named_alt", "gt_path_alt"])
m = d["origin"].isna()
d.loc[m & (d.hprc_ac > 0), "origin"] = "panel_seeded"
d.loc[m & (d.hprc_ac == 0), "origin"] = "ont_only"
d.loc[d["origin"].isna(), "origin"] = "unlabelled"
d["info_origin"] = d["origin"]
d["gt_origin"] = np.where(d.origin == "not_in_panel", "not_in_panel", np.where(d.gt_named_alt > 0, "panel_seeded", "ont_only"))
# final label: INFO HPRC_AC when the panel record carries it; otherwise the panel genotype label (origin_source says which)
d["origin_source"] = np.where(d.info_origin == "unlabelled", "panel_genotypes", "INFO_HPRC_AC")
d.loc[d.info_origin == "unlabelled", "origin"] = d.loc[d.info_origin == "unlabelled", "gt_origin"]
d["info_gt_agree"] = np.where(d.info_origin == "unlabelled", np.nan, (d.info_origin == d.gt_origin).astype(float))
d["ac_check_info_eq_gt"] = np.where(d.info_origin == "unlabelled", np.nan, ((d.hprc_ac == d.gt_named_alt) & (d.pseudo_ac == d.gt_path_alt)).astype(float))
d.to_csv(os.path.join(R1B, "mei_site_origin.tsv.gz"), sep="\t", index=False)
d["hprc_ac_eq_named_alt"] = np.where(d.info_origin == "unlabelled", np.nan, (d.hprc_ac == d.gt_named_alt).astype(float))

oc2 = d.groupby(["family", "origin", "origin_source"]).agg(n_sites=("id", "size"), info_gt_agree=("info_gt_agree", "sum"), n_with_info=("info_gt_agree", "count"), hprc_ac_eq_named_alt=("hprc_ac_eq_named_alt", "sum"),
        ac_equal_gt=("ac_check_info_eq_gt", "sum"), median_hprc_ns=("hprc_ns", "median"), median_pseudo_ns=("pseudo_ns", "median")).reset_index()
tot = d.groupby(["origin", "origin_source"]).agg(n_sites=("id", "size"), info_gt_agree=("info_gt_agree", "sum"), n_with_info=("info_gt_agree", "count"), hprc_ac_eq_named_alt=("hprc_ac_eq_named_alt", "sum"), ac_equal_gt=("ac_check_info_eq_gt", "sum")).reset_index()
tot.insert(0, "family", "all")
pd.concat([oc2, tot]).to_csv(os.path.join(R1B, "origin_counts.tsv"), sep="\t", index=False)
print(pd.concat([oc2, tot]).to_string())
# cross-tab of INFO vs genotype label
print(pd.crosstab(d.info_origin, d.gt_origin))
d[d.info_gt_agree == 0].to_csv(os.path.join(R1B, "mei_site_origin_disagreements.tsv"), sep="\t", index=False)

# incidence spectra by origin x family x group
import sfs_lib
from scipy import sparse
D = sparse.load_npz(os.path.join(WORK, "mei_dosage_sites_x_samples.npz")).toarray()
ms = pd.read_csv(os.path.join(WORK, "mei_matrix_sites.tsv"), sep="\t", dtype={"chrom": str})
sm = pd.read_csv(os.path.join(WORK, "mei_matrix_samples.tsv"), sep="\t")
assert list(ms["id"]) == list(d["id"])
sp = sm["super_pop"].values
auto = ms["autosome"].values == 1
rows = []
for orig in ["panel_seeded", "ont_only"]:
    om = (d["origin"].values == orig) & auto
    if om.sum() == 0:
        continue
    for f in FAMILIES + ["all"]:
        fm = om & ((d["family"].values == f) if f != "all" else True)
        for g in ["ALL"] + SUPERPOPS:
            cm = np.ones(len(sp), bool) if g == "ALL" else sp == g
            sub = D[np.ix_(fm, cm)]
            for k, c in enumerate(sfs_lib.incidence_spectrum(sub)):
                rows.append((orig, f, g, int(cm.sum()), k, int(c)))
pd.DataFrame(rows, columns=["origin", "family", "group", "n_samples", "k", "n_sites"]).to_csv(os.path.join(R1B, "sfs_incidence_by_origin.tsv"), sep="\t", index=False)
print("done")
