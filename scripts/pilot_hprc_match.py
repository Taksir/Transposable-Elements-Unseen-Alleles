#!/usr/bin/env python3
"""Task 5: chr20-22 pilot (Vienna final VCF is in CHM13 coordinates -> HPRC r2 CHM13 wave VCF used for matching;
Sniffles is hg38 -> Vienna sites are point-lifted CHM13->hg38 with the T2T chain) for capture-recapture feasibility between Vienna MEI genotypes and HPRC r2 insertions.

Match rule: HPRC insertion allele (len(ALT)-len(REF) >= 50) within +/-50 bp of the Vienna MEI POS and
min/max length ratio >= 0.7 (Vienna length = len(ALT)-len(REF)). Output: results/phase1/pilot_hprc_match.tsv
(long format: section, family, stratum, metric, value)."""
import os, sys, subprocess, bisect, collections
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import sfs_lib
from liftover import Chain

CHROMS = ["chr20", "chr21", "chr22"]
WIN, RATIO, MINLEN = 50, 0.7, 50
PANEL_VCF = os.path.join(VIENNA, "giggles-panel-biallelic.vcf.gz")
out_rows = []


def add(section, family, stratum, metric, value):
    out_rows.append((section, family, stratum, metric, value))


def bq(args, vcf, fmt):
    p = subprocess.Popen(["bcftools", "query"] + args + ["-f", fmt, vcf], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    for line in p.stdout:
        yield line.rstrip("\n").split("\t")
    p.stdout.close()
    assert p.wait() == 0, "bcftools failed"


def ratio(a, b):
    a, b = abs(a), abs(b)
    return min(a, b) / max(a, b) if max(a, b) > 0 else 0.0


st = pd.read_csv(os.path.join(RES, "sample_table.tsv"), sep="\t")
shared = sorted(st[(st.vienna_genotyped_967 == 1) & (st.hprc_r2_231 == 1)]["sample"])
print("shared samples:", len(shared))
panel_hdr = vcf_samples(PANEL_VCF)
import re
panel44 = {s for s in panel_hdr if re.fullmatch(r"(HG|NA)\d+", s)}  # named assemblies; other columns are pseudohaplotype paths
in44 = np.array([s in panel44 for s in shared])
add("samples", "all", "all", "n_shared_samples", len(shared))
add("samples", "all", "all", "n_assembly_samples_in_vienna_giggles_panel_header", len(panel44))
add("samples", "all", "all", "n_panel_assemblies_in_vienna_genotyped_967", len(panel44 & set(st[st.vienna_genotyped_967 == 1]["sample"])))
add("samples", "all", "all", "n_panel_assemblies_in_hprc_r2_231", len(panel44 & set(st[st.hprc_r2_231 == 1]["sample"])))
add("samples", "all", "all", "n_shared_in_vienna_panel_assemblies", int(in44.sum()))
add("samples", "all", "all", "n_shared_not_in_vienna_panel_assemblies", int((~in44).sum()))
strata = {"all_shared": np.ones(len(shared), bool), "not_in_panel_assemblies": ~in44, "in_panel_assemblies": in44}

# Vienna MEI sites
mei = pd.read_csv(os.path.join(RES, "mei_sites.tsv.gz"), sep="\t", dtype={"chrom": str})
mei = mei[mei.chrom.isin(CHROMS)].reset_index(drop=True)
print("MEI sites on chr20-22:", len(mei))
D, found = sfs_lib.load_dosage(GT_UNPHASED, mei["id"].tolist(), shared)
assert len(found) == len(mei)
# panel HPRC_AC for these sites
hac = {}
# panel VCF has no index: full scan, keep chr20-22 records
for r in bq([], PANEL_VCF, "%CHROM\t%INFO/ID\t%INFO/HPRC_AC\t%INFO/HPRC_NS\t%INFO/CONFLICT\n"):
    if r[0] in CHROMS:
        hac[r[1]] = (r[2], r[3], r[4])
mei["hprc_ac_panel"] = [int(hac[i][0]) if i in hac and hac[i][0] not in (".", "") else -1 for i in mei["id"]]
mei["conflict"] = [(hac.get(i, ("", "", "."))[2] != ".") for i in mei["id"]]

# Vienna insertion records (any), chr20-22
vins = collections.defaultdict(list)
for r in bq(["-r", ",".join(CHROMS)], GT_UNPHASED, "%CHROM\t%POS\t%ID\t%REF\t%ALT\n"):
    cls = r[2].split("-")[2]
    d = len(r[4]) - len(r[3])
    if (cls == "INS") or (cls == "COMPLEX" and d > 0):
        vins[r[0]].append((int(r[1]), d))
for c in vins:
    vins[c].sort()

# HPRC insertion alleles
hdr = vcf_samples(HPRC_CHM13)
cols = np.array([hdr.index(s) for s in shared])
alleles = collections.defaultdict(list)   # chrom -> list of (pos, len, status array)
n_rec = n_alleles = 0
def hap_status(tok, a):
    haps = tok.replace("/", "|").split("|")
    if str(a) in haps:
        return 1
    if "." in haps:
        return -1
    return 0
p = subprocess.Popen(["bcftools", "query", "-r", ",".join(CHROMS), "-f", "%CHROM\t%POS\t%REF\t%ALT[\t%GT]\n", HPRC_CHM13],
                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
for line in p.stdout:
    head = line.split("\t", 4)
    n_rec += 1
    ref, alts = head[2], head[3].split(",")
    sel = [(i + 1, len(a) - len(ref)) for i, a in enumerate(alts) if len(a) - len(ref) >= MINLEN and a[0] not in "<*."]
    if not sel:
        continue
    toks = line.rstrip("\n").split("\t")[4:]
    for a, d in sel:
        st_arr = np.array([hap_status(toks[c], a) for c in cols], dtype=np.int8)
        alleles[head[0]].append((int(head[1]), d, st_arr))
        n_alleles += 1
p.stdout.close(); assert p.wait() == 0
for c in alleles:
    alleles[c].sort(key=lambda x: x[0])
print("HPRC records scanned:", n_rec, "insertion alleles >=50bp:", n_alleles, flush=True)
add("hprc", "all", "all", "n_records_scanned_chr20_22", n_rec)
add("hprc", "all", "all", "n_insertion_alleles_ge50bp", n_alleles)
add("hprc", "all", "all", "n_insertion_alleles_ge50bp_with_shared_carrier", sum(1 for c in alleles for x in alleles[c] if (x[2] == 1).any()))

apos = {c: [x[0] for x in alleles[c]] for c in alleles}
matched_alleles = set()
vienna_has_match = collections.defaultdict(bool)
Hst = np.zeros((len(mei), len(shared)), dtype=np.int8)   # HPRC status per matched site; only valid where matched
matched = np.zeros(len(mei), bool)
site_alleles = {}
for i, r in mei.iterrows():
    L = alleles.get(r.chrom, [])
    P = apos.get(r.chrom, [])
    lo = bisect.bisect_left(P, r.pos - WIN); hi = bisect.bisect_right(P, r.pos + WIN)
    hits = [j for j in range(lo, hi) if ratio(L[j][1], r.alt_minus_ref) >= RATIO]
    if hits:
        matched[i] = True
        arr = np.stack([L[j][2] for j in hits])
        h = np.where((arr == 1).any(0), 1, np.where((arr == -1).any(0), -1, 0))
        Hst[i] = h
        for j in hits:
            matched_alleles.add((r.chrom, j))
        site_alleles[i] = len(hits)

# 2x2 tables
def tab(fam_mask_fn):
    pass
fams = FAMILIES + ["all"]
for fam in fams:
    fm = (mei.family == fam).values if fam != "all" else np.ones(len(mei), bool)
    add("sites", fam, "all", "n_vienna_mei_sites_chr20_22", int(fm.sum()))
    add("sites", fam, "all", "n_matched_to_hprc_allele", int((fm & matched).sum()))
    add("sites", fam, "all", "n_matched_with_panel_hprc_ac_gt0", int((fm & matched & (mei.hprc_ac_panel > 0).values).sum()))
    add("sites", fam, "all", "n_unmatched", int((fm & ~matched).sum()))
    carrier_any = (D >= 1).any(1)
    add("sites", fam, "all", "n_unmatched_with_vienna_carrier_in_shared", int((fm & ~matched & carrier_any).sum()))
    add("sites", fam, "all", "n_unmatched_with_vienna_carrier_in_shared_not_in_panel_assemblies",
        int((fm & ~matched & (D[:, ~in44] >= 1).any(1)).sum()))
    for sname, smask in strata.items():
        idx = np.where(fm & matched)[0]
        d = D[np.ix_(idx, np.where(smask)[0])]; h = Hst[np.ix_(idx, np.where(smask)[0])]
        c = collections.OrderedDict()
        c["pairs_total"] = d.size
        c["hprc_missing"] = int((h == -1).sum())
        c["vienna_missing_hprc_called"] = int(((d == -1) & (h != -1)).sum())
        ok = (d != -1) & (h != -1)
        for hn, hv in (("hprcYes", 1), ("hprcNo", 0)):
            for vn, vc in (("viennaYes", d >= 1), ("viennaNo", d == 0)):
                c[f"{vn}_{hn}"] = int((ok & (h == hv) & vc).sum())
        c["hprcYes_vienna_het"] = int((ok & (h == 1) & (d == 1)).sum())
        c["hprcYes_vienna_hom"] = int((ok & (h == 1) & (d == 2)).sum())
        for k, v in c.items():
            add("2x2_genotyped", fam, sname, k, int(v))
        den = c["viennaYes_hprcYes"] + c["viennaNo_hprcYes"]
        add("2x2_genotyped", fam, sname, "derived_sens_P_vienna_carrier_given_hprc_carrier", round(c["viennaYes_hprcYes"] / den, 4) if den else "NA")
        den2 = c["viennaYes_hprcYes"] + c["viennaYes_hprcNo"]
        add("2x2_genotyped", fam, sname, "derived_P_hprc_carrier_given_vienna_carrier", round(c["viennaYes_hprcYes"] / den2, 4) if den2 else "NA")

# Sniffles discovery view
sn_hdr = vcf_samples(SNIFFLES)
scols = np.array([sn_hdr.index(s) for s in shared])
sniff = collections.defaultdict(list)   # chrom -> list of (pos, len, filter, dv array, nonref array)
for r in bq(["-r", ",".join(CHROMS), "-i", 'INFO/SVTYPE="INS"'], SNIFFLES, "%CHROM\t%POS\t%FILTER\t%INFO/SVLEN[\t%GT:%DV]\n"):
    toks = r[4:]
    dv = np.zeros(len(scols), dtype=np.int32); nr = np.zeros(len(scols), dtype=bool)
    for k, c in enumerate(scols):
        g, _, v = toks[c].partition(":")
        dv[k] = int(v) if v not in (".", "") else 0
        nr[k] = "1" in g
    sniff[r[0]].append((int(r[1]), abs(int(r[3])) if r[3] not in (".", "") else 0, r[2], dv, nr))
for c in sniff:
    sniff[c].sort(key=lambda x: x[0])
sp = {c: [x[0] for x in sniff[c]] for c in sniff}
add("sniffles", "all", "all", "n_ins_records_hg38_chr20_22", sum(len(v) for v in sniff.values()))
add("sniffles", "all", "all", "n_matched_sites_without_hg38_liftover", int((matched & mei.hg38_pos.isna().values).sum()))
sn = {}
for i, r in mei.iterrows():
    if not matched[i]:
        continue
    if pd.isna(r.hg38_pos):
        for variant in ("anyfilter", "passonly"):
            sn[(i, variant, "dv")] = np.zeros(len(shared), bool); sn[(i, variant, "gt")] = np.zeros(len(shared), bool); sn[(i, variant, "rec")] = False
        continue
    L = sniff.get(r.hg38_chrom, []); P = sp.get(r.hg38_chrom, [])
    lo = bisect.bisect_left(P, r.hg38_pos - WIN); hi = bisect.bisect_right(P, r.hg38_pos + WIN)
    hits = [L[j] for j in range(lo, hi) if ratio(L[j][1], r.alt_minus_ref) >= RATIO]
    for variant, f in (("anyfilter", lambda x: True), ("passonly", lambda x: x[2] == "PASS")):
        hh = [x for x in hits if f(x)]
        sn[(i, variant, "dv")] = (np.max([x[3] for x in hh], axis=0) >= 1) if hh else np.zeros(len(shared), bool)
        sn[(i, variant, "gt")] = (np.any([x[4] for x in hh], axis=0)) if hh else np.zeros(len(shared), bool)
        sn[(i, variant, "rec")] = bool(hh)
for fam in fams:
    fm = (mei.family == fam).values if fam != "all" else np.ones(len(mei), bool)
    idx = np.where(fm & matched)[0]
    for sname, smask in strata.items():
        cs = np.where(smask)[0]
        h = Hst[np.ix_(idx, cs)]; d = D[np.ix_(idx, cs)]
        yes = h == 1
        add("sniffles_discovery", fam, sname, "hprcYes_cells", int(yes.sum()))
        add("sniffles_discovery", fam, sname, "hprcYes_cells_vienna_genotype_carrier", int((yes & (d >= 1)).sum()))
        for variant in ("anyfilter", "passonly"):
            for crit in ("dv", "gt"):
                S = np.array([sn[(i, variant, crit)][cs] for i in idx]) if len(idx) else np.zeros((0, len(cs)), bool)
                n1 = int((yes & S).sum()); n = int(yes.sum())
                add("sniffles_discovery", fam, sname, f"{variant}_{crit}_detected", n1)
                add("sniffles_discovery", fam, sname, f"derived_sens_{variant}_{crit}", round(n1 / n, 4) if n else "NA")
                # joint with Vienna genotyped
                add("sniffles_discovery", fam, sname, f"{variant}_{crit}_detected_and_vienna_carrier", int((yes & S & (d >= 1)).sum()))
                add("sniffles_discovery", fam, sname, f"{variant}_{crit}_detected_and_vienna_noncarrier", int((yes & S & (d == 0)).sum()))
                add("sniffles_discovery", fam, sname, f"{variant}_{crit}_notdetected_and_vienna_carrier", int((yes & ~S & (d >= 1)).sum()))
                add("sniffles_discovery", fam, sname, f"{variant}_{crit}_notdetected_and_vienna_noncarrier", int((yes & ~S & (d == 0)).sum()))

# HPRC alleles carried by shared samples with no Vienna MEI site match
un = []
for c in alleles:
    for j, (pos, d, s) in enumerate(alleles[c]):
        if (s == 1).any() and (c, j) not in matched_alleles:
            un.append((c, pos, d, s))
def near_any(c, pos, d, minlen):
    V = [x for x in vins.get(c, []) if x[1] >= minlen]
    P = [x[0] for x in V]
    lo = bisect.bisect_left(P, pos - WIN); hi = bisect.bisect_right(P, pos + WIN)
    return hi > lo
for sname, smask in strata.items():
    sub = [x for x in un if (x[3][smask] == 1).any()]
    add("hprc_unmatched", "all", sname, "n_hprc_ge50_ins_alleles_carried_without_vienna_mei_match", len(sub))
    add("hprc_unmatched", "all", sname, "of_which_within50bp_of_any_vienna_insertion_record_len_ge1", sum(near_any(x[0], x[1], x[2], 1) for x in sub))
    add("hprc_unmatched", "all", sname, "of_which_within50bp_of_vienna_insertion_record_len_ge50", sum(near_any(x[0], x[1], x[2], 50) for x in sub))
    add("hprc_unmatched", "all", sname, "of_which_no_vienna_insertion_record_within50bp", sum(not near_any(x[0], x[1], x[2], 1) for x in sub))
add("notes", "all", "all", "vienna_conflict_flag_in_panel_for_matched_sites", int((mei.conflict & matched).sum()))

df = pd.DataFrame(out_rows, columns=["section", "family", "stratum", "metric", "value"])
df.to_csv(os.path.join(RES, "pilot_hprc_match.tsv"), sep="\t", index=False)
mei.assign(matched=matched, n_hprc_alleles=[site_alleles.get(i, 0) for i in range(len(mei))])[
    ["id", "chrom", "pos", "family", "alt_minus_ref", "hprc_ac_panel", "matched", "n_hprc_alleles"]].to_csv(
    os.path.join(WORK, "pilot_site_matches.tsv"), sep="\t", index=False)
print(df.to_string())
