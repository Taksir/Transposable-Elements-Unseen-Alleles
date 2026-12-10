#!/usr/bin/env python3
"""Task 1: sample sets, overlap matrix, sample table, shared samples by superpopulation."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

os.makedirs(RES, exist_ok=True)
lab, n_panel = load_labels()
g100, g500 = gust_samples()
hprc = [s for s in vcf_samples(HPRC) if s != "CHM13"]
sets = {
    "vienna_sniffles_1027": vcf_samples(SNIFFLES),
    "vienna_genotyped_967": vcf_samples(GT_UNPHASED),
    "vienna_phased_908": vcf_samples(GT_PHASED),
    "gustafson_100": g100,
    "gustafson_500_meta": g500,
    "hprc_r2_231": hprc,
    "kgp_panel_2504": [s for s in lab if s in set(l.split()[0] for l in open(PANEL).readlines()[1:])],
}
sets = {k: set(v) for k, v in sets.items()}
for k, v in sets.items():
    print(k, len(v))
names = list(sets)
with open(os.path.join(RES, "sample_overlap_matrix.tsv"), "w") as f:
    f.write("set\t" + "\t".join(names) + "\n")
    for a in names:
        f.write(a + "\t" + "\t".join(str(len(sets[a] & sets[b])) for b in names) + "\n")
allsamp = sorted(set().union(*sets.values()))
with open(os.path.join(RES, "sample_table.tsv"), "w") as f:
    f.write("sample\tpop\tsuper_pop\tsex\t" + "\t".join(names) + "\n")
    for s in allsamp:
        p, sp, sx = lab.get(s, ("", "", ""))
        f.write(f"{s}\t{p}\t{sp}\t{sx}\t" + "\t".join("1" if s in sets[n] else "0" for n in names) + "\n")
pairs = [("vienna_genotyped_967", "hprc_r2_231"), ("vienna_genotyped_967", "gustafson_100"), ("vienna_genotyped_967", "gustafson_500_meta")]
with open(os.path.join(RES, "shared_samples_by_superpop.tsv"), "w") as f:
    f.write("set_a\tset_b\tsuper_pop\tn_shared\n")
    for a, b in pairs:
        sh = sets[a] & sets[b]
        cnt = {}
        for s in sh:
            cnt[lab.get(s, ("", "NA", ""))[1] or "NA"] = cnt.get(lab.get(s, ("", "NA", ""))[1] or "NA", 0) + 1
        for sp in sorted(cnt):
            f.write(f"{a}\t{b}\t{sp}\t{cnt[sp]}\n")
        f.write(f"{a}\t{b}\tTOTAL\t{len(sh)}\n")
miss = sorted(s for s in sets["vienna_genotyped_967"] if s not in lab)
print("vienna967 without label:", len(miss))
# how many of the 59 not in 2504 panel get labels from the 3,202 file
nop = [s for s in sets["vienna_genotyped_967"] if s not in sets["kgp_panel_2504"]]
print("vienna967 not in panel:", len(nop), "labelled via 3202 file:", sum(s in lab for s in nop))
