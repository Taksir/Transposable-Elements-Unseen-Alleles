#!/usr/bin/env python3
"""Phase 4f task (c), hallmarks: C cells against A cells (HPRC count 1, W200_R0.7), Alu/L1/SVA. Features from the HPRC cluster representative sequence (work/phase4c/hprc_cluster_reps.fa, inserted sequence after
prefix/suffix trimming): length d, share of Alu in 250-350 bp, poly-A/T tail (longest terminal A-run at the 3' end or T-run at the 5' start; >= 10 bp; and lenient: >= 80% A in the last 20 bp or T in the first 20 bp),
classifier probability of the called family (phase 4c classifier), share of cells with ambiguous matching flag. TSD cannot be computed: it needs the flanking reference sequence and no CHM13 FASTA is in the data
(the SVAN TSD annotation exists only for catalogue sites). Tests: Fisher exact (shares), Mann-Whitney (length, p). Also C cells with and without a strong raw call (phase4f_c_rawcalls.py)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4f_lib import *
from scipy.stats import fisher_exact, mannwhitneyu
from phase4b_lib import wilson
cells = pd.read_csv(os.path.join(W4F, "rawcalls_cells.tsv.gz"), sep="\t", keep_default_na=False)
cells = cells[cells.group.isin(["A", "C"])]
H = pd.read_csv(os.path.join(WORK, "phase4c", "hprc_clusters.tsv.gz"), sep="\t", dtype={"chrom": str, "states41": str}); H["cid"] = np.arange(len(H))
seqs = {}
cur = None
for line in open(os.path.join(WORK, "phase4c", "hprc_cluster_reps.fa")):
    if line.startswith(">"): cur = int(line[1:].split("|")[0]); seqs[cur] = []
    else: seqs[cur].append(line.strip())
seqs = {k: "".join(v).upper() for k, v in seqs.items()}


def run(s, ch):
    n = 0
    for c in reversed(s):
        if c == ch: n += 1
        else: break
    return n


def feat(s):
    a3 = run(s, "A"); t5 = run(s[::-1], "T")
    l3 = s[-20:].count("A") / max(len(s[-20:]), 1); l5 = s[:20].count("T") / max(len(s[:20]), 1)
    return max(a3, t5), int(max(l3, l5) >= 0.8)


F = pd.DataFrame([(c,) + feat(seqs[c]) for c in cells.cid.unique()], columns=["cid", "tail_run", "tail_lenient"]).set_index("cid")
cells = cells.join(F, on="cid").merge(H[["cid", "p_Alu", "p_L1", "p_SVA", "lv_max", "n_members"]], on="cid")
cells["p_family"] = np.where(cells.family == "Alu", cells.p_Alu, np.where(cells.family == "L1", cells.p_L1, cells.p_SVA))
cells["tail10"] = (cells.tail_run >= 10).astype(int); cells["len_alu_window"] = ((cells.d >= 250) & (cells.d <= 350)).astype(int); cells["len_lt200"] = (cells.d < 200).astype(int)
cells["nested_lv_gt0"] = (cells.lv_max > 0).astype(int)
cells.to_csv(os.path.join(W4F, "hallmark_cells.tsv.gz"), sep="\t", index=False)
rows = []
for sset, mask in (("plateau>=10", cells.depth_proxy >= 10), ("all41", cells.depth_proxy >= 0)):
    for fam in FAMILIES:
        for grpname, ga, gb in (("C_vs_A", cells[mask & (cells.family == fam) & (cells.group == "C")], cells[mask & (cells.family == fam) & (cells.group == "A")]),
                                ("C_rawcall_vs_C_no_rawcall", cells[mask & (cells.family == fam) & (cells.group == "C") & (cells.strong_union == 1)], cells[mask & (cells.family == fam) & (cells.group == "C") & (cells.strong_union == 0)])):
            for feature in ("tail10", "tail_lenient", "len_alu_window", "len_lt200", "nested_lv_gt0"):
                if feature == "len_alu_window" and fam != "Alu": continue
                xa, na, xb, nb = int(ga[feature].sum()), len(ga), int(gb[feature].sum()), len(gb)
                if na == 0 or nb == 0: continue
                p = fisher_exact([[xa, na - xa], [xb, nb - xb]])[1]
                rows.append(dict(sample_set=sset, family=fam, comparison=grpname, feature=feature, n_first=na, share_first=xa / na, first_lo=wilson(xa, na)[0], first_hi=wilson(xa, na)[1],
                                 n_second=nb, share_second=xb / nb, second_lo=wilson(xb, nb)[0], second_hi=wilson(xb, nb)[1], fisher_p=p))
            for feature in ("d", "tail_run", "p_family"):
                if len(ga) < 2 or len(gb) < 2: continue
                rows.append(dict(sample_set=sset, family=fam, comparison=grpname, feature=feature + "_median", n_first=len(ga), share_first=float(ga[feature].median()), n_second=len(gb), share_second=float(gb[feature].median()),
                                 fisher_p=mannwhitneyu(ga[feature], gb[feature]).pvalue))
R = pd.DataFrame(rows).rename(columns={"share_first": "value_first", "share_second": "value_second"})
R.to_csv(os.path.join(OUT4F, "c_hallmarks_C_vs_A.tsv"), sep="\t", index=False)
print(R[R.sample_set == "plateau>=10"].to_string())
