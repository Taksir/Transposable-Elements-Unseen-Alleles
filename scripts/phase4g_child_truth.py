#!/usr/bin/env python3
"""Phase 4g task 4: truth side of the parent-design a term. Truth genomes = HPRC r2 assemblies of the panel children whose parents are in the 908 (and in HPRC r2).
Cells = (child, HPRC r2 cluster of phase 4c carried on exactly one haplotype, other haplotype 0 = het; autosomal; MEI-classified family) by HPRC allele count (AC231): 1, 2-5, 6-20, >20.
Matching to the catalogue: W200_R0.7 as in 4c, over ALL catalogue sites (both origins). Status: C = no catalogue site; P = a matched site with origin panel_seeded; O = matched sites, all ont_only.
Also: 'parent_carries' = a parent of the child in the 908 carries (dosage >= 1) a matched site (the parent genotype in the 908; A/B of the 4c split with the parent as the genotyped sample).
Year-1 panel check: 'panel_child_carries' = the panel VCF giggles-panel-biallelic.vcf.gz has an insertion record (>= 50 bp) within 200 bp, length ratio >= 0.7, where the child's GT carries ALT.
Panel coordinates are checked against the catalogue (CHM13) in panel_coordinate_check.tsv. Intervals: Wilson on cells and percentile bootstrap over children (2,000)."""
import os, sys, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4g_lib import *
from phase4b_lib import load_all, wilson
C = pd.read_pickle(os.path.join(W4G, "child_clusters.pkl"))
children = open(os.path.join(W4G, "children.txt")).read().split()
pp = panel_parents(); pp = pp[pp.in_908 & pp.child.isin(children)]
parents_of = {c: sorted(g.parent) for c, g in pp.groupby("child")}
sites, s967, in908, G = load_all(); ix = {s: i for i, s in enumerate(s967)}
# ---- panel records
out = os.path.join(W4G, "panel_ins_children.tsv")
if not os.path.exists(out):
    subprocess.run(f"bcftools query -S {os.path.join(W4G, 'children.txt')} -i 'strlen(ALT)-strlen(REF)>=50' -f '%CHROM\\t%POS\\t%ID\\t%REF\\t%ALT\\t%INFO/AC\\t%INFO/HPRC_AC[\\t%GT]\\n' {PANEL_BI} | awk -F'\\t' '{{print $1\"\\t\"$2\"\\t\"$3\"\\t\"length($5)-length($4)\"\\t\"$6\"\\t\"$7\"\\t\"$8; for(i=9;i<=NF;i++) printf \"\"; }}' > /dev/null", shell=True)
    # simple python parse instead (keeps GT columns)
    rows = []
    p = subprocess.Popen(["bcftools", "query", "-S", os.path.join(W4G, "children.txt"), "-i", "strlen(ALT)-strlen(REF)>=50", "-f", "%CHROM\t%POS\t%ID\t%REF\t%ALT\t%INFO/AC\t%INFO/HPRC_AC[\t%GT]\n", PANEL_BI], stdout=subprocess.PIPE, text=True)
    with open(out, "w") as fo:
        for line in p.stdout:
            t = line.rstrip("\n").split("\t")
            fo.write("\t".join([t[0], t[1], t[2], str(len(t[4]) - len(t[3])), t[5], t[6], "".join("1" if "1" in g else ("0" if g in ("0|0", "0/0") else "9") for g in t[7:])]) + "\n")
P = pd.read_csv(out, sep="\t", header=None, names=["chrom", "pos", "id", "d", "ac", "hprc_ac", "child_carry"], dtype={"chrom": str, "child_carry": str})
print("panel insertion records", len(P), flush=True)
Pc = {c: g.reset_index(drop=True) for c, g in P.groupby("chrom")}
pcarry = {c: np.array([list(s) for s in g.child_carry]) == "1" for c, g in Pc.items()}
# ---- coordinate check: share of catalogue sites with a panel insertion record within 200 bp (CHM13 coordinates assumed), by origin
rows = []; bysite = {c: g for c, g in sites.reset_index().groupby("chrom")}
rng = np.random.default_rng(RNG_SEED)
for og in ("panel_seeded", "ont_only"):
    s = sites[(sites.origin == og) & sites.chrom.str.match(r"chr\d+$")].sample(3000, random_state=1)
    hit = 0; hit_shift = 0
    for r in s.itertuples():
        g = Pc.get(r.chrom)
        if g is None: continue
        l = g.d.values.astype(float); ok = (np.abs(g.pos.values - r.pos) <= 200) & (np.minimum(l, r.alt_minus_ref) / np.maximum(l, r.alt_minus_ref) >= 0.7)
        hit += int(ok.any())
        ok2 = (np.abs(g.pos.values - (r.pos + 1_000_000)) <= 200) & (np.minimum(l, r.alt_minus_ref) / np.maximum(l, r.alt_minus_ref) >= 0.7)
        hit_shift += int(ok2.any())
    rows.append(dict(origin=og, n_sites=len(s), with_panel_record_200bp=hit, share=hit / len(s), control_shifted_1Mb=hit_shift, control_share=hit_shift / len(s)))
pd.DataFrame(rows).to_csv(os.path.join(OUT4G, "panel_coordinate_check.tsv"), sep="\t", index=False); print(pd.DataFrame(rows), flush=True)
# ---- cells
ac = C.ac231.values; accl = np.where(ac == 1, "1", np.where(ac <= 5, "2-5", np.where(ac <= 20, "6-20", ">20")))
keep = (C.family.values != "other") & C.chrom.str.match(r"chr\d+$").values
st = np.array([list(s) for s in C.child_states]).reshape(len(C), len(children), 2)
het = ((st[:, :, 0] == "1") & (st[:, :, 1] == "0")) | ((st[:, :, 0] == "0") & (st[:, :, 1] == "1"))
rows = []
for i in np.where(keep & het.any(1))[0]:
    r = C.iloc[i]; sg = bysite.get(r.chrom); ms = []
    if sg is not None:
        m = np.abs(sg.pos.values - r.pos) <= 200
        if m.any():
            sub = sg[m]; l = sub.alt_minus_ref.values.astype(float); ms = sub.index[np.minimum(l, r.d) / np.maximum(l, r.d) >= 0.7].tolist()
    og = set(sites.origin.values[ms]) if ms else set()
    pg = Pc.get(r.chrom); pnear = None
    if pg is not None:
        l = pg.d.values.astype(float); pnear = np.where((np.abs(pg.pos.values - r.pos) <= 200) & (np.minimum(l, r.d) / np.maximum(l, r.d) >= 0.7))[0]
    for j in np.where(het[i])[0]:
        ch = children[j]
        pcar = int(len(pnear) > 0 and pcarry[r.chrom][pnear, j].any()) if pnear is not None else 0
        parent_carries = 0
        if ms:
            for pr in parents_of[ch]:
                if (G[ms, ix[pr]] >= 1).any(): parent_carries = 1
        rows.append((ch, i, r.chrom, int(r.pos), int(r.d), r.family, accl[i], int(ac[i]), "C" if not ms else ("P" if "panel_seeded" in og else "O"), len(ms), parent_carries, pcar, int(r.lv_max > 0 or r.n_members > 1)))
T = pd.DataFrame(rows, columns=["child", "cluster", "chrom", "pos", "d", "family", "ac_class", "ac231", "status", "n_match", "parent_carries", "panel_child_carries", "ambiguous_cluster"])
T.to_csv(os.path.join(W4G, "child_truth_cells.tsv.gz"), sep="\t", index=False)
print(T.groupby(["family", "ac_class", "status"]).size().unstack(fill_value=0), flush=True)
# ---- summary
out = []
for fam in FAMILIES + ["all"]:
    for acl in ["1", "2-5", "6-20", ">20"]:
        for strat in ("all", "panel_child_carries=1", "panel_child_carries=0", "parent_carries=1", "excl_ambiguous"):
            d = T[(T.ac_class == acl) & ((T.family == fam) if fam != "all" else True)]
            if strat == "panel_child_carries=1": d = d[d.panel_child_carries == 1]
            elif strat == "panel_child_carries=0": d = d[d.panel_child_carries == 0]
            elif strat == "parent_carries=1": d = d[d.parent_carries == 1]
            elif strat == "excl_ambiguous": d = d[d.ambiguous_cluster == 0]
            n = len(d)
            if n == 0: continue
            per = d.groupby("child").agg(n=("status", "size"), c=("status", lambda s: (s == "C").sum()), notp=("status", lambda s: (s != "P").sum()), o=("status", lambda s: (s == "O").sum()))
            r = dict(family=fam, ac_class=acl, stratum=strat, n_cells=n, n_children=len(per), n_C=int((d.status == "C").sum()), n_O_only_ont=int((d.status == "O").sum()), n_P=int((d.status == "P").sum()))
            for key, col in (("C_share", "c"), ("notP_share", "notp"), ("O_share", "o")):
                x = int(per[col].sum()); lo, hi = wilson(x, n); b = []
                for _ in range(2000):
                    s = per.iloc[rng.integers(0, len(per), len(per))]; b.append(s[col].sum() / s["n"].sum())
                r.update({key: x / n, key + "_wilson_lo": lo, key + "_wilson_hi": hi, key + "_child_boot_lo": pctile(b)[0], key + "_child_boot_hi": pctile(b)[1]})
            out.append(r)
S = pd.DataFrame(out); S.to_csv(os.path.join(OUT4G, "child_truth_C_share.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250)
print(S[S.stratum.isin(["all", "panel_child_carries=1"])][["family", "ac_class", "stratum", "n_cells", "n_children", "n_C", "n_O_only_ont", "n_P", "C_share", "C_share_wilson_lo", "C_share_wilson_hi", "notP_share", "notP_share_wilson_lo", "notP_share_wilson_hi"]].round(3).to_string())
