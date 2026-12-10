#!/usr/bin/env python3
"""Phase 4g correction of task 4. A child allele inherited from a parent OUTSIDE the cohort with no other cohort carrier has AC = 0 in the 967: a correct absence, not a loss.
(1) children_parents_pedigree.tsv: the 25 panel children (parents in 908 and child in HPRC r2) with father/mother, in 908, in 967 (pedigree PED3202).
(2) Child-assembly cells of phase4g_child_truth.py (HPRC count 1 and 2-5), C share and stage of loss (as loss_stage_child_C_cells.tsv) for strata: both parents in 908 (8 children), one parent in 908 (17), all 25,
    and 'parent_delly_carrier' = at least one parent in the 967 is a PASS carrier of a Delly graph-input record at the locus (lifted, window 200, ratio >= 0.7): read evidence independent of the catalogue.
(3) Expected correct-absence share for one-parent children = 0.5 * p0, p0 = share of A cells (4c, plateau >= 10, het, count 1) with catalogue K_-i = 0 (the allele has no other cohort carrier); 0.5 = inherited from the outside parent. Approximation (p0 is measured on catalogued alleles).
Output tables are new (the phase4g_child_truth tables are unchanged)."""
import os, sys, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4g_lib import *
from phase4b_lib import load_all, wilson
from liftover import Chain
sites, s967, in908, G = load_all(); S967 = set(s967)
s908 = set(pd.read_csv(os.path.join(WORK, "mei_matrix_samples.tsv"), sep="\t")["sample"])
children = open(os.path.join(W4G, "children.txt")).read().split()
ped = pd.read_csv(PED3202, sep=r"\s+", dtype=str).set_index("SampleID")
rows = []
for c in children:
    f, m = ped.loc[c, "FatherID"], ped.loc[c, "MotherID"]
    rows.append(dict(child=c, father=f, mother=m, father_in_908=f in s908, father_in_967=f in S967, mother_in_908=m in s908, mother_in_967=m in S967,
                     n_parents_in_908=int(f in s908) + int(m in s908), n_parents_in_967=int(f in S967) + int(m in S967)))
P = pd.DataFrame(rows); P.to_csv(os.path.join(OUT4G, "children_parents_pedigree.tsv"), sep="\t", index=False)
print("children", len(P), "n_parents_in_908 counts", P.n_parents_in_908.value_counts().to_dict(), "n_parents_in_967", P.n_parents_in_967.value_counts().to_dict(), flush=True)
T = pd.read_csv(os.path.join(W4G, "child_truth_cells.tsv.gz"), sep="\t", dtype={"chrom": str})
T = T[T.ac_class.isin(["1", "2-5"])].merge(P[["child", "father", "mother", "n_parents_in_908"]], on="child").reset_index(drop=True)
# ---- stage of loss
def load(f, cols):
    x = pd.read_csv(os.path.join(W4G, f), sep="\t", header=None, names=cols, dtype={"chrom": str}); return {c: g.reset_index(drop=True) for c, g in x.groupby("chrom")}
PAN = load("panel_ins_children.tsv", ["chrom", "pos", "id", "d", "ac", "hprc_ac", "cc"]); GEN = load("ins_giggles-genotypes-biallelic.tsv", ["chrom", "pos", "id", "d", "n", "nmiss"]); FIN = load("ins_final-vcf.unphased.tsv", ["chrom", "pos", "id", "d", "n", "nmiss"])
def near(tab, r):
    g = tab.get(r.chrom)
    if g is None: return None
    l = g.d.values.astype(float); ok = (np.abs(g.pos.values - r.pos) <= 200) & (np.minimum(l, r.d) / np.maximum(l, r.d) >= 0.7); return g[ok]
st = []
for r in T.itertuples():
    if r.status != "C": st.append(""); continue
    p, g, f = near(PAN, r), near(GEN, r), near(FIN, r)
    npan = 0 if p is None else len(p); ngen = 0 if g is None else len(g); nfin = 0 if f is None else len(f); gmax = int(g.n.max()) if ngen else -1
    st.append("no_panel_record" if npan == 0 else "panel_not_genotyped" if ngen == 0 else "genotyped_AC0" if gmax == 0 else "genotyped_with_carriers_not_in_final" if nfin == 0 else "in_final")
T["stage"] = st
# ---- Delly read evidence in the parents (all 967 samples in the Delly file)
ch = Chain(CHAIN_CHM13_TO_HG38); L = [ch.lift(c, int(p)) for c, p in zip(T.chrom, T.pos)]
T["hg_chrom"] = [x[0] if x else "" for x in L]; T["hg_pos"] = [x[1] if x else 0 for x in L]
loci = T[T.hg_pos > 0].drop_duplicates(["hg_chrom", "hg_pos"])[["hg_chrom", "hg_pos"]]
reg = os.path.join(W4G, "delly_regions_children.tsv"); loci.assign(s=(loci.hg_pos - 300).clip(lower=1), e=loci.hg_pos + 300).to_csv(reg, sep="\t", header=False, index=False, columns=["hg_chrom", "s", "e"])
ds = vcf_samples(DELLY); dix = {s: i for i, s in enumerate(ds)}
p1 = subprocess.Popen(["bcftools", "view", "-R", reg, "-i", 'INFO/SVTYPE="INS"', "-Ou", DELLY], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
p2 = subprocess.Popen(["bcftools", "query", "-f", "%CHROM\t%POS\t%ID\t%INFO/SVLEN[\t%GT|%FT]\n"], stdin=p1.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True); p1.stdout.close()
meta = []; pas = []; seen = set()
for line in p2.stdout:
    t = line.rstrip("\n").split("\t"); key = (t[0], t[2])
    if key in seen: continue
    seen.add(key)
    try: sl = abs(int(t[3]))
    except ValueError: continue
    if sl < 50: continue
    meta.append((t[0], int(t[1]), sl)); pas.append(np.array([(e.split("|")[0] not in ("0/0", "0|0") and "." not in e.split("|")[0] and e.split("|")[1] == "PASS") for e in t[4:]]))
assert p2.wait() == 0 and p1.wait() == 0
PAS = np.array(pas); byc = {}
for i, m in enumerate(meta): byc.setdefault(m[0], []).append(i)
print("delly records", len(meta), flush=True)
ev = []
for r in T.itertuples():
    ids = np.array(byc.get(r.hg_chrom, []), int); out = 0
    if len(ids) and r.hg_pos > 0:
        pos = np.array([meta[i][1] for i in ids]); sl = np.array([meta[i][2] for i in ids], float)
        ok = ids[(np.abs(pos - r.hg_pos) <= 200) & (np.minimum(sl, r.d) / np.maximum(sl, r.d) >= 0.7)]
        for par in (r.father, r.mother):
            if par in dix and len(ok) and PAS[ok, dix[par]].any(): out = 1
    ev.append(out)
T["parent_delly_carrier"] = ev
T.to_csv(os.path.join(W4G, "child_truth_cells_corrected.tsv.gz"), sep="\t", index=False)
# ---- p0 for the expected correct absence
tw = pd.read_csv(os.path.join(WORK, "phase4c", "threeway_cells.tsv.gz"), sep="\t", keep_default_na=False)
tw = tw[(tw.config == "W200_R0.7") & (tw.ac231 == 1) & (tw.hethom == "het") & (tw.status == "A") & (tw.depth_proxy >= 10)]
p0 = {f: float((tw[tw.family == f].site_k967 == 1).mean()) for f in FAMILIES}; p0["all"] = float((tw.site_k967 == 1).mean())
# ---- summary
rng = np.random.default_rng(RNG_SEED); out = []
STG = ["no_panel_record", "panel_not_genotyped", "genotyped_AC0", "genotyped_with_carriers_not_in_final", "in_final"]
for fam in FAMILIES + ["all"]:
    for acl in ["1", "2-5"]:
        for strat in ("both_parents_in_908", "one_parent_in_908", "all_25_children", "all_25_parent_delly_carrier", "one_parent_delly_carrier"):
            d = T[(T.ac_class == acl) & ((T.family == fam) if fam != "all" else True)]
            if strat == "both_parents_in_908": d = d[d.n_parents_in_908 == 2]
            elif strat == "one_parent_in_908": d = d[d.n_parents_in_908 == 1]
            elif strat == "all_25_parent_delly_carrier": d = d[d.parent_delly_carrier == 1]
            elif strat == "one_parent_delly_carrier": d = d[(d.parent_delly_carrier == 1) & (d.n_parents_in_908 == 1)]
            n = len(d)
            if n == 0: continue
            isC = (d.status == "C").values; x = int(isC.sum()); lo, hi = wilson(x, n)
            per = d.assign(c=isC.astype(int)).groupby("child").c.agg(["sum", "size"]); b = []
            for _ in range(2000):
                s = per.iloc[rng.integers(0, len(per), len(per))]; b.append(s["sum"].sum() / s["size"].sum())
            r = dict(family=fam, ac_class=acl, stratum=strat, n_children=d.child.nunique(), n_cells=n, n_C=x, C_share=x / n, wilson_lo=lo, wilson_hi=hi, child_boot_lo=pctile(b)[0], child_boot_hi=pctile(b)[1])
            for s_ in STG: r[s_] = int(((d.status == "C") & (d.stage == s_)).sum())
            r["expected_correct_absence_share"] = 0.5 * p0[fam] if strat == "one_parent_in_908" else (0.0 if strat == "both_parents_in_908" else np.nan)
            out.append(r)
O = pd.DataFrame(out); O.to_csv(os.path.join(OUT4G, "child_truth_corrected_C_share.tsv"), sep="\t", index=False)
pd.DataFrame([dict(family=k, p0_A_cells_Kmi0=v) for k, v in p0.items()]).to_csv(os.path.join(OUT4G, "child_truth_corrected_p0.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250); print(O[O.ac_class == "1"].drop(columns=["ac_class"]).round(3).to_string()); print(p0)
