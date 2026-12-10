#!/usr/bin/env python3
"""Phase 4f task (c): raw stage-1 calls at C cells.
Cells from work/phase4c/threeway_cells.tsv.gz (config W200_R0.7, all cells, HPRC count 1 = ac231 1). C = C1 or C2 (no catalogue MEI site). Controls: A cells (carried catalogue site) with HPRC count 1;
background = HPRC non-carrier samples (state 00) of the same clusters (what a raw call looks like where the assembly has no allele).
Loci: CHM13 cluster positions lifted to hg38 (liftover.py, point lift, CHM13->hg38 chain). Raw call sets (hg38): unfiltered Sniffles 1,027 merge (sn), Sniffles graph-input 967 (sg), Delly graph-input 967 (dl).
A raw call of sample s at a cell: an INS record (SVLEN >= 50) with |POS - lifted pos| <= 200 and min/max(|SVLEN|, d) >= 0.7 (phase 4c primary window) where s has
  sn_strong: GT 0/1 or 1/1 (Sniffles unfiltered);   sn_any: FORMAT/ID != NULL or GT carrier;   sg_strong: GT carrier in the Sniffles graph-input file;   dl_gt: GT carrier in Delly graph-input;  dl_pass: also FT PASS.
'strong' union = sn_strong or sg_strong or dl_pass. Also: near_cat_carried_1kb = the sample carries (dosage >= 1) a catalogue MEI site (any family) within 1,000 bp whose length ratio to d is >= 0.7 (a matching miss rather than a catalogue loss).
Extraction: bcftools view -R regions (+-300 bp) restricted to the 41 samples; cached in WORK/phase4f/rawcalls_<caller>.tsv.gz."""
import os, sys, subprocess, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4f_lib import *
from liftover import Chain
from phase4b_lib import load_all, wilson
t0 = time.time()
T = pd.read_csv(os.path.join(WORK, "phase4c", "threeway_cells.tsv.gz"), sep="\t", keep_default_na=False)
T = T[(T.config == "W200_R0.7") & (T.ac231 == 1)].copy()
H = pd.read_csv(os.path.join(WORK, "phase4c", "hprc_clusters.tsv.gz"), sep="\t", dtype={"chrom": str, "states41": str}); H["cid"] = np.arange(len(H))
shared = pd.read_csv(os.path.join(REPO, "results", "phase4b", "hprc_samples.tsv"), sep="\t")["sample"].tolist()
cl = T.drop_duplicates("cid")[["cid", "chrom", "pos", "d", "family"]]
clc = cl.merge(H[["cid", "states41"]], on="cid")
# controls: non-carriers of the same clusters, for clusters that have >= 1 C or A cell
rows = []
cids_C = set(T[T.status.isin(["C1", "C2"])].cid); cids_A = set(T[T.status == "A"].cid)
for r in clc.itertuples():
    st = np.array(list(r.states41)).reshape(41, 2)
    for j in np.where((st[:, 0] == "0") & (st[:, 1] == "0"))[0]:
        if r.cid in cids_C: rows.append((r.cid, shared[j], "noncarrier_at_C_locus"))
        if r.cid in cids_A: rows.append((r.cid, shared[j], "noncarrier_at_A_locus"))
NC = pd.DataFrame(rows, columns=["cid", "sample", "group"]).merge(cl, on="cid")
T["group"] = np.where(T.status.isin(["C1", "C2"]), "C", np.where(T.status == "A", "A", "B"))
cells = pd.concat([T[T.group.isin(["C", "A"])][["cid", "sample", "group", "chrom", "pos", "d", "family", "hethom", "depth_proxy", "in_908"]],
                   NC.assign(hethom="none", in_908=1)[["cid", "sample", "group", "chrom", "pos", "d", "family", "hethom"]]], ignore_index=True)
dep = pd.read_csv(os.path.join(RES, "vienna_sample_depth.tsv"), sep="\t").set_index("sample")["median_dr_dv"]
cells["depth_proxy"] = cells["sample"].map(dep)
ch = Chain(CHAIN_CHM13_TO_HG38)
L = [ch.lift(c, int(p)) for c, p in zip(cells.chrom, cells.pos)]
cells["hg38_chrom"] = [x[0] if x else "" for x in L]; cells["hg38_pos"] = [x[1] if x else 0 for x in L]
print("cells", cells.group.value_counts().to_dict(), "not lifted", int((cells.hg38_pos == 0).sum()), flush=True)
cells = cells[cells.hg38_pos > 0].reset_index(drop=True)
loci = cells.drop_duplicates(["hg38_chrom", "hg38_pos"])[["hg38_chrom", "hg38_pos"]]
reg = os.path.join(W4F, "rawcalls_regions.tsv")
loci.assign(s=(loci.hg38_pos - 300).clip(lower=1), e=loci.hg38_pos + 300)[["hg38_chrom", "s", "e"]].sort_values(["hg38_chrom", "s"], key=lambda c: c if c.name != "hg38_chrom" else c.str.replace("chr", "").map(lambda x: int(x) if x.isdigit() else 99)).to_csv(reg, sep="\t", header=False, index=False)
GR = os.path.join(DATA, "graphinput")
CAL = {"sn": (SNIFFLES, "sniffles"), "sg": (os.path.join(GR, "delins.sniffles.hg38.liftedT2T.13Nov2023.nygc.vcf.gz"), "sniffles"), "dl": (os.path.join(GR, "delins.delly.hg38.liftedT2T.13Nov2023.nygc.vcf.gz"), "delly")}


def gcode(g):
    if g in ("0/0", "0|0"): return 0
    if "." in g: return -1
    return 1


def extract(tag):
    out = os.path.join(W4F, f"rawcalls_{tag}.tsv.gz")
    if os.path.exists(out): return pd.read_csv(out, sep="\t", dtype={"chrom": str})
    vcf, kind = CAL[tag]
    names = vcf_samples(vcf); keep = [s for s in names if s in set(shared)]
    sf = os.path.join(W4F, "shared41.txt"); open(sf, "w").write("\n".join(keep) + "\n")
    fmt = "%CHROM\t%POS\t%ID\t%FILTER\t%INFO/SVLEN[\t%GT|%DV|" + ("%ID" if kind == "sniffles" else "%FT") + "]\n"
    p1 = subprocess.Popen(["bcftools", "view", "-R", reg, "-S", sf, "-i", 'INFO/SVTYPE="INS"', "-Ou", vcf], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    p2 = subprocess.Popen(["bcftools", "query", "-f", fmt], stdin=p1.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True); p1.stdout.close()
    recs = []; seen = set()
    for line in p2.stdout:
        t = line.rstrip("\n").split("\t")
        try: svlen = abs(int(t[4]))
        except ValueError: continue
        if svlen < 50: continue
        key = (t[0], t[1], t[2])
        if key in seen: continue
        seen.add(key)
        for s, e in zip(keep, t[5:]):
            g, dv, x = e.split("|"); gc = gcode(g)
            if kind == "sniffles":
                strong = gc >= 1; anyc = strong or x != "NULL"
                if anyc: recs.append((t[0], int(t[1]), svlen, s, int(strong), 1, 0, int(dv) if dv not in (".", "") else 0))
            else:
                if gc >= 1: recs.append((t[0], int(t[1]), svlen, s, 1, 1, int(x == "PASS"), int(dv) if dv not in (".", "") else 0))
    assert p2.wait() == 0 and p1.wait() == 0
    R = pd.DataFrame(recs, columns=["chrom", "pos", "svlen", "sample", "strong", "anyc", "pass", "dv"])
    R.to_csv(out, sep="\t", index=False); print(tag, "records-sample entries", len(R), round(time.time() - t0), "s", flush=True)
    return R


for tag in CAL:
    R = extract(tag)
    byc = {c: g for c, g in R.groupby("chrom")}
    col = {"sn": ("sn_strong", "sn_any"), "sg": ("sg_strong", "sg_any"), "dl": ("dl_gt", "dl_pass")}[tag]
    res1 = np.zeros(len(cells), int); res2 = np.zeros(len(cells), int)
    for i, r in enumerate(cells.itertuples()):
        g = byc.get(r.hg38_chrom)
        if g is None: continue
        mm = g[(g["sample"] == r.sample) & (np.abs(g.pos - r.hg38_pos) <= 200)]
        if len(mm) == 0: continue
        ok = np.minimum(mm.svlen.values, r.d) / np.maximum(mm.svlen.values, r.d) >= 0.7
        mm = mm[ok]
        if len(mm) == 0: continue
        if tag == "dl": res1[i] = 1; res2[i] = int(mm["pass"].max())
        else: res1[i] = int(mm.strong.max()); res2[i] = int(mm.anyc.max())
    cells[col[0]] = res1; cells[col[1]] = res2
cells["strong_union"] = ((cells.sn_strong + cells.sg_strong + cells.dl_pass) > 0).astype(int)
cells["any_union"] = ((cells.sn_any + cells.sg_strong + cells.dl_gt) > 0).astype(int)
# matching-miss proxy: carried catalogue site within 1 kb (any family), length ratio >= 0.7
sites, s967, in908, G = load_all(); ix = {s: i for i, s in enumerate(s967)}
bys = {c: g for c, g in sites.reset_index().groupby("chrom")}
near = np.zeros(len(cells), int)
for i, r in enumerate(cells.itertuples()):
    if r.group == "A" or r.hethom == "none": continue
    g = bys.get(r.chrom)
    if g is None: continue
    mm = g[np.abs(g.pos.values - r.pos) <= 1000]
    if len(mm) == 0: continue
    l = mm.alt_minus_ref.values.astype(float); ok = np.minimum(l, r.d) / np.maximum(l, r.d) >= 0.7
    near[i] = int((G[mm.index[ok], ix[r.sample]] >= 1).any()) if ok.any() else 0
cells["near_cat_carried_1kb"] = near
cells.to_csv(os.path.join(W4F, "rawcalls_cells.tsv.gz"), sep="\t", index=False)
# ---- summary
rng = np.random.default_rng(RNG_SEED)
cols = ["sn_strong", "sn_any", "sg_strong", "dl_gt", "dl_pass", "strong_union", "any_union"]
out = []
for sset, mask in (("plateau>=15", cells.depth_proxy >= 15), ("plateau>=10", cells.depth_proxy >= 10), ("all41", cells.depth_proxy >= 0)):
    for fam in FAMILIES + ["all"]:
        for grp in ["C", "A", "noncarrier_at_C_locus", "noncarrier_at_A_locus", "C_no_near_cat"]:
            if grp == "C_no_near_cat": d = cells[mask & (cells.group == "C") & (cells.near_cat_carried_1kb == 0)]
            else: d = cells[mask & (cells.group == grp)]
            if fam != "all": d = d[d.family == fam]
            if len(d) == 0: continue
            sm = d.groupby("sample")
            for c in cols:
                x, n = int(d[c].sum()), len(d)
                lo, hi = wilson(x, n); sx = sm[c].sum().values; sn_ = sm.size().values; b = []
                for _ in range(1000):
                    k = rng.integers(0, len(sx), len(sx)); b.append(sx[k].sum() / sn_[k].sum())
                out.append(dict(sample_set=sset, family=fam, group=grp, call_type=c, n_cells=n, n_samples=len(sx), n_with_call=x, share=x / n, wilson_lo=lo, wilson_hi=hi, sample_boot_lo=pctile(b)[0], sample_boot_hi=pctile(b)[1],
                                n_near_cat_carried_1kb=int(d.near_cat_carried_1kb.sum())))
S = pd.DataFrame(out); S.to_csv(os.path.join(OUT4F, "c_cells_rawcalls.tsv"), sep="\t", index=False)
print(S[(S.sample_set == "plateau>=10") & (S.call_type.isin(["strong_union", "sn_strong", "dl_pass"])) & (S.family.isin(["Alu", "all"]))].to_string())
