#!/usr/bin/env python3
"""Phase 4c task 3: three-way split of HPRC-assembly MEI insertions for the 41 shared samples against the Vienna catalogue.
Input: work/phase4c/hprc_clusters.tsv.gz (phase4c_hprc_table.py), 31,302-site catalogue + 967-sample dosages (phase4b_lib.load_all), vienna_ins.tsv.gz.
Autosomes only. A cell = (sample, HPRC insertion cluster classified Alu/L1/SVA with the sample carrying it on >= 1 haplotype).
Matching (per config W, R): catalogue MEI site on the same chromosome with |POS_site - POS_hprc| <= W and min(d)/max(d) >= R, d = len(ALT)-len(REF) (R=0: no length test).
  A          >= 1 matched site is a genotyped carrier (dosage >= 1) in the sample
  B_missing  matched site(s), none carried by the sample, >= 1 genotype missing (-1)
  B_ref      matched site(s), all matched genotypes called non-carrier
  C1         no catalogue MEI site matched, but a Vienna INS/COMPLEX record (>=50 bp, not an SVAN MEI) matches by the same rule
  C2         no Vienna insertion record matches
Flags: lv_gt0 (cluster contains a nested wave record, LV>0), n_site_match (matched MEI sites), n_near_hprc (other HPRC clusters >= 50 bp within +-W, any family),
ambiguous = n_site_match >= 2 or n_near_hprc >= 1 or lv_gt0 (matching unreliable: SVA/VNTR clusters, tandem insertions, nested records).
Output work/phase4c/threeway_cells.tsv.gz (one row per sample x cluster x config) used by phase4c_tables.py."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4b_lib import load_all
from phase4c_lib import *
sites, s967, in908, G = load_all()
ix967 = {s: i for i, s in enumerate(s967)}
shared = pd.read_csv(os.path.join(REPO, "results", "phase4b", "hprc_samples.tsv"), sep="\t")["sample"].tolist()
dep = pd.read_csv(os.path.join(REPO, "results", "phase1", "vienna_sample_depth.tsv"), sep="\t").set_index("sample")["median_dr_dv"]
scol = np.array([ix967[s] for s in shared])
H = pd.read_csv(os.path.join(W4C, "hprc_clusters.tsv.gz"), sep="\t", dtype={"chrom": str, "states41": str})
H["cid"] = np.arange(len(H))
V = pd.read_csv(os.path.join(W4C, "vienna_ins.tsv.gz"), sep="\t", dtype={"chrom": str}, keep_default_na=False)
meiids = set(sites.id)
V = V[~V.id.isin(meiids)]                                  # non-MEI Vienna insertion records (C1 pool)
Hs = H[(H.family != "other") & H.chrom.str.match(r"chr\d+$")].copy()
# any cluster carried by a shared sample
st = np.array([[c for c in s] for s in Hs.states41]); st = st.reshape(len(Hs), 41, 2)
carry = (st == "1").any(2)                                  # clusters x 41
Hs = Hs[carry.any(1)].reset_index(drop=True)
st = np.array([[c for c in s] for s in Hs.states41]).reshape(len(Hs), 41, 2)
carry = (st == "1").any(2)
hom = (st[:, :, 0] == "1") & (st[:, :, 1] == "1")
unk = ((st == "1").sum(2) == 1) & ((st == "9").any(2) | (st == "8").any(2))
hh = np.where(hom, "hom", np.where(unk, "one_hap_other_missing", "het"))
print("clusters (autosomal, MEI-classified) carried by >=1 shared sample:", len(Hs), Hs.family.value_counts().to_dict(), flush=True)
CFG = [(200, 0.7), (50, 0.5), (50, 0.0), (500, 0.5), (500, 0.0)]
bysite = {c: g for c, g in sites.reset_index().groupby("chrom")}
byv = {c: g for c, g in V.groupby("chrom")}
byh = {c: g for c, g in H[H.chrom.str.match(r"chr\d+$")].groupby("chrom")}
dosc = {}
out = []
fam_arr = Hs.family.values
for (W, R) in CFG:
    tag = f"W{W}_R{R}"
    for i, r in enumerate(Hs.itertuples()):
        sg = bysite.get(r.chrom)
        ms = []
        if sg is not None:
            m = ((sg.pos.values - r.pos).__abs__() <= W)
            if m.any():
                sub = sg[m]; l = sub.alt_minus_ref.values.astype(float)
                rr = np.minimum(l, r.d) / np.maximum(l, r.d)
                ms = sub.index[(rr >= R)].tolist()           # index into 'sites' (matrix row order)
        nv = 0
        if not ms and r.chrom in byv:
            vg = byv[r.chrom]; m = (vg.pos.values - r.pos).__abs__() <= W
            if m.any():
                l = vg.d.values[m].astype(float); nv = int((np.minimum(l, r.d) / np.maximum(l, r.d) >= R).sum())
        hg = byh[r.chrom]; near = int((((hg.pos.values - r.pos).__abs__() <= W)).sum()) - 1
        amb = int(len(ms) >= 2 or near >= 1 or r.lv_max > 0)
        if ms:
            D = G[np.ix_(ms, scol)]                          # matched sites x 41
            sk = sites.k967.values[ms]; s908 = sites.k908.values[ms]; orig = sites.origin.values[ms]; sfam = sites.family.values[ms]
        for j in np.where(carry[i])[0]:
            if ms:
                d = D[:, j]
                if (d >= 1).any():
                    sta = "A"; pick = int(np.argmax(np.where(d >= 1, 1, 0)))
                else:
                    sta = "B_missing" if (d < 0).any() else "B_ref"; pick = int(np.argmin(sk))
                kk, k8, og, sf = int(sk[pick]), int(s908[pick]), orig[pick], sfam[pick]
            else:
                sta = "C1" if nv else "C2"; kk = k8 = -1; og = ""; sf = ""
            out.append((tag, shared[j], r.cid, r.chrom, r.pos, r.d, r.family, r.ac231, r.ac_class, hh[i, j], sta, og, sf, kk, k8, len(ms), near, int(r.lv_max > 0), amb))
        if i % 5000 == 0: print(tag, i, flush=True)
cols = ["config", "sample", "cid", "chrom", "pos", "d", "family", "ac231", "ac_class", "hethom", "status", "site_origin", "site_family", "site_k967", "site_k908", "n_site_match", "n_near_hprc", "lv_gt0", "ambiguous"]
T = pd.DataFrame(out, columns=cols)
T["depth_proxy"] = T["sample"].map(dep)
T["in_908"] = T["sample"].map(dict(zip(shared, pd.read_csv(os.path.join(REPO, "results", "phase4b", "hprc_samples.tsv"), sep="\t")["in_908"])))
T["family_agrees"] = (T.site_family == T.family) | (T.site_family == "")
T.to_csv(os.path.join(W4C, "threeway_cells.tsv.gz"), sep="\t", index=False)
print(T.groupby(["config", "family", "status"]).size().unstack(fill_value=0))
