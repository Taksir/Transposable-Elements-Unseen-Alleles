#!/usr/bin/env python3
"""Phase 4c task 6 (sensitivity): the three-way split started from Gustafson-500 per-sample calls of the 15 samples shared with Vienna-967 (hg38).
Same-technology evidence: Gustafson ONT reads of the same cell lines, so dependence with the Vienna calls is positive (shared biology of the lines, shared difficult regions,
same long-read error modes); it is NOT independent assembly truth. Catalogue sites are used in hg38 via the T2T chain lift (mei_sites hg38_chrom/hg38_pos); non-MEI Vienna insertion
records (C1 pool) are lifted with the same chain (scripts/liftover.py, POS only). Two call sources per sample:
  eee      Eichler per-sample insdel VCF (<sample>.insdel.vcf.gz): INS >= 50 bp, GT carrier (diploid-assembly GT), family = FAM_N exactly Alu/L1/SVA (their annotation).
  sniffles Sniffles 2.6.2 single-sample VCF (PASS): INS >= 50 bp with ALT sequence, GT carrier, family from the phase 4c classifier (same thresholds as HPRC).
Calls of the 15 samples are merged per source into loci (greedy: |pos| <= 50, length ratio >= 0.9); 'ac15' = number of haplotypes (het 1, hom 2) over the 15 samples, classes 1, 2-5, 6-20, >20 (of 30).
Status rules, flags and matching configs as in phase4c_threeway.py. Pooled over samples with a bootstrap over samples (2,000 draws), with and without HG03057 (median identity 82.25).
Outputs results/phase4c/gustafson_three_way_pooled.tsv, gustafson_three_way_per_sample.tsv."""
import os, sys, subprocess, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4b_lib import load_all
from liftover import Chain
from phase4c_lib import *
import phase4c_thresholds as TH
GD = os.path.join(DATA, "gustafson500")
meta = pd.read_csv(os.path.join(REPO, "results", "phase1b", "gustafson500_shared_samples.tsv"), sep="\t")
sites, s967, in908, G = load_all()
ix967 = {s: i for i, s in enumerate(s967)}
# lifted non-MEI Vienna insertion records
V = pd.read_csv(os.path.join(W4C, "vienna_ins.tsv.gz"), sep="\t", dtype={"chrom": str}, keep_default_na=False)
V = V[~V.id.isin(set(sites.id))].copy()
pk = os.path.join(W4C, "vienna_nonmei_hg38.pkl")
if os.path.exists(pk): V = pickle.load(open(pk, "rb"))
else:
    ch = Chain(CHAIN_CHM13_TO_HG38); L = [ch.lift(c, p) for c, p in zip(V.chrom, V.pos)]
    V["hg_chrom"] = [x[0] if x else "" for x in L]; V["hg_pos"] = [x[1] if x else 0 for x in L]; pickle.dump(V, open(pk, "wb"))
V = V[V.hg_chrom != ""]
byv = {c: g for c, g in V.groupby("hg_chrom")}
S2 = sites[(sites.autosome == 1) & sites.hg38_pos.notna()].copy(); S2["hp"] = S2.hg38_pos.astype(int)
bysite = {c: g for c, g in S2.groupby("hg38_chrom")}
z = np.load(os.path.join(W4C, "clf_final.npz")); Wt, bt = z["W"], z["b"]

def read_calls(sample, gid, src):
    if src == "eee":
        f = os.path.join(GD, f"{gid}.insdel.vcf.gz")
        cmd = ["bcftools", "query", "-i", 'SVTYPE="INS"', "-f", "%CHROM\t%POS\t%REF\t%ALT\t%INFO/FAM_N\t[%GT]\n", f]
    else:
        f = [x for x in os.listdir(GD) if x.startswith(gid + ".") and x.endswith("sniffles_v2.6.2.vcf.gz")][0]
        cmd = ["bcftools", "query", "-i", 'SVTYPE="INS" && FILTER="PASS"', "-f", "%CHROM\t%POS\t%REF\t%ALT\t.\t[%GT]\n", os.path.join(GD, f)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.splitlines()
    rows = []
    for l in out:
        c, p, r, a, fam, gt = l.split("\t")
        d = len(a) - len(r)
        if d < 50 or a[0] in "<*" or "," in a or not c.startswith("chr") or c[3:].isdigit() is False: continue
        h = sum(x == "1" for x in gt.replace("/", "|").split("|"))
        if h == 0: continue
        rows.append((c, int(p), d, h, fam, inserted_seq(r, a)))
    return pd.DataFrame(rows, columns=["chrom", "pos", "d", "hap", "fam", "seq"])
cells_all = []
for src in ["eee", "sniffles"]:
    calls = []
    for r in meta.itertuples():
        x = read_calls(r.sample, r.gustafson_id, src); x["sample"] = r.sample
        if src == "eee": x["family"] = np.where(x.fam.isin(FAMILIES), x.fam, "other")
        else:
            P = np.zeros((len(x), 4))
            for s in range(0, len(x), 5000): P[s:s + 5000] = predict_proba(build_matrix(x.seq.tolist()[s:s + 5000]), Wt, bt)
            lb = pd.cut(x.d, TH.BINS, labels=TH.BL).astype(str).values
            x["family"] = np.array(CLASSES)[TH.call(P, lb)]
        calls.append(x.drop(columns="seq")); print(src, r.sample, len(x), int((x.family != "other").sum()), flush=True)
    C = pd.concat(calls, ignore_index=True); C = C[C.family != "other"].sort_values(["chrom", "pos"]).reset_index(drop=True)
    # loci across the 15 samples
    loc = np.zeros(len(C), int); cur = {}; nl = 0; rep = []
    for i, (c, p, d) in enumerate(zip(C.chrom, C.pos, C.d)):
        hit = None
        for k in [k for k in cur if k[0] == c]:
            q, dd = rep[cur[k]]
            if abs(p - q) <= 50 and min(d, dd) / max(d, dd) >= 0.9: hit = cur[k]; break
        if hit is None:
            hit = nl; nl += 1; rep.append((p, d)); cur = {k: v for k, v in cur.items() if k[0] == c and p - rep[v][0] <= 50}; cur[(c, hit)] = hit
        loc[i] = hit
    C["locus"] = loc
    ac = C.groupby("locus").apply(lambda g: g.groupby("sample").hap.max().sum(), include_groups=False)
    fam_l = C.groupby("locus").family.agg(lambda s: s.value_counts().index[0])
    C["ac15"] = C.locus.map(ac); C["ac_class"] = pd.cut(C.ac15, [0, 1, 5, 20, 100], labels=["1", "2-5", "6-20", ">20"]).astype(str); C["family"] = C.locus.map(fam_l)
    C = C.drop_duplicates(["sample", "locus"])
    for (W, R) in [(200, 0.7), (50, 0.5), (500, 0.0)]:
        tag = f"W{W}_R{R}"
        for (c, p, d, sm, fam, acl, ac15, locus) in zip(C.chrom, C.pos, C.d, C["sample"], C.family, C.ac_class, C.ac15, C.locus):
            ms = []; sg = bysite.get(c)
            if sg is not None:
                m = np.abs(sg.hp.values - p) <= W
                if m.any():
                    sub = sg[m]; l = sub.alt_minus_ref.values.astype(float); ms = sub.index[np.minimum(l, d) / np.maximum(l, d) >= R].tolist()
            nv = 0
            if not ms and c in byv:
                vg = byv[c]; m = np.abs(vg.hg_pos.values - p) <= W
                if m.any(): l = vg.d.values[m].astype(float); nv = int((np.minimum(l, d) / np.maximum(l, d) >= R).sum())
            if ms:
                dd = G[ms, ix967[sm]]
                if (dd >= 1).any(): sta = "A"; ok = ms[int(np.argmax(dd >= 1))]
                else: sta = "B_missing" if (dd < 0).any() else "B_ref"; ok = ms[0]
                og = sites.origin.values[ok]; kk = int(sites.k967.values[ok])
            else: sta = "C1" if nv else "C2"; og = ""; kk = -1
            cells_all.append((src, tag, sm, fam, acl, sta, og, kk, len(ms)))
T = pd.DataFrame(cells_all, columns=["source", "config", "sample", "family", "ac_class", "status", "site_origin", "site_k967", "n_site_match"])
T.to_csv(os.path.join(W4C, "gustafson_cells.tsv.gz"), sep="\t", index=False)
ST = ["A", "B_missing", "B_ref", "C1", "C2"]
rng = np.random.default_rng(20261210); NB = 2000
def est(M):
    A, Bm, Br, C1, C2 = [M[..., i] for i in range(5)]; N = M.sum(-1); AB = A + Bm + Br
    with np.errstate(divide="ignore", invalid="ignore"): return dict(C=(C1 + C2) / N, g=A / AB, A=A / N)
rows = []
for src in ["eee", "sniffles"]:
    for cfg in T.config.unique():
        for excl, samp in [("with_HG03057", list(meta["sample"])), ("without_HG03057", [s for s in meta["sample"] if s != "HG03057"])]:
            Tc = T[(T.source == src) & (T.config == cfg) & T["sample"].isin(samp)]
            for strata in (["family"], ["family", "ac_class"], ["family", "site_origin"]):
                c = Tc if "site_origin" not in strata else Tc[Tc.status.isin(["A", "B_missing", "B_ref"])]
                g = c.groupby(strata + ["sample", "status"]).size().unstack(fill_value=0).reindex(columns=ST, fill_value=0)
                S = len(samp); sidx = {s: i for i, s in enumerate(samp)}
                dr = rng.integers(0, S, (NB, S)); Wm = np.stack([np.bincount(d, minlength=S) for d in dr])
                for k, gg in g.groupby(level=list(range(len(strata)))):
                    k = k if isinstance(k, tuple) else (k,)
                    M = np.zeros((S, 5))
                    for ix, row in gg.iterrows(): M[sidx[ix[-1]]] = row.values
                    tot = M.sum(0); pt = est(tot); bt_ = est(Wm @ M)
                    r = dict(source=src, config=cfg, sample_set=excl, stratum="x".join(strata), **dict(zip(strata, k)), n_samples=S, nA=int(tot[0]), nB_missing=int(tot[1]), nB_ref=int(tot[2]), nC1=int(tot[3]), nC2=int(tot[4]), N=int(tot.sum()))
                    for nm in ["A", "C", "g"]:
                        r[nm] = pt[nm]; ok = np.isfinite(bt_[nm]); r[nm + "_lo"], r[nm + "_hi"] = np.percentile(bt_[nm][ok], [2.5, 97.5]) if ok.sum() > 100 else (np.nan, np.nan)
                    rows.append(r)
P = pd.DataFrame(rows).rename(columns={"A": "A_share", "C": "C_share", "A_lo": "A_share_lo", "A_hi": "A_share_hi", "C_lo": "C_share_lo", "C_hi": "C_share_hi"})
P.to_csv(os.path.join(OUT4C, "gustafson_three_way_pooled.tsv"), sep="\t", index=False)
ps = T.groupby(["source", "config", "sample", "family", "ac_class", "status"]).size().unstack(fill_value=0).reindex(columns=ST, fill_value=0).reset_index()
ps = ps.merge(meta[["sample", "vienna_depth_proxy", "gustafson_median_identity"]], on="sample")
ps.to_csv(os.path.join(OUT4C, "gustafson_three_way_per_sample.tsv"), sep="\t", index=False)
print(P[(P.config == "W200_R0.7") & (P.stratum.isin(["family", "familyxac_class"]))].round(3).to_string())
