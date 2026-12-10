#!/usr/bin/env python3
"""Phase 4g task 1: Delly K. For count-1 het cells (HPRC AC231 = 1) of status A (catalogue site carried) and C (no catalogue MEI site) find the Delly record (graph-input multi-sample
Delly VCF, 967 samples, hg38) at the cell's lifted locus (|dPOS| <= 200, min/max(SVLEN, d) >= 0.7) where the cell's sample is a PASS carrier ('dl_pass' of phase 4f(c)); Delly K = number of OTHER
carriers (GT not 0/0, FT PASS) among the 967 at that record (K908: among the 908). Calibration: A cells, Delly K vs catalogue K_-i = site_k967 - 1 (phase 4c threeway_cells).
Estimator: classes k = 0, 1, 2+ of K_-i; pi(k+1) = 1 - u_k, u_k = (C_k/N_k - m)/(1 - m), N_k = A_k + B_k + C_k (A, B by catalogue K_-i (B: k967 of the matched site); C by Delly K).
C cells without a Delly call: bound 'same' = same K distribution as C cells with a call; bound 'zero' = all at K = 0. Optional 'deconv' = Delly-K distribution mapped to K_-i with the A-cell confusion matrix (NNLS).
m: common and rare (results/phase4f/m_range_and_u.tsv). Bootstrap: 2,000 resamples of samples (everything recomputed)."""
import os, sys, subprocess, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4g_lib import *
from phase4b_lib import wilson
from scipy.optimize import nnls
t0 = time.time()
RC = pd.read_csv(os.path.join(W4F, "rawcalls_cells.tsv.gz"), sep="\t", dtype={"chrom": str}, keep_default_na=False)
RC = RC[RC.group.isin(["A", "C"]) & (RC.hethom == "het")].reset_index(drop=True)
T = pd.read_csv(os.path.join(WORK, "phase4c", "threeway_cells.tsv.gz"), sep="\t", keep_default_na=False)
T = T[(T.config == "W200_R0.7") & (T.ac231 == 1) & (T.hethom == "het")].copy()
T["grp"] = np.where(T.status == "A", "A", np.where(T.status.str.startswith("B"), "B", "C"))
dsamples = vcf_samples(DELLY); dix = {s: i for i, s in enumerate(dsamples)}
s908 = set(pd.read_csv(os.path.join(WORK, "mei_matrix_samples.tsv"), sep="\t")["sample"])
in908 = np.array([s in s908 for s in dsamples])
print("delly samples", len(dsamples), "in 908", int(in908.sum()), flush=True)
# ---- extract Delly INS records near the loci, all samples
loci = RC.drop_duplicates(["hg38_chrom", "hg38_pos"])[["hg38_chrom", "hg38_pos"]]
reg = os.path.join(W4G, "delly_regions.tsv")
loci.assign(s=(loci.hg38_pos - 300).clip(lower=1), e=loci.hg38_pos + 300)[["hg38_chrom", "s", "e"]].to_csv(reg, sep="\t", header=False, index=False)
cache = os.path.join(W4G, "delly_records.npz")
if os.path.exists(cache):
    z = np.load(cache, allow_pickle=True); recmeta, PASSM, ANYM = z["meta"], z["pas"], z["any"]
else:
    fmt = "%CHROM\t%POS\t%ID\t%INFO/SVLEN[\t%GT|%FT]\n"
    p1 = subprocess.Popen(["bcftools", "view", "-R", reg, "-i", 'INFO/SVTYPE="INS"', "-Ou", DELLY], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    p2 = subprocess.Popen(["bcftools", "query", "-f", fmt], stdin=p1.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True); p1.stdout.close()
    meta = []; pas = []; anyc = []; seen = set()
    for line in p2.stdout:
        t = line.rstrip("\n").split("\t")
        key = (t[0], t[2])
        if key in seen: continue
        seen.add(key)
        try: sl = abs(int(t[3]))
        except ValueError: continue
        if sl < 50: continue
        g = [e.split("|") for e in t[4:]]
        car = np.array([x[0] not in ("0/0", "0|0") and "." not in x[0] for x in g]); ps = np.array([x[1] == "PASS" for x in g])
        meta.append((t[0], int(t[1]), sl, t[2])); pas.append(car & ps); anyc.append(car)
    assert p2.wait() == 0 and p1.wait() == 0
    recmeta = np.array(meta, dtype=object); PASSM = np.array(pas); ANYM = np.array(anyc)
    np.savez_compressed(cache, meta=recmeta, pas=PASSM, any=ANYM)
print("delly records", len(recmeta), round(time.time() - t0), "s", flush=True)
byc = {}
for i, r in enumerate(recmeta): byc.setdefault(r[0], []).append(i)
byc = {c: np.array(v) for c, v in byc.items()}
nP = PASSM.sum(1); nP908 = PASSM[:, in908].sum(1); nA = ANYM.sum(1)
res = []
for r in RC.itertuples():
    ids = byc.get(r.hg38_chrom, np.array([], int)); k = k908 = kany = -1; nrec_site = 0; rec = -1
    if r.sample in dix and len(ids):
        pos = np.array([recmeta[i][1] for i in ids]); sl = np.array([recmeta[i][2] for i in ids], float)
        ok = (np.abs(pos - r.hg38_pos) <= 200) & (np.minimum(sl, r.d) / np.maximum(sl, r.d) >= 0.7)
        nrec_site = int(ok.sum())
        c = ids[ok]; j = dix[r.sample]
        own = c[PASSM[c, j]]
        if len(own):
            best = own[np.argmin([abs(recmeta[i][1] - r.hg38_pos) for i in own])]
            k = int(nP[best] - 1); k908 = int(nP908[best] - (1 if in908[j] else 0)); kany = int(nA[best] - 1); rec = int(best)
        elif len(c):
            kany = -2   # a Delly record exists but the sample is not a PASS carrier
    res.append((k, k908, kany, nrec_site))
RC[["dK", "dK908", "dKany", "n_delly_rec"]] = pd.DataFrame(res)
RC.to_csv(os.path.join(W4G, "delly_K_cells.tsv.gz"), sep="\t", index=False)
RC["has_call"] = RC.dK >= 0
M = RC.merge(T[["cid", "sample", "grp", "site_k967", "status"]], on=["cid", "sample"], how="left")
# catalogue K_-i of A cells
M["catK"] = np.where(M.grp == "A", M.site_k967 - 1, -1)
# ---- calibration table (A cells with call, plateau>=15 and >=10)
rows = []
for ds in (15, 10):
    for fam in FAMILIES + ["all"]:
        d = M[(M.group == "A") & (M.depth_proxy >= ds) & ((M.family == fam) if fam != "all" else True)]
        n_all = len(d); dc = d[d.has_call]
        ct = pd.crosstab(np.minimum(dc.catK, 4), np.minimum(dc.dK, 4))
        for ck in ct.index:
            for dk in ct.columns:
                rows.append(dict(plateau_ge=ds, family=fam, catalogue_K_mi=("4+" if ck == 4 else int(ck)), delly_K=("4+" if dk == 4 else int(dk)), n=int(ct.loc[ck, dk]), n_A_cells=n_all, n_A_with_delly_call=len(dc)))
pd.DataFrame(rows).to_csv(os.path.join(OUT4G, "delly_K_calibration_A_cells.tsv"), sep="\t", index=False)
# ---- distribution tables
rows = []
for ds in (15, 10):
    for fam in FAMILIES + ["all"]:
        for grp in ("A", "C"):
            d = M[(M.group == grp) & (M.depth_proxy >= ds) & ((M.family == fam) if fam != "all" else True)]
            dc = d[d.has_call]
            rows.append(dict(plateau_ge=ds, family=fam, group=grp, n_cells=len(d), n_with_delly_call=len(dc), n_record_exists_not_carrier=int((d.dKany == -2).sum()),
                             **{f"dK{k}": int((np.minimum(dc.dK, 3) == k).sum()) for k in range(4)},
                             **{f"dK908_{k}": int((np.minimum(dc.dK908, 3) == k).sum()) for k in range(4)},
                             share_dK0=float((dc.dK == 0).mean()) if len(dc) else np.nan, share_dK0_908=float((dc.dK908 == 0).mean()) if len(dc) else np.nan))
pd.DataFrame(rows).to_csv(os.path.join(OUT4G, "delly_K_distribution.tsv"), sep="\t", index=False)
print(pd.DataFrame(rows).to_string(), flush=True)
M.to_pickle(os.path.join(W4G, "delly_K_merged.pkl"))
