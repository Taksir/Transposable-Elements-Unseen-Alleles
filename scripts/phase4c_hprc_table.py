#!/usr/bin/env python3
"""Phase 4c task 2: HPRC r2 CHM13 insertion set, classified. Input WORK/phase4c/hprc/<chrom>.tsv (phase4c_extract_hprc.py).
Steps: (1) per chromosome, keep ALT alleles (d >= 50) carried on >= 1 of the 462 haplotypes of the 231 samples.
(2) Merge records that describe the same insertion: greedy single pass in position order; an allele joins an open cluster when |pos - cluster_rep_pos| <= 50 and
min(d)/max(d) >= 0.9 (this covers nested wave records LV>0 and decomposed copies of the same event, and the same event listed in several ALT slots).
Cluster haplotype state: 1 if any member allele is carried on that haplotype, else 9 if any member is missing '.', else 0 (8: haploid GT, no second haplotype).
(3) Allele count = haplotypes in state 1 over the 462 (AC231) and called haplotypes (n_called = states 0/1). (4) The representative (most carriers, ties longest) is
classified with the final classifier (Alu/L1/SVA/other) using per (class, length-bin) thresholds. Outputs work/phase4c/hprc_clusters.tsv.gz,
results/phase4c/hprc_insertions_summary.tsv (counts by class x allele-count class)."""
import os, sys, glob, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4c_lib import *
import phase4c_thresholds as TH
t0 = time.time()
samples = open(os.path.join(W4C, "hprc_samples_231.txt")).read().split(); assert len(samples) == 231
shared = pd.read_csv(os.path.join(REPO, "results", "phase4b", "hprc_samples.tsv"), sep="\t")["sample"].tolist(); assert len(shared) == 41
sidx = [samples.index(s) for s in shared]
hcols = np.array([[2 * i, 2 * i + 1] for i in sidx]).ravel()
rows = []; seqs = []
for chrom in [f"chr{i}" for i in range(1, 23)] + ["chrX"]:
    f = os.path.join(W4C, "hprc", chrom + ".tsv")
    assert os.path.exists(f + ".done"), f
    recs = []
    for line in open(f):
        t = line.rstrip("\n").split("\t")
        h = np.frombuffer(t[9].encode(), dtype=np.uint8)
        if not (h == 49).any(): continue
        recs.append((int(t[1]), int(t[3]), t[6], t[8], h, t[10]))
    recs.sort(key=lambda r: (r[0], r[1]))
    open_cl = []                      # clusters: dict(pos,d,h-state arrays, rep)
    done = []
    for pos, d, lv, rid, h, sq in recs:
        nc = int((h == 49).sum())
        hit = None
        for c in open_cl:
            if abs(pos - c["pos"]) <= 50 and min(d, c["d"]) / max(d, c["d"]) >= 0.9: hit = c; break
        if hit is None:
            open_cl = [c for c in open_cl if pos - c["pos"] <= 50]
            open_cl.append(dict(pos=pos, d=d, one=(h == 49), miss=(h == 57), zero=(h == 48), n=1, lv=[lv], rid=[rid], best=nc, seq=sq))
            done.append(open_cl[-1])
        else:
            hit["one"] |= (h == 49); hit["miss"] |= (h == 57); hit["zero"] |= (h == 48); hit["n"] += 1; hit["lv"].append(lv); hit["rid"].append(rid)
            if (nc, d) > (hit["best"], hit["d"]): hit.update(best=nc, pos=hit["pos"], d=d, seq=sq)
    for c in done:
        st = np.where(c["one"], 1, np.where(c["miss"], 9, np.where(c["zero"], 0, 8))).astype(np.int8)
        sh = st[hcols]
        rows.append(dict(chrom=chrom, pos=c["pos"], d=c["d"], n_members=c["n"], lv_min=min(int(x) if x != "." else 0 for x in c["lv"]), lv_max=max(int(x) if x != "." else 0 for x in c["lv"]),
                         rec_id=c["rid"][0], ac231=int((st == 1).sum()), n_called=int(((st == 0) | (st == 1)).sum()), n_missing=int((st == 9).sum()),
                         states41="".join(map(str, sh))))
        seqs.append(c["seq"])
    print(chrom, len(done), round(time.time() - t0), "s", flush=True)
H = pd.DataFrame(rows)
# classify
z = np.load(os.path.join(W4C, "clf_final.npz")); Wt, bt = z["W"], z["b"]
P = np.zeros((len(H), 4))
for s in range(0, len(H), 5000):
    P[s:s + 5000] = predict_proba(build_matrix(seqs[s:s + 5000]), Wt, bt)
    print("classified", s, round(time.time() - t0), "s", flush=True)
for i, c in enumerate(CLASSES): H[f"p_{c}"] = P[:, i]
lb = pd.cut(H.d, TH.BINS, labels=TH.BL).astype(str).values
H["family"] = np.array(CLASSES)[TH.call(P, lb)]
H["family_argmax"] = np.array(CLASSES)[P.argmax(1)]
H["ac_class"] = pd.cut(H.ac231, [0, 1, 5, 20, 10 ** 6], labels=["1", "2-5", "6-20", ">20"]).astype(str)
H["seq_len"] = [len(s) for s in seqs]
H["seq_polyA_end"] = [max(s[:30].upper().count("A"), s[-30:].upper().count("A"), s[:30].upper().count("T"), s[-30:].upper().count("T")) / max(min(len(s), 30), 1) for s in seqs]
H.to_csv(os.path.join(W4C, "hprc_clusters.tsv.gz"), sep="\t", index=False)
with open(os.path.join(W4C, "hprc_cluster_reps.fa"), "w") as fo:
    for i, s in enumerate(seqs):
        if H.family.iat[i] != "other": fo.write(f">{i}|{H.chrom.iat[i]}:{H.pos.iat[i]}|{H.family.iat[i]}\n{s}\n")
S = H.groupby(["family", "ac_class"]).size().unstack(fill_value=0); S["total"] = S.sum(1)
S.to_csv(os.path.join(OUT4C, "hprc_insertions_summary.tsv"), sep="\t")
print(S); print("clusters", len(H), "records merged", int(H.n_members.sum()))
# MEI-classified clusters with carrier states of the 41 shared samples (states41: 2 chars per sample in hprc_samples.tsv order; 1 carried, 0 not, 9 missing, 8 no second haplotype)
H[H.family != "other"].drop(columns=["seq_polyA_end"]).to_csv(os.path.join(OUT4C, "hprc_mei_insertions.tsv.gz"), sep="\t", index=False)
