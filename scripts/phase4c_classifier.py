#!/usr/bin/env python3
"""Phase 4c task 1: family classifier trained only on Vienna insertion ALT sequences (no external library).
Classes Alu / L1 / SVA (the 31,302 SVAN MEI, by ID in results/phase1/mei_sites.tsv.gz) and 'other' (every other Vienna INS/COMPLEX record of
>= 50 bp, i.e. VNTR, DUP, orphan, PSD, NUMT, unlabelled; records whose FAM_N mixes Alu/L1/SVA or names another element together with one are left out of training).
Model: multinomial logistic regression on sqrt canonical 9-mer counts (strand-free) + length-bin / poly-A-end / GC extras, L2 5e-5, L-BFGS.
Validation: 5 chromosome folds (whole chromosomes held out); out-of-fold probabilities go to work/phase4c/clf_oof.tsv.gz. Thresholds and metrics:
phase4c_thresholds.py. Final model on all records: work/phase4c/clf_final.npz."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4c_lib import *
t0 = time.time()
v = pd.read_csv(os.path.join(W4C, "vienna_ins.tsv.gz"), sep="\t", dtype={"fam": str, "itype": str, "chrom": str}, keep_default_na=False)
mei = pd.read_csv(os.path.join(REPO, "results", "phase1", "mei_sites.tsv.gz"), sep="\t", usecols=["id", "family"])
v = v.merge(mei, on="id", how="left")
print("MEI ids in vienna_ins:", int(v.family.notna().sum()), "of", len(mei))
v["cls"] = np.where(v.family.notna(), v.family, "other")
mixed = (v.family.isna()) & v.fam.str.contains("Alu|L1|SVA")
print("excluded from training (mixed MEI-like FAM_N, not in 31,302):", int(mixed.sum()))
v = v[~mixed].reset_index(drop=True)
y = v.cls.map({c: i for i, c in enumerate(CLASSES)}).values
print(v.cls.value_counts().to_dict(), flush=True)
X = build_matrix(v.seq.tolist()); print("features", X.shape, X.nnz, round(time.time() - t0), "s", flush=True)
# chromosome folds: greedy by record count
cnt = v.chrom.value_counts()
folds = {}; load = np.zeros(5)
for c, n in cnt.items():
    j = int(np.argmin(load)); folds[c] = j; load[j] += n
fold = v.chrom.map(folds).values
print("fold sizes", load.astype(int).tolist(), flush=True)
cw = np.array([1.0, 1.0, 1.0, 1.0])
P = np.zeros((len(v), 4))
for f in range(5):
    tr = fold != f
    W, b, r = fit_softmax(X[tr], y[tr], 4, l2=5e-5, maxiter=120, cw=cw)
    P[~tr] = predict_proba(X[~tr], W, b)
    print("fold", f, "heldout chroms", sorted(c for c, j in folds.items() if j == f)[:30], "argmax acc", round((P[~tr].argmax(1) == y[~tr]).mean(), 4), round(time.time() - t0), "s", flush=True)
np.save(os.path.join(W4C, "clf_oof_P.npy"), P)
v[["id", "chrom", "pos", "d", "itype", "fam", "cls"]].assign(fold=fold, **{f"p_{c}": P[:, i] for i, c in enumerate(CLASSES)}).to_csv(os.path.join(W4C, "clf_oof.tsv.gz"), sep="\t", index=False)
# final model on all data
W, b, r = fit_softmax(X, y, 4, l2=5e-5, maxiter=150, cw=cw)
np.savez(os.path.join(W4C, "clf_final.npz"), W=W, b=b)
print("done", round(time.time() - t0), "s")
