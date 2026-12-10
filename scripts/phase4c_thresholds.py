#!/usr/bin/env python3
"""Phase 4c task 1b: per (class, length bin) probability thresholds from the chromosome-held-out predictions (clf_oof.tsv.gz), and validation tables.
Rule: call class c (Alu, L1, SVA) when p_c >= t(c, bin) and p_c is the largest probability; else 'other'. t(c, bin) is the lowest value on a grid for which
the out-of-fold precision of that call within the bin is >= 0.98 with at least 20 calls; if no such value exists the class is never called in that bin
(t = 1.01). Length bin is by len(ALT)-len(REF). Thresholds are chosen on the same out-of-fold predictions that are then summarised, so the reported precision
is optimistic by selection; per-fold tables show the spread. Outputs results/phase4c/classifier_*.tsv."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4c_lib import *
BINS = [49, 100, 200, 400, 1000, 3000, 10 ** 7]; BL = ["50-100", "101-200", "201-400", "401-1000", "1001-3000", ">3000"]
o = pd.read_csv(os.path.join(W4C, "clf_oof.tsv.gz"), sep="\t", dtype={"chrom": str}, keep_default_na=False)
P = o[[f"p_{c}" for c in CLASSES]].values; y = o.cls.map({c: i for i, c in enumerate(CLASSES)}).values
lb = pd.cut(o.d, BINS, labels=BL).astype(str).values
grid = np.concatenate([np.linspace(0.3, 0.9, 25), 1 - np.logspace(-1.0, -4, 40)])
thr = {}
for b in BL:
    m = lb == b
    for i, c in enumerate(CLASSES[:3]):
        top = P[m, i] >= np.delete(P[m], i, axis=1).max(1)
        best = None
        for t in np.unique(grid):
            pr = top & (P[m, i] >= t); n = pr.sum()
            if n >= 20 and (pr & (y[m] == i)).sum() / n >= 0.98: best = t; break
        thr[(c, b)] = best if best is not None else 1.01
pd.DataFrame([dict(cls=c, length_bin=b, threshold=t) for (c, b), t in thr.items()]).to_csv(os.path.join(OUT4C, "classifier_thresholds.tsv"), sep="\t", index=False)
def call(P, lb):
    out = np.full(len(P), 3)
    for i, c in enumerate(CLASSES[:3]):
        t = np.array([thr[(c, b)] for b in lb])
        out[(P[:, i] >= t) & (P[:, i] >= np.delete(P, i, axis=1).max(1))] = i
    return out
if __name__ == "__main__":
    pred = call(P, lb); fold = o.fold.values
    rows = []
    def summ(mask, scope, binl):
        for i, c in enumerate(CLASSES):
            tp = int(((pred == i) & (y == i) & mask).sum()); npred = int(((pred == i) & mask).sum()); nt = int(((y == i) & mask).sum())
            pl, ph = wilson_ci(tp, npred); rl, rh = wilson_ci(tp, nt)
            rows.append(dict(scope=scope, length_bin=binl, cls=c, n_true=nt, n_pred=npred, tp=tp, precision=tp / npred if npred else np.nan, prec_lo=pl, prec_hi=ph,
                             recall=tp / nt if nt else np.nan, rec_lo=rl, rec_hi=rh))
    summ(np.ones(len(o), bool), "all_oof", "all")
    for f in range(5): summ(fold == f, f"heldout_fold{f}", "all")
    for b in BL: summ(lb == b, "all_oof", b)
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT4C, "classifier_cv_metrics.tsv"), sep="\t", index=False)
    pa = P.argmax(1)
    pd.DataFrame([dict(cls=c, n_true=int((y == i).sum()), n_pred=int((pa == i).sum()), precision=((pa == i) & (y == i)).sum() / (pa == i).sum(), recall=((pa == i) & (y == i)).sum() / (y == i).sum()) for i, c in enumerate(CLASSES)]).to_csv(os.path.join(OUT4C, "classifier_cv_argmax.tsv"), sep="\t", index=False)
    L = np.array(CLASSES)
    pd.crosstab(pd.Series(L[y], name="truth"), pd.Series(L[pred], name="called")).to_csv(os.path.join(OUT4C, "classifier_cv_confusion.tsv"), sep="\t")
    print(R[R.scope == "all_oof"].round(3).to_string()); print(R[R.scope.str.startswith("heldout")][["scope", "cls", "precision", "recall"]].round(3).to_string())
    print(pd.Series(thr).unstack().round(4))
