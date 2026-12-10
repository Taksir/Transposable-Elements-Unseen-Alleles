#!/usr/bin/env python3
"""Stopping sizes and predicted marginal yields with the predicted marginal-yield curve forced to be non-increasing.

An expected accumulation curve is concave, so its slope (the marginal yield) cannot rise with cohort size.  The chord
slopes of the predicted curve (phase6_derive.py) are not always non-increasing: for SVA (SGT-binomial) the chord at
t = 1 (1,816 genomes) is 1.35 against 1.21 at t = 0.5 (1,362 genomes), because plain GT is unstable near t = 1.
Here each curve (point estimate and every sub0.7 bootstrap replicate) is replaced by its running minimum over the t grid
(the same device as the within-group shape in the allocation, phase6_derive.py, section 6.2), and the crossings and
marginal yields are recomputed with the same interpolation as phase6_derive.py.

Inputs : curve replicates /home/user/tp2/work/phase5/curves/{family}__{group}.npz (phase6_curves.py).
Outputs: results/phase6/marginal_yield_predicted_monotone.tsv
         results/phase6/stopping_thresholds_v3_monotone.tsv  (supersedes stopping_thresholds_v2.tsv)
Usage  : python3 -I scripts/phase6c_monotone_stopping.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase5_lib import *

CUR = os.path.join(W5, "curves")
EST = {"sgt_b": "U_sgtb", "zou": "U_zou", "sgt_p": "U_sgtp"}
THR = [5, 2, 1, 0.5]


def load(fam, grp):
    z = np.load(os.path.join(CUR, f"{fam}__{grp}.npz"))
    nm = list(z["names"]); ix = {k: i for i, k in enumerate(nm)}
    return dict(point=z["point"], reps=z["reps"], ix=ix, tg=z["tg"], n=int(z["n"]))


def margcurve(c, est, reps=False):
    """Chord slopes of U on the t grid, as in phase6_derive.margcurve (point at t = 0 is Phi1/n; the chord joining
    GT (t<=1) to SGT (t>1) is nan for the SGT estimators)."""
    tg = np.concatenate([[0], c["tg"]]); n = c["n"]
    cols = [c["ix"][f"{EST[est]}@{t:g}"] for t in c["tg"]]
    src = c["reps"] if reps else c["point"]
    U = src[..., cols]
    U = np.concatenate([np.zeros(U.shape[:-1] + (1,)), U], axis=-1)
    y0 = src[..., c["ix"]["y0"]]
    dt = np.diff(tg); tm = (tg[1:] + tg[:-1]) / 2
    Y = (U[..., 1:] - U[..., :-1]) / (dt * n)
    if est != "zou":
        Y[..., (tg[:-1] <= 1.0) & (tg[1:] > 1.0)] = np.nan
    y0 = np.asarray(y0)[..., None]
    return np.concatenate([[0.0], tm]), np.concatenate([y0, Y], axis=-1)


def monotone(y):
    """Running minimum over the finite entries (nan entries stay nan)."""
    y = np.atleast_2d(np.array(y, float))
    out = y.copy()
    for b in range(y.shape[0]):
        cur = np.inf
        for j in range(y.shape[1]):
            if np.isfinite(y[b, j]):
                cur = min(cur, y[b, j]); out[b, j] = cur
    return out


def yat(tm, y, t):
    ok = np.isfinite(y)
    return float(np.exp(np.interp(t, tm[ok], np.log(np.maximum(y[ok], 1e-9)))))


def cross(tt, y, thr, n):
    ok = np.isfinite(y); tt = tt[ok]; y = y[ok]
    if y[0] < thr:
        return n, "below at n"
    for i in range(1, len(y)):
        if y[i] < thr:
            f = (np.log(thr) - np.log(y[i - 1])) / (np.log(y[i]) - np.log(y[i - 1])) if y[i] > 0 and y[i - 1] > 0 and y[i] != y[i - 1] else 1.0
            return n * (1 + tt[i - 1] + f * (tt[i] - tt[i - 1])), "crossed"
    return np.inf, "not reached by 9n"


rows_pred, rows_thr = [], []
for fam in FAM:
    for grp in ["ALL"] + GROUPS5:
        c = load(fam, grp); n = c["n"]
        for est in EST:
            tt, y_raw = margcurve(c, est); _, Y_raw = margcurve(c, est, True)
            y = monotone(y_raw[None])[0]; Y = monotone(Y_raw)
            for t in (0.5, 1.0, 3.0, 7.0):
                v = [yat(tt, Y[b], t) for b in range(len(Y))]
                rows_pred.append(dict(family=fam, group=grp, estimator=est, n_cohort=n, t=t, cohort_size=int(round(n * (1 + t))),
                                      marginal_yield_raw=yat(tt, y_raw, t), marginal_yield=yat(tt, y, t),
                                      lo=np.nanpercentile(v, 2.5), hi=np.nanpercentile(v, 97.5),
                                      monotone_changed=bool(abs(yat(tt, y_raw, t) - yat(tt, y, t)) > 1e-12),
                                      status="GT (t<=1)" if t <= 1 else "model-dependent extrapolation; interval = sampling only",
                                      curve="predicted marginal yield forced non-increasing in cohort size (running minimum)"))
            if est == "sgt_p":
                continue
            for thr in THR:
                v, st = cross(tt, y, thr, n); v_raw, _ = cross(tt, y_raw, thr, n)
                cr = np.array([cross(tt, Y[b], thr, n)[0] for b in range(len(Y))]); fin = np.isfinite(cr)
                beyond = (st == "not reached by 9n") or (np.isfinite(v) and v > 2724.0001)   # same rule as stopping_thresholds_v2.tsv
                rows_thr.append(dict(family=fam, group=grp, estimator=est, threshold_new_loci_per_genome=thr, n_cohort=n,
                                     cohort_size_at_crossing=v, cohort_size_at_crossing_unconstrained=v_raw, status=st,
                                     lo=np.percentile(cr, 2.5) if (cr < np.inf).mean() > 0.975 else np.nan,
                                     hi=np.percentile(cr[fin], 97.5) if fin.any() else np.nan,
                                     share_reps_not_reached=1 - fin.mean(),
                                     validation_range_flag="supplement, at least" if beyond else "main (within 2,724 genomes, t<=2)",
                                     note="predicted slopes were 6-8% below observed slopes in split tests (SGT-binomial); sizes are likely lower bounds"))

pd.DataFrame(rows_pred).to_csv(os.path.join(OUT6, "marginal_yield_predicted_monotone.tsv"), sep="\t", index=False)
T = pd.DataFrame(rows_thr); T.to_csv(os.path.join(OUT6, "stopping_thresholds_v3_monotone.tsv"), sep="\t", index=False)
pd.set_option("display.width", 200)
print(T[T.group == "ALL"][["family", "estimator", "threshold_new_loci_per_genome", "cohort_size_at_crossing", "cohort_size_at_crossing_unconstrained", "lo", "hi", "status", "validation_range_flag"]].round(1).to_string())
P = pd.DataFrame(rows_pred)
print(P[(P.group == "ALL") & (P.t <= 1)][["family", "estimator", "cohort_size", "marginal_yield_raw", "marginal_yield", "lo", "hi"]].round(3).to_string())
