#!/usr/bin/env python3
"""Phase 6 curves: predicted accumulation U(t), marginal yield dU(t) (yield of the m-th added genome, U(m)-U(m-1)) and Zou frequency classes on a t grid,
for loci / flag main / origin all, per family and group (ALL + 5 continental groups), with sub0.7 genome-bootstrap replicates (rescaled, B=200).
Checkpointed per cell in /home/user/tp2/work/phase5/curves/ (npz).  GT for t <= 1 (SGT = GT there); beyond t = 1 estimates are model dependent.
Usage: python3 -I scripts/phase6_curves.py [--B 200] [--procs 4]"""
import os, sys, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase5_lib import *
CUR = os.path.join(W5, "curves"); os.makedirs(CUR, exist_ok=True)
TG = np.array([0.05, 0.1, 0.15, 0.25, 0.35, 0.5, 0.65, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
BLOCKS = ["U_sgtb", "U_sgtp", "U_zou", "dU_sgtb", "dU_sgtp", "dU_zou", "Z_ge2", "Z_ge6"]
NAMES = ["y0"] + [f"{b}@{t:g}" for b in BLOCKS for t in TG]

def stat(phi, n):
    ms = np.maximum(np.round(TG * n).astype(int), 2); mm = ms - 1
    v = [phi[1] / n]
    sb = lambda m, sm: np.array([GT.sgt(phi, n, x / n, sm) for x in m])
    Ub, Ubm = sb(ms, "binomial"), sb(mm, "binomial"); Up, Upm = sb(ms, "poisson"), sb(mm, "poisson")
    try:
        f = zou_lp.fit(phi, n, m_max=int(ms.max()) + 1)
        Uz, Uzm = zou_lp.predict(f, ms, 1), zou_lp.predict(f, mm, 1); Z2, Z6 = zou_lp.predict(f, ms, 2), zou_lp.predict(f, ms, 6)
    except Exception:
        Uz = Uzm = Z2 = Z6 = np.full(len(ms), np.nan)
    for a in (Ub, Up, Uz, Ub - Ubm, Up - Upm, Uz - Uzm, Z2, Z6): v.extend(np.asarray(a, float))
    return np.array(v)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=200); ap.add_argument("--procs", type=int, default=4); a = ap.parse_args()
    data()
    for fam in FAM:
        for grp in ["ALL"] + GROUPS5:
            f = os.path.join(CUR, f"{fam}__{grp}.npz")
            if os.path.exists(f): continue
            t0 = time.time(); M = cell(fam, "all", group=grp); n = M.shape[1]
            r = BT.genome_bootstrap(M, stat, B=a.B, seed=SEED, method="subsample", frac=0.7, n_jobs=a.procs, return_reps=True)
            Kk = np.asarray(M.sum(1)).ravel().astype(int)
            np.savez(f + ".tmp.npz", point=r["point"], reps=r["reps"], lo=r["lo"], hi=r["hi"], names=np.array(NAMES), tg=TG, n=n, Acar=Kk, n_failed=r["n_failed"])
            os.replace(f + ".tmp.npz", f); print(fam, grp, n, f"{time.time()-t0:.0f}s failed={r['n_failed']}", flush=True)
