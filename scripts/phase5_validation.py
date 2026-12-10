#!/usr/bin/env python3
"""Phase 5.1 / 5.2 (and reviewer item B): subsample validation of the unseen-locus predictions on the real genotype matrix.
Plain design (design-based; cannot reveal ascertainment loss).  Unit locus, flag main.  Same-pipeline catalogue predictions.
Parts (jobs; each writes /home/user/tp2/work/phase5/val/<job>.tsv.gz, restartable):
  split  : random splits of the 908: 300->600 (t=1), 450->908 (t=1.018), 300->900 (t=2), per family, sub0.7 interval + hold
  long   : 100/250/500 -> accumulation targets 250,500,750,908, plain and group-stratified draws, family x origin(all, ont_only)
  allele : allele-unit sensitivity of 'long' (origin all)
  group  : n0 = 50, 100 -> group size, within each continental group
Usage: python3 -I scripts/phase5_validation.py --part split|long|allele|group [--R 200] [--procs 4]"""
import os, sys, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase5_lib import *
import multiprocessing as mp
VAL = os.path.join(W5, "val"); os.makedirs(VAL, exist_ok=True)
FRAC = 0.7

def boot_interval(Msub, n0, t, kind, B, rng, frac=FRAC):
    """sub0.7 genome bootstrap (phase 3b): total predicted count at n0*(1+t); returns point, lo, hi."""
    def total(K, n):
        phi = spec_from_K(K, n); m = int(round(t * n))
        if kind == "gt" and t <= 1: u = GT.good_toulmin(phi, n, t)
        elif kind == "gt": u = GT.good_toulmin(phi, n, t)
        else: u = GT.sgt(phi, n, t, "binomial")
        return phi[1:].sum() + u
    K0 = np.asarray(Msub.sum(1)).ravel().astype(np.int64)
    point = total(K0, n0)
    ne = int(round(frac * n0)); kappa = np.sqrt(ne / (n0 - ne)); r = np.empty(B)
    for b in range(B):
        w = np.zeros(n0, np.int64); w[rng.choice(n0, ne, replace=False)] = 1
        r[b] = total(np.asarray(Msub @ w).ravel().astype(np.int64), ne)
    mu = r.mean(); rb = point * (1 + kappa * (r / mu - 1))
    return point, np.percentile(rb, 2.5), np.percentile(rb, 97.5)

def strat_draw(rng, sp, n0):
    groups = sorted(set(sp)); idx = {g: np.nonzero(sp == g)[0] for g in groups}
    raw = np.array([n0 * len(idx[g]) / len(sp) for g in groups]); k = np.floor(raw).astype(int)
    for j in np.argsort(-(raw - k))[: n0 - k.sum()]: k[j] += 1
    return np.concatenate([rng.choice(idx[g], kk, replace=False) for g, kk in zip(groups, k)])

def job_split(a):
    fam, R = a; f = os.path.join(VAL, f"split__{fam}.tsv.gz")
    if os.path.exists(f): return f
    M = cell(fam, "all"); rng = np.random.default_rng(SEED + FAM.index(fam)); rows = []
    designs = [("300to600", 300, 600, 1.0, "gt"), ("450to908", 450, 908, 908 / 450 - 1, "sgt"), ("300to900", 300, 900, 2.0, "sgt")]
    for name, n0, nt, t, kind in designs:
        for rep in range(R):
            tot = rng.choice(908, nt, replace=False) if nt < 908 else np.arange(908)
            cols = tot[:n0] if nt < 908 else rng.choice(908, n0, replace=False)
            Ms = M[:, cols]; obs = float((np.asarray(M[:, tot].sum(1)).ravel() > 0).sum())
            n_t = len(tot); phi = spec_from_K(np.asarray(Ms.sum(1)).ravel().astype(np.int64), n0)
            so = phi[1:].sum(); m = int(round(t * n0)); r = predict(phi, n0, [m], est=("sgt_b", "sgt_p", "zou", "gravel") if name == "300to900" else ("sgt_b", "zou"))
            gt_any = so + GT.good_toulmin(phi, n0, t)
            pt, lo, hi = boot_interval(Ms, n0, t, kind, 200, rng)
            d = dict(family=fam, design=name, rep=rep, n0=n0, n_target=n_t, t=t, S_obs_n0=so, observed=obs, gt_unrestricted=gt_any,
                     sgt_b=so + r["sgt_b"][0], zou=so + r["zou"][0], boot_point=pt, boot_lo=lo, boot_hi=hi, boot_kind=kind)
            if name == "300to900":
                d.update(sgt_p=so + r["sgt_p"][0], gravel_lo=so + r["gravel_lo"][0], gravel_hi=so + r["gravel_hi"][0])
            rows.append(d)
    pd.DataFrame(rows).to_csv(f, sep="\t", index=False, compression="gzip"); return f

TARGETS = [250, 500, 750, 908]
def job_long(a):
    unit, fam, origin, n0, scheme, R, est, nboot = a
    f = os.path.join(VAL, f"long__{unit}__{fam}__{origin}__{n0}__{scheme}.tsv.gz")
    if os.path.exists(f): return f
    M = cell(fam, origin, unit=unit); N = 908
    sa = samples(); sp = sa.super_pop.values
    Acar = np.asarray(M.sum(1)).ravel().astype(int)
    rng = np.random.default_rng(SEED + n0 * 7 + len(fam))
    tg = [x for x in TARGETS if x > n0]; ms = np.array(tg) - n0
    obs = {x: (rarefy(Acar, N, x) if x < N else float(len(Acar))) for x in tg}
    rows = []
    for rep in range(R):
        cols = rng.choice(N, n0, replace=False) if scheme == "plain" else strat_draw(rng, sp, n0)
        phi = spec_from_K(np.asarray(M[:, cols].sum(1)).ravel().astype(np.int64), n0); so = phi[1:].sum()
        pr = predict(phi, n0, ms, est=est)
        for j, x in enumerate(tg):
            for k, v in pr.items():
                rows.append(dict(unit=unit, family=fam, origin=origin, n0=n0, scheme=scheme, rep=rep, n_target=x, t=(x - n0) / n0, estimator=k,
                                 predicted=so + v[j], observed=obs[x], S_obs_n0=so))
        if rep < nboot and scheme == "plain" and origin == "all" and unit == "locus":
            for x in tg:
                t = (x - n0) / n0; kind = "gt" if t <= 1 else "sgt"
                pt, lo, hi = boot_interval(M[:, cols], n0, t, kind, 100, rng)
                rows.append(dict(unit=unit, family=fam, origin=origin, n0=n0, scheme=scheme, rep=rep, n_target=x, t=t,
                                 estimator="boot_" + ("gt" if t <= 1 else "sgt_b"), predicted=pt, observed=obs[x], S_obs_n0=so, boot_lo=lo, boot_hi=hi))
    pd.DataFrame(rows).to_csv(f, sep="\t", index=False, compression="gzip"); return f

def job_group(a):
    fam, origin, grp, n0, R = a
    f = os.path.join(VAL, f"group__{fam}__{origin}__{grp}__{n0}.tsv.gz")
    if os.path.exists(f): return f
    M = cell(fam, origin, group=grp); n = M.shape[1]
    Acar = np.asarray(M.sum(1)).ravel().astype(int); rng = np.random.default_rng(SEED + n0 + n)
    ms = np.array([n - n0]); rows = []
    for rep in range(R):
        cols = rng.choice(n, n0, replace=False); phi = spec_from_K(np.asarray(M[:, cols].sum(1)).ravel().astype(np.int64), n0); so = phi[1:].sum()
        for k, v in predict(phi, n0, ms, est=("gt", "sgt_p", "sgt_b", "zou")).items():
            rows.append(dict(family=fam, origin=origin, group=grp, n_group=n, n0=n0, rep=rep, t=(n - n0) / n0, estimator=k, predicted=so + v[0], observed=float(len(Acar))))
    pd.DataFrame(rows).to_csv(f, sep="\t", index=False, compression="gzip"); return f

def _run(j):
    return j[0](j[1])

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True); ap.add_argument("--R", type=int, default=200); ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args(); data(); t0 = time.time()
    ALLE = ("gt", "sgt_p", "sgt_b", "zou", "gravel")
    if a.part == "split": jobs = [(job_split, (f, a.R)) for f in FAM]
    elif a.part == "long":
        jobs = [(job_long, ("locus", f, o, n0, s, a.R, ALLE, 50)) for f in FAM for o in ("all", "ont_only") for n0 in (100, 250, 500) for s in ("plain", "strat")]
    elif a.part == "allele":
        jobs = [(job_long, ("allele", f, "all", n0, "plain", min(a.R, 100), ("gt", "sgt_b", "zou"), 0)) for f in FAM for n0 in (100, 250, 500)]
    elif a.part == "group":
        jobs = [(job_group, (f, o, g, n0, a.R)) for f in FAM for o in ("all", "ont_only") for g in GROUPS5 for n0 in (50, 100)]
    with mp.get_context("fork").Pool(a.procs) as pool:
        for r in pool.imap_unordered(_run, jobs):
            print(r, f"{time.time()-t0:.0f}s", flush=True)
