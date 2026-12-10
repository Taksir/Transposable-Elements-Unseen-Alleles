#!/usr/bin/env python3
"""Reviewer item 6: new loci by frequency class among the added genomes (k = 1, 2-5, >=6 carriers among the added genomes).
Validation on random splits (R = 200): train n0 genomes, predict the loci absent from the training set by their carrier count among the remaining genomes.
Methods: 'linear' = exact-count formula E_j = sum_{i>=j} (-1)^(i-j) C(i,j) t^i Phi_i (valid for t <= 0.5; i truncated at 60);
'zou' = Zou LP tails U_r (supported for any t; the smoothed version used for t = 1). Unsmoothed linear formula is not used beyond t = 0.5.
Main table: 908-genome cohort, adding 454 (t=0.5, linear) and 908 (t=1, Zou) genomes; intervals = delete-one-genome jackknife (908 deletions, point +- 1.96 SE), same method for both.
Outputs: results/phase5/frequency_class_validation.tsv, new_loci_by_frequency_class_main.tsv.  Run: python3 -I scripts/phase5b_freqclass.py [--procs 3]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase5_lib import *
from math import comb
from multiprocessing import Pool
R = 200; IMAX = 60; N = 908
CLS = ["k=1", "k=2-5", "k>=6"]
def linear_classes(phi, t, imax=IMAX):
    imax = min(imax, len(phi) - 1)
    E = {}
    for j in range(1, 6):
        E[j] = sum((-1) ** (i - j) * comb(i, j) * t ** i * phi[i] for i in range(j, imax + 1))
    tot = sum(-((-t) ** i) * phi[i] for i in range(1, imax + 1))
    return np.array([E[1], sum(E[j] for j in range(2, 6)), tot - sum(E.values())]), tot
def zou_classes(phi, n, m):
    f = zou_lp.fit(phi, n, m_max=int(m)); U, Z2, Z6 = [float(zou_lp.predict(f, [m], r)[0]) for r in (1, 2, 6)]
    return np.array([U - Z2, Z2 - Z6, Z6]), U
def obs_classes(Ktrain, Kadd):
    new = Ktrain == 0; k = Kadd[new]
    return np.array([(k == 1).sum(), ((k >= 2) & (k <= 5)).sum(), (k >= 6).sum()], float), float((k >= 1).sum())

def job(a):
    fam, n0, m, rep_seed = a
    M = cell(fam, "all"); rng = np.random.default_rng(rep_seed); rows = []
    for rep in range(R):
        perm = rng.permutation(N); tr = perm[:n0]; ad = perm[n0:n0 + m]
        Kt = np.asarray(M[:, tr].sum(1)).ravel().astype(np.int64); Ka = np.asarray(M[:, ad].sum(1)).ravel().astype(np.int64)
        phi = spec_from_K(Kt, n0); ob, obt = obs_classes(Kt, Ka); t = m / n0
        meth = {"zou": zou_classes(phi, n0, m)}
        if t <= 0.5 + 1e-9: meth["linear"] = linear_classes(phi, t)
        for name, (pc, ptot) in meth.items():
            for c, lab in enumerate(CLS): rows.append(dict(family=fam, design=f"{n0}to{n0 + m}", n0=n0, added=m, t=round(t, 3), method=name, cls=lab, rep=rep, predicted=pc[c], observed=ob[c]))
            rows.append(dict(family=fam, design=f"{n0}to{n0 + m}", n0=n0, added=m, t=round(t, 3), method=name, cls="all new", rep=rep, predicted=ptot, observed=obt))
    return rows

def jk_main(fam):
    """delete-one-genome jackknife for the main table: 908 cohort, m added genomes held fixed."""
    M = cell(fam, "all").tocsc(); K = np.asarray(M.sum(1)).ravel().astype(np.int64); out = {}
    cols = [M.indices[M.indptr[j]:M.indptr[j + 1]] for j in range(N)]
    def stat_all(Kv, n):
        phi = spec_from_K(Kv, n); res = {}
        res["linear@0.5"] = linear_classes(phi, 454 / n)[0] if True else None
        res["zou@1"] = zou_classes(phi, n, 908)[0]
        return res
    full = stat_all(K, N); th = {k: [] for k in full}
    for j in range(N):
        Kj = K.copy(); Kj[cols[j]] -= 1; r = stat_all(Kj, N - 1)
        for k in th: th[k].append(r[k])
    return full, {k: np.array(v) for k, v in th.items()}

if __name__ == "__main__":
    procs = 3
    if "--procs" in sys.argv: procs = int(sys.argv[sys.argv.index("--procs") + 1])
    jobs = [(f, n0, m, SEED + 9000 + 100 * fi + n0) for fi, f in enumerate(FAM) for (n0, m) in ((606, 302), (454, 454))]
    fpd = os.path.join(W5, "freqclass_per_draw.tsv.gz")
    if os.path.exists(fpd): D = pd.read_csv(fpd, sep="\t")
    else:
        with Pool(procs) as p: res = p.map(job, jobs)
        D = pd.DataFrame([r for rr in res for r in rr]); D.round(4).to_csv(fpd, sep="\t", index=False, compression="gzip")
    V = []
    for k, g in D.groupby(["family", "design", "t", "method", "cls"]):
        ok = g.observed > 0; e = ((g.predicted - g.observed)[ok] / g.observed[ok]).values; ad = (g.predicted - g.observed).values
        V.append(dict(family=k[0], design=k[1], t=k[2], method=k[3], frequency_class=k[4], n_draws=len(g), n_draws_observed_gt0=int(ok.sum()), observed_mean=g.observed.mean(), predicted_mean=g.predicted.mean(),
                      error_of_means_pct=(g.predicted.mean() / g.observed.mean() - 1) * 100, abs_error_mean=ad.mean(), abs_error_sd=ad.std(ddof=1),
                      rel_err_mean=e.mean(), rel_err_sd=e.std(ddof=1), rel_err_p2_5=np.percentile(e, 2.5), rel_err_p97_5=np.percentile(e, 97.5),
                      note="exact-count linear formula; t<=0.5" if k[3] == "linear" else "Zou LP tails (interval unvalidated); smoothed version used for t=1"))
    V = pd.DataFrame(V); V.round(5).to_csv(os.path.join(OUT5, "frequency_class_validation.tsv"), sep="\t", index=False)
    print(V.round(4).drop(columns="note").to_string())
    with Pool(procs) as p: jk = p.map(jk_main, FAM)
    rows = []
    for fam, (full, th) in zip(FAM, jk):
        for key, m, meth, des in (("linear@0.5", 454, "linear (exact-count formula)", "606to908"), ("zou@1", 908, "Zou LP tails", "454to908")):
            pt = full[key]; T = th[key]; se = np.sqrt((N - 1) / N * ((T - T.mean(0)) ** 2).sum(0))
            tot_pt = pt.sum(); tot_T = T.sum(1); tot_se = np.sqrt((N - 1) / N * ((tot_T - tot_T.mean()) ** 2).sum())
            for c, lab in enumerate(CLS + ["all new"]):
                p0, s0 = (pt[c], se[c]) if lab != "all new" else (tot_pt, tot_se)
                v = V[(V.family == fam) & (V.design == des) & (V.method == key.split("@")[0].replace("zou", "zou")) & (V.frequency_class == lab)]
                v = v.iloc[0]
                rows.append(dict(family=fam, cohort=N, added_genomes=m, t=m / N, method=meth, frequency_class=lab, new_loci_total=p0, new_loci_per_added_genome=p0 / m, jk_se_per_added_genome=s0 / m,
                                 lo_per_added_genome=(p0 - 1.96 * s0) / m, hi_per_added_genome=(p0 + 1.96 * s0) / m,
                                 validation_design=des, validation_error_of_means_pct=v.error_of_means_pct, validation_abs_error_mean=v.abs_error_mean, validation_rel_err_mean=v.rel_err_mean, validation_rel_err_p2_5=v.rel_err_p2_5, validation_rel_err_p97_5=v.rel_err_p97_5,
                                 interval_method="delete-one-genome jackknife (908 deletions), point +- 1.96 SE; sampling only; Zou interval unvalidated",
                                 note="t<=0.5: inside the validated range" if key.startswith("linear") else "t=1: Zou LP smoothed; validated at 454 to 908 only; model-dependent"))
    T = pd.DataFrame(rows); T.round(5).to_csv(os.path.join(OUT5, "new_loci_by_frequency_class_main.tsv"), sep="\t", index=False)
    print(T[["family", "added_genomes", "frequency_class", "new_loci_per_added_genome", "lo_per_added_genome", "hi_per_added_genome", "validation_rel_err_mean"]].round(4).to_string())
