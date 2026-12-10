"""Simulation accuracy of all estimators -> results/phase3/simulation_accuracy.tsv.
Per scenario / replicate results are cached as pickles (restartable)."""
import sys, os, pickle, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)
import numpy as np, pandas as pd
import multiprocessing as mp
from unseen import simulate as S, bootstrap as BT

TS = [0.5, 1, 2, 5, 9]


def task(a):
    scen, i, n, B, cache = a
    f = os.path.join(cache, f"{scen}_n{n}_B{B}_{i}.pkl")
    if os.path.exists(f):
        return f
    x, w = S.SCENARIOS[scen]()
    ss = np.random.SeedSequence([sorted(S.SCENARIOS).index(scen), i])
    rng = np.random.default_rng(ss)
    phi = S.draw_spectrum(x, w, n, rng)
    ms = (np.array(TS) * n).astype(int)
    res = BT.run(phi, n, ms, B=B, seed=int(ss.generate_state(1)[0]), kind="multinomial",
                 n_jobs=1, marginal=False)
    pickle.dump(dict(res=res, nsites=phi[1:].sum()), open(f, "wb"))
    return f


def aggregate(n, B, cache, out, R):
    rows = []
    for scen in sorted(S.SCENARIOS):
        x, w = S.SCENARIOS[scen]()
        ms = (np.array(TS) * n).astype(int)
        truth = {q: S.true_U(x, w, n, ms, r) for q, r in BT.QUANT_R.items()}
        reps = [pickle.load(open(os.path.join(cache, f"{scen}_n{n}_B{B}_{i}.pkl"), "rb"))["res"] for i in range(R)]
        keys = [k for k in reps[0] if k[0] != "__meta__" and k[1] in BT.QUANT_R]
        for (est, q) in keys:
            E = np.array([r[(est, q)][0] for r in reps])
            L = np.array([r[(est, q)][1] for r in reps])
            H = np.array([r[(est, q)][2] for r in reps])
            for j, t in enumerate(TS):
                tr = truth[q][j]
                e = E[:, j]
                ok = np.isfinite(e)
                if ok.sum() == 0:
                    continue
                cov = np.mean((L[ok, j] <= tr) & (tr <= H[ok, j])) if B > 0 and np.isfinite(L[ok, j]).all() else np.nan
                row = dict(scenario=scen, n=n, estimator=est, quantity=q, t=t, m=int(ms[j]), true=tr,
                           mean_est=e[ok].mean(), rel_bias=(e[ok].mean() - tr) / tr,
                           rmse=np.sqrt(np.mean((e[ok] - tr) ** 2)),
                           rel_rmse=np.sqrt(np.mean((e[ok] - tr) ** 2)) / tr,
                           ci_coverage=cov, n_reps=int(ok.sum()), B=B)
                if est == "gravel_lp":
                    lo = np.array([r[("gravel_lp_lower", q)][0][j] for r in reps])
                    hi = np.array([r[("gravel_lp_upper", q)][0][j] for r in reps])
                    row["bounds_contain_truth"] = np.mean((lo <= tr * 1.0000001) & (tr <= hi * 1.0000001))
                rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(out, sep="\t", index=False, float_format="%.6g")
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--B", type=int, default=40)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--cache", default="/home/user/tp2/cache")
    ap.add_argument("--out", default="results/phase3/simulation_accuracy.tsv")
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    tasks = [(s, i, a.n, a.B, a.cache) for s in sorted(S.SCENARIOS) for i in range(a.reps)]
    with mp.get_context("fork").Pool(a.jobs) as p:
        for k, _ in enumerate(p.imap_unordered(task, tasks)):
            if k % 10 == 0:
                print("done", k + 1, "/", len(tasks), flush=True)
    aggregate(a.n, a.B, a.cache, a.out, a.reps)
    print("wrote", a.out)
