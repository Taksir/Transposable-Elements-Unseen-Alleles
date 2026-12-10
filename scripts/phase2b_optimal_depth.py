"""Optimal sequencing depth per genome for singleton discovery, from the measured depth curve.

Data: per-sample counts of ONT-only singletons (k = 1 among 908, any genotype) from
results/phase4d/per_sample_counts_by_k.tsv.gz, and per-sample read-mass coverage (coverage_x) from
results/phase4d/sample_coverage_proxy_table.tsv. Depth is on the coverage scale (x, fold). The phase4d
regression coverage = 0.278 + 1.086 x proxy converts to the depth proxy.

Model: y_i ~ Poisson(mu_g(i) f(x_i)), mu_g one level per continental group (profiled: mu_g = sum y / sum f).
  Weibull (main):  f(x) = 1 - exp(-(x / tau)^kappa)
  Hill (check):    f(x) = x^h / (x^h + c^h)
  Exponential (phase4d form, check): f(x) = 1 - exp(-a x). It is concave, so with no fixed cost its optimum is x -> 0.
f is the share of the plateau (x -> infinity) singleton rate reached at coverage x.

Cost per genome c0 + c1 x. rho = c0 / c1 is the fixed cost in coverage units (the price of rho-fold sequencing).
Singletons per unit cost = mu f(x) / (c1 (x + rho)). The optimum x* solves f'(x)(x + rho) = f(x).
Weibull, explicit inverse: rho(x) = x [(e^u - 1) / (kappa u) - 1], u = (x / tau)^kappa. With rho = 0: e^u - 1 = kappa u.

Uncertainty: 500 bootstrap draws over samples, model refit each time, percentile intervals.
Scope: the curve is measured for a genome sequenced at x and called jointly with a cohort whose other genomes are
mostly deep (median proxy 15). It holds for one genome added to a deep cohort. It does not give the yield of a
cohort in which every genome is shallow (then sites with k >= 2 are also lost and merging changes).

Outputs: results/phase2b/optimal_depth.tsv, optimal_depth_fit.tsv, optimal_depth.png
Run: python3 -I scripts/phase2b_optimal_depth.py
"""
import csv
import gzip
import os
import sys

import numpy as np
from scipy import optimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase2b_lib as L

OUT = os.path.join(L.ROOT, "results", "phase2b")
P4 = os.path.join(L.ROOT, "results", "phase4d")
A_COV, B_COV = 0.27761, 1.0861
RHOS = (0.0, 2.0, 5.0, 10.0, 20.0, 40.0)
B = 500


def load(family):
    cov, prox = {}, {}
    with open(os.path.join(P4, "sample_coverage_proxy_table.tsv")) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["in_908"] == "1":
                cov[r["sample"]] = float(r["coverage_x"])
    ys, xs, gs, ps = [], [], [], []
    with gzip.open(os.path.join(P4, "per_sample_counts_by_k.tsv.gz"), "rt") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if (r["family"], r["origin"], r["genotype"], r["k_class"]) == (family, "ont_only", "any", "k1"):
                ys.append(float(r["count"]))
                xs.append(cov[r["sample"]])
                gs.append(r["group"])
                ps.append(float(r["depth_proxy"]))
    gl = sorted(set(gs))
    g = np.array([gl.index(v) for v in gs])
    return np.array(ys), np.array(xs), g, np.array(ps), len(gl)


def f_weib(x, th):
    return -np.expm1(-(x / np.exp(th[0])) ** np.exp(th[1]))


def f_hill(x, th):
    h = np.exp(th[1])
    return 1.0 / (1.0 + (np.exp(th[0]) / x) ** h)


def f_exp(x, th):
    return -np.expm1(-np.exp(th[0]) * x)


def prof_nll(th, f, y, x, g, G):
    fx = np.clip(f(x, th), 1e-12, None)
    mu = np.bincount(g, y, G) / np.bincount(g, fx, G)
    lam = mu[g] * fx
    return float(np.sum(lam - y * np.log(lam)))


def fit(f, y, x, g, G, th0):
    best = None
    for start in th0:
        r = optimize.minimize(prof_nll, start, args=(f, y, x, g, G), method="Nelder-Mead",
                              options=dict(xatol=1e-6, fatol=1e-8, maxiter=4000))
        if best is None or r.fun < best.fun:
            best = r
    return best.x, best.fun


def xstar(f, th, rho):
    """argmax_x f(x) / (x + rho) on a fine grid then refined (coverage scale)."""
    xs = np.linspace(0.2, 80, 4000)
    v = f(xs, th) / (xs + rho)
    i = int(np.argmax(v))
    if i == 0:
        return 0.0
    if i == len(xs) - 1:
        return np.inf
    r = optimize.minimize_scalar(lambda z: -f(z, th) / (z + rho), bounds=(xs[i - 1], xs[i + 1]), method="bounded")
    return float(r.x)


def main():
    rng = np.random.default_rng(91708)
    models = {"weibull": (f_weib, [[np.log(8.0), np.log(2.0)], [np.log(5.0), np.log(1.2)], [np.log(12.), 1.5]]),
              "hill": (f_hill, [[np.log(6.0), np.log(3.0)], [np.log(4.0), np.log(1.5)]]),
              "exponential": (f_exp, [[np.log(0.15)], [np.log(0.5)]])}
    rows, fits, curves = [], [], {}
    for fam in L.FAMILIES:
        y, x, g, prox, G = load(fam)
        n = len(y)
        est, boots = {}, {}
        for m, (f, th0) in models.items():
            th, nll = fit(f, y, x, g, G, th0)
            est[m] = (th, nll)
            bt = []
            for _ in range(B):
                idx = rng.integers(0, n, n)
                tb, _ = fit(f, y[idx], x[idx], g[idx], G, [th])
                bt.append(tb)
            boots[m] = np.array(bt)
            k = len(th)
            pars = np.exp(th)
            plo = np.exp(np.percentile(boots[m], 2.5, axis=0))
            phi_ = np.exp(np.percentile(boots[m], 97.5, axis=0))
            names = {"weibull": ("tau", "kappa"), "hill": ("c", "h"), "exponential": ("a",)}[m]
            fr = dict(family=fam, model=m, n_samples=n, nll=nll, aic=2 * nll + 2 * (k + G))
            for j, nm in enumerate(names):
                fr[nm], fr[nm + "_lo"], fr[nm + "_hi"] = pars[j], plo[j], phi_[j]
            for xv in (5.0, 10.0, 15.0, 20.0, 30.0):
                vals = np.array([f(xv, b) for b in boots[m]])
                fr[f"f_at_{int(xv)}x"] = float(f(xv, th))
                fr[f"f_at_{int(xv)}x_lo"], fr[f"f_at_{int(xv)}x_hi"] = np.percentile(vals, [2.5, 97.5])
            fits.append(fr)
        curves[fam] = (x, y, g, G, prox, est, boots)
        for m in ("weibull", "hill", "exponential"):
            f = models[m][0]
            th = est[m][0]
            for rho in RHOS:
                xs_ = xstar(f, th, rho)
                bx = np.array([xstar(f, b, rho) for b in boots[m]])
                lo, hi = np.percentile(bx, [2.5, 97.5])
                fx = float(f(xs_, th)) if np.isfinite(xs_) and xs_ > 0 else float("nan")
                rows.append(dict(family=fam, model=m, rho_fixed_cost_in_coverage_units=rho, x_opt_coverage=xs_,
                                 x_opt_lo=lo, x_opt_hi=hi, x_opt_proxy=(xs_ - A_COV) / B_COV if xs_ > 0 else 0.0,
                                 f_at_x_opt=fx,
                                 cost_per_singleton_vs_opt_at_30x=(30 + rho) / f(30.0, th) / ((xs_ + rho) / fx)
                                 if xs_ > 0 else float("nan")))
    # reviewer check: plateau share per unit mean proxy, from the phase4d bin rate ratios (Alu)
    chk = []
    rr = {}
    with open(os.path.join(P4, "depth_by_k_rate_ratios.tsv")) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if (r["origin"], r["genotype"], r["k_class"]) == ("ont_only", "any", "k1"):
                rr[(r["family"], r["depth_bin"])] = float(r["rate_ratio"])
    for fam in L.FAMILIES:
        x, y, g, G, prox, est, boots = curves[fam]
        th = est["weibull"][0]
        for lab, sel, ratio in (("6-9", (prox >= 6) & (prox <= 9), rr[(fam, "6-9")]),
                                ("15+", prox >= 15, 1.0)):
            mp = float(prox[sel].mean())
            mx = float(x[sel].mean())
            chk.append(dict(family=fam, depth_bin=lab, mean_proxy=mp, mean_coverage=mx, rate_ratio=ratio,
                            ratio_per_unit_proxy=ratio / mp, weibull_f_per_unit_proxy=float(f_weib(mx, th)) / mp))
        for pv in (9.0, 17.0):
            cv = A_COV + B_COV * pv
            chk.append(dict(family=fam, depth_bin=f"proxy {pv:g} (point)", mean_proxy=pv, mean_coverage=cv,
                            rate_ratio=float("nan"), ratio_per_unit_proxy=float("nan"),
                            weibull_f_per_unit_proxy=float(f_weib(cv, th)) / pv))

    def write(path, rs):
        cols = []
        for r_ in rs:
            cols += [c for c in r_ if c not in cols]
        with open(path, "w") as fh:
            fh.write("\t".join(cols) + "\n")
            for r_ in rs:
                fh.write("\t".join("NA" if c not in r_ else
                                   (f"{r_[c]:.5g}" if isinstance(r_[c], (float, np.floating)) else str(r_[c]))
                                   for c in cols) + "\n")
    write(os.path.join(OUT, "optimal_depth.tsv"), rows)
    write(os.path.join(OUT, "optimal_depth_fit.tsv"), fits)
    write(os.path.join(OUT, "optimal_depth_reviewer_check.tsv"), chk)
    for r_ in fits:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r_.items() if not k.startswith("f_at")})
    for r_ in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r_.items()})
    for r_ in chk:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r_.items()})
    plot(curves, rows)


def plot(curves, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"weibull": "#257de0", "hill": "#f47230", "exponential": "#888888"}
    fig, axs = plt.subplots(2, 3, figsize=(13, 8.2))
    xg = np.linspace(0.3, 45, 400)
    for j, fam in enumerate(L.FAMILIES):
        x, y, g, G, prox, est, boots = curves[fam]
        ax = axs[0, j]
        th = est["weibull"][0]
        fx = f_weib(x, th)
        mu = np.bincount(g, y, G) / np.bincount(g, fx, G)
        # binned observed share of plateau: observed / (mu_g), by coverage bins
        edges = np.array([0, 4, 6, 8, 10, 12, 14, 17, 20, 25, 30, 60])
        bi = np.digitize(x, edges) - 1
        for b in range(len(edges) - 1):
            s = bi == b
            if s.sum() < 5:
                continue
            ob = y[s].sum() / mu[g[s]].sum()
            se = np.sqrt(y[s].sum()) / mu[g[s]].sum()
            ax.errorbar(x[s].mean(), ob, yerr=1.96 * se, fmt="o", color="#191919", ms=4, lw=1, capsize=2,
                        label="observed / plateau (coverage bins, 95% Poisson)" if b == 1 else None)
        for m, fn in (("weibull", f_weib), ("hill", f_hill), ("exponential", f_exp)):
            band = np.array([fn(xg, b) for b in boots[m]])
            lo, hi = np.percentile(band, [2.5, 97.5], axis=0)
            if m == "weibull":
                ax.fill_between(xg, lo, hi, color=col[m], alpha=0.18, lw=0)
            ax.plot(xg, fn(xg, est[m][0]), color=col[m], lw=2 if m == "weibull" else 1.4,
                    ls="-" if m == "weibull" else ("--" if m == "hill" else ":"),
                    label={"weibull": "Weibull fit (band: 95% bootstrap)", "hill": "Hill fit",
                           "exponential": "1 - exp(-a x) (phase 4d form)"}[m])
        ax.set_ylim(0, 1.25)
        ax.set_xlim(0, 45)
        ax.set_title(f"{fam}: ONT-only singletons per genome, share of plateau", fontsize=10)
        ax.set_xlabel("read-mass coverage x (fold)")
        ax.grid(alpha=0.25, lw=0.5)
        if j == 0:
            ax.set_ylabel("f(x)")
            ax.legend(fontsize=7.5, loc="lower right", frameon=False)
        ax2 = axs[1, j]
        for m, ls in (("weibull", "-"), ("hill", "--")):
            rr = [r for r in rows if r["family"] == fam and r["model"] == m]
            rho = np.array([r["rho_fixed_cost_in_coverage_units"] for r in rr])
            xo = np.array([r["x_opt_coverage"] for r in rr])
            ax2.plot(rho, xo, ls, color=col[m], marker="o", ms=4, lw=1.8, label=f"{m} fit")
            if m == "weibull":
                ax2.fill_between(rho, [r["x_opt_lo"] for r in rr], [r["x_opt_hi"] for r in rr], color=col[m],
                                 alpha=0.18, lw=0, label="Weibull 95% bootstrap")
        ax2.set_xlabel("fixed cost per genome / cost per 1x coverage (rho, in x)")
        ax2.set_title(f"{fam}: depth that maximises singletons per unit cost", fontsize=10)
        ax2.set_ylim(0, 45)
        ax2.grid(alpha=0.25, lw=0.5)
        sec = ax2.secondary_yaxis("right", functions=(lambda c: (c - A_COV) / B_COV, lambda p: A_COV + B_COV * p))
        sec.set_ylabel("depth proxy (median DR+DV)", fontsize=8)
        if j == 0:
            ax2.set_ylabel("optimal coverage x* (fold)")
            ax2.legend(fontsize=7.5, loc="upper left", frameon=False)
    fig.suptitle("Measured depth curve and optimal depth per genome, cost = c0 + c1 x, 908 genomes", fontsize=11)
    fig.text(0.5, 0.012, "The curve is for one genome sequenced at x and called with a cohort that is mostly deep "
             "(median depth proxy 15). It does not give the yield when all genomes are shallow.\n"
             "The exponential form is concave, so it puts the optimum at x -> 0 when rho = 0. Alu and L1 show a "
             "sigmoid rise (Weibull kappa 1.7 and 1.8). SVA does not (kappa 0.94, 95% 0.51-1.84).", ha="center", fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(os.path.join(OUT, "optimal_depth.png"), dpi=150)


if __name__ == "__main__":
    main()
