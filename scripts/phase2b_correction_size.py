"""Size of the pi-weighted correction on the ONT-only spectrum, per family, against pi(1).

Nested ascertainment pi(k) = 1 - (1 - r)^k with r = pi(1) in [0.5, 1] (no panel term: the panel-seeded sites are
a separate one-stage target). Three targets, each as a linear statistic of the ONT-only spectrum of the 908:
  yield  (t -> 0):  Y = (1/n) sum_l l [pi(l) - pi(l-1)] Phi_l / pi(l)           naive: Phi_1 / n
  growth t = 1:     G = sum_l [(1-r)^l - (1-2r)^l] / pi(l) Phi_l                naive: GT_1
  growth t = 8:     SGT_8 applied to Phi^(d)(r) = sum_k Phi_k Bin(k, r)(.)/pi(k) naive: SGT_8(Phi)
Correction (%) = 100 (corrected / naive - 1).

Naive intervals: (a) genome bootstrap (B = 2000): each statistic is split over the 908 genomes (a site's term
shared by its carriers), the genomes are resampled, and a normal site-level term for the part the split misses is
added (phase2b_lib.site_genome_boot). (b) literal column bootstrap (resample the 908 columns, recompute the
spectrum, B = 500): biased in location, because a genome drawn twice turns its singletons into doubletons.
(c) delete-one-genome jackknife SE: biased upward (Efron-Stein). (a) is drawn in the figure; (b), (c) and the
site-level Poisson SE are in the table for reference.

Depth-only bounds: pi(1) <= 1 - s with s the ONT-only singleton shortfall against a plateau-depth cohort
(results/phase4d/shortfall_ont_only.tsv, plateau 15+; Alu also with plateau 10+ from
shortfall_plateau_sensitivity.tsv). A g-adjusted version (1 - s)/(1 - s_g), with s_g the depth-only shortfall of
heterozygous genotype calls at panel-seeded k>20 sites (depth_by_k_rate_ratios.tsv), is also written.

SGT's own error at t = 8 is computed from exact expectations on power-law frequency grids (n = 908).

Outputs: results/phase2b/correction_size.tsv, correction_size_naive_intervals.tsv, correction_size_bounds.tsv,
sgt8_own_error.tsv, correction_size.png.  Run: python3 -I scripts/phase2b_correction_size.py  (under 1 min, 1 core)
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase2b_lib as L
from scipy import stats
from unseen_core import sgt_weights, powerlaw_grid, hwe_theta, binom_pmf_matrix

OUT = os.path.join(L.ROOT, "results", "phase2b")
P4D = os.path.join(L.ROOT, "results", "phase4d")
T8 = 8.0
RGRID = np.round(np.arange(0.50, 1.0001, 0.01), 2)


def weights(r, n, target, kmax):
    """Weights h_k (k = 0..kmax) of the corrected linear statistic sum_k h_k Phi_k for nested pi with rate r."""
    l = np.arange(kmax + 1).astype(float)
    pi = 1.0 - (1.0 - r) ** l
    h = np.zeros(kmax + 1)
    pos = l >= 1
    if target == "yield":
        pim1 = np.concatenate([[0.0], pi[:-1]])
        h[pos] = l[pos] * (pi[pos] - pim1[pos]) / pi[pos] / n
    elif target == "gt1":
        h[pos] = ((1.0 - r) ** l[pos] - (1.0 - 2.0 * r) ** l[pos]) / pi[pos]
    elif target == "sgt8":
        hs = np.zeros(kmax + 1)
        hs[1:] = sgt_weights(n, T8, kmax)
        nz = np.nonzero(hs)[0]                  # SGT weights vanish above the smoothing order (5 here)
        T = stats.binom.pmf(nz[None, :], l[:, None], r)   # Bin(k, r)(j)
        h[pos] = (T @ hs[nz])[pos] / pi[pos]
    return h


def read_tsv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def depth_bounds():
    sf = {r["family"]: r for r in read_tsv(os.path.join(P4D, "shortfall_ont_only.tsv")) if r["k_class"] == "k1"}
    sens = [r for r in read_tsv(os.path.join(P4D, "shortfall_plateau_sensitivity.tsv"))
            if r["k_class"] == "k1" and r["plateau_from"] == "10-14"]
    rr = read_tsv(os.path.join(P4D, "depth_by_k_rate_ratios.tsv"))
    nb = {"1-5": 27, "6-9": 81, "10-14": 298}
    out = {}
    for f in L.FAMILIES:
        s = float(sf[f]["shortfall_share"])
        lo, hi = float(sf[f]["shortfall_lo"]), float(sf[f]["shortfall_hi"])
        gl = [r for r in rr if r["family"] == f and r["origin"] == "panel_seeded" and r["genotype"] == "het"
              and r["k_class"] == "k>20" and r["depth_bin"] in nb]
        sg = sum(nb[r["depth_bin"]] * (1 - float(r["rate_ratio"])) for r in gl) / 908.0
        s10 = [r for r in sens if r["family"] == f][0]
        out[f] = dict(bound=1 - s, bound_lo=1 - hi, bound_hi=1 - lo, s_g=sg, bound_g=(1 - s) / (1 - sg),
                      bound_p10=1 - float(s10["shortfall_share"]), bound_p10_lo=1 - float(s10["hi"]),
                      bound_p10_hi=1 - float(s10["lo"]))
    return out


def sgt_own_error(n=908):
    """Relative error of E SGT_8 against the one-stage target sum_w (1-q)^n (1-(1-q)^(tn)) on power-law grids."""
    rows = []
    kmax = 40
    hs = np.zeros(kmax + 1)
    hs[1:] = sgt_weights(n, T8, kmax)
    for pmin in (2e-5, 1e-6):
        for sig in (0.3, 0.4, 0.5, 0.6, 0.7):
            p, w = powerlaw_grid(sig, 10 ** 7, p_min=pmin, G=600)
            q = hwe_theta(p)
            e = (w[:, None] * binom_pmf_matrix(n, q, kmax)).sum(0)
            truth = float(np.sum(w * (1 - q) ** n * (1 - (1 - q) ** int(round(T8 * n)))))
            est = float(np.sum(hs * e))
            gt1 = float(np.sum(-((-1.0) ** np.arange(kmax + 1)[1:]) * e[1:]))
            truth1 = float(np.sum(w * (1 - q) ** n * (1 - (1 - q) ** n)))
            rows.append(dict(sigma=sig, p_min=pmin, sgt8_rel_error=est / truth - 1, gt1_rel_error=gt1 / truth1 - 1,
                             phi2_over_phi1=e[2] / e[1]))
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(20261210)
    C, fam, orig = L.load_carriers()
    n = C.shape[1]
    K_all = np.asarray(C.sum(1)).ravel().astype(int)
    bounds = depth_bounds()
    targets = ("yield", "gt1", "sgt8")
    W = {tg: {r: weights(r, n, tg, n) for r in RGRID} for tg in targets}
    tab, ints, bnd = [], [], []
    for f in L.FAMILIES:
        sel = (fam == f) & (orig == "ont_only")
        selp = (fam == f) & (orig == "panel_seeded")
        K = K_all[sel]
        phi = L.spectrum(K, n)
        phip = L.spectrum(K_all[selp], n)
        Cs = C[np.where(sel)[0], :]
        c = L.per_genome_counts(Cs, K, n)
        boot_lit = L.column_bootstrap_spectra(Cs, 500, rng)
        for tg in targets:
            naive = float(W[tg][1.0] @ phi)
            naive_panel = float(W[tg][1.0] @ phip)
            # genome bootstrap of the naive estimate (per-genome split plus site-level term, B = 2000)
            _, se, lo, hi, se_p, se_a = L.site_genome_boot(phi, c, W[tg][1.0], 2000, rng)
            # delete-one-genome jackknife, for reference only (Efron-Stein: biased upward)
            fun = (lambda p, m, h=W[tg][1.0]: float(h @ p) * (n / m if tg == "yield" else 1.0))
            loo = L.loo_spectra_apply(phi, c, fun)
            jse = np.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2))
            lit = boot_lit @ W[tg][1.0]
            llo, lhi = np.percentile(lit, [2.5, 97.5])
            ints.append(dict(family=f, target=tg, naive=naive, boot_se=se, boot_lo=lo, boot_hi=hi,
                             boot_lo_pct=100 * (lo / naive - 1), boot_hi_pct=100 * (hi / naive - 1),
                             halfwidth_pct=100 * (hi - lo) / 2 / naive, se_site_poisson_pct=100 * se_p / naive,
                             se_genome_split_pct=100 * se_a / naive, jackknife_se_pct=100 * jse / naive,
                             colboot_mean=lit.mean(), colboot_lo=llo, colboot_hi=lhi,
                             colboot_halfwidth_pct_of_own_mean=100 * (lhi - llo) / 2 / abs(lit.mean()),
                             panel_seeded_naive=naive_panel, B_boot=2000, B_col=500))
            for r in RGRID:
                corr = float(W[tg][r] @ phi)
                pi2 = 1 - (1 - r) ** 2
                # yield: correction / naive = sum_{l>=2} l (1 - pi(l-1)/pi(l)) Phi_l / Phi_1; the l = 2 term is the
                # leading term 2 (1 - pi(1)/pi(2)) Phi_2 / Phi_1. It is given for every target as a reference.
                lead = 100 * 2 * (1 - r / pi2) * phi[2] / phi[1]
                tab.append(dict(family=f, target=tg, pi1=r, pi2=pi2, pi1_over_pi2=r / pi2, naive=naive,
                                corrected=corr, correction_pct=100 * (corr / naive - 1),
                                correction_pct_of_all_origins=100 * (corr - naive) / (naive + naive_panel),
                                yield_leading_term_l2_pct=lead, Phi2_over_Phi1=phi[2] / phi[1]))
        b = bounds[f]
        for lab, key in (("depth-only bound, plateau 15+", "bound"), ("its 95% interval, low", "bound_lo"),
                         ("its 95% interval, high", "bound_hi"), ("g-adjusted bound", "bound_g"),
                         ("depth-only bound, plateau 10+", "bound_p10"), ("pi(1) = 0.8", None)):
            r = 0.8 if key is None else min(b[key], 1.0)
            row = dict(family=f, bound=lab, pi1=r)
            for tg in targets:
                naive = float(W[tg][1.0] @ phi)
                row[f"{tg}_correction_pct"] = 100 * (float(weights(r, n, tg, n) @ phi) / naive - 1)
            bnd.append(row)
    sgt_rows = sgt_own_error(n)

    def write(path, rows):
        cols = list(rows[0].keys())
        with open(path, "w") as fh:
            fh.write("\t".join(cols) + "\n")
            for r_ in rows:
                fh.write("\t".join(f"{r_[c_]:.6g}" if isinstance(r_[c_], (float, np.floating)) else str(r_[c_])
                                   for c_ in cols) + "\n")
    write(os.path.join(OUT, "correction_size.tsv"), tab)
    write(os.path.join(OUT, "correction_size_naive_intervals.tsv"), ints)
    write(os.path.join(OUT, "correction_size_bounds.tsv"), bnd)
    write(os.path.join(OUT, "sgt8_own_error.tsv"), sgt_rows)
    for r_ in bnd:
        print(r_)
    for r_ in ints:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r_.items()})
    plot(tab, ints, bounds)


def plot(tab, ints, bounds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"yield": "#257de0", "gt1": "#f47230", "sgt8": "#00b894"}
    styles = {"yield": "-", "gt1": "--", "sgt8": "-."}
    names = {"yield": "yield of one more genome (t near 0)", "gt1": "growth, t = 1 (GT)",
             "sgt8": "growth, t = 8 (SGT on discovery spectrum)"}
    fig, axs = plt.subplots(1, 3, figsize=(13, 5.9), sharey=True)
    for ax, f in zip(axs, L.FAMILIES):
        b = bounds[f]
        for tg in ("sgt8", "gt1", "yield"):
            iv = [r for r in ints if r["family"] == f and r["target"] == tg][0]
            ax.axhspan(iv["boot_lo_pct"], iv["boot_hi_pct"], color=cols[tg], alpha=0.10, lw=0)
            for yv in (iv["boot_lo_pct"], iv["boot_hi_pct"]):
                ax.axhline(yv, color=cols[tg], ls=styles[tg], lw=0.8, alpha=0.8)
        for tg in ("yield", "gt1", "sgt8"):
            rr = [r for r in tab if r["family"] == f and r["target"] == tg]
            ax.plot([r["pi1"] for r in rr], [r["correction_pct"] for r in rr], styles[tg], color=cols[tg], lw=2,
                    label=names[tg])
        ax.axvspan(max(b["bound_lo"], 0.5), min(b["bound_hi"], 1.0), color="#999999", alpha=0.18, lw=0)
        ax.axvline(b["bound"], color="#191919", lw=1.2)
        ax.text(b["bound"] - 0.005, 0.97, f"depth-only\nbound {b['bound']:.3f}", transform=ax.get_xaxis_transform(),
                ha="right", va="top", fontsize=8, color="#191919")
        if f == "Alu":
            ax.axvline(b["bound_p10"], color="#191919", lw=1.0, ls=":")
            ax.text(b["bound_p10"] - 0.004, 0.12, f"bound with\nplateau 10+\n{b['bound_p10']:.3f}",
                    transform=ax.get_xaxis_transform(), ha="right", va="bottom", fontsize=8, color="#191919",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
        ax.axhline(0, color="#666666", lw=0.6)
        ax.set_xlim(0.5, 1.0)
        ax.set_title(f"{f}, ONT-only sites", fontsize=11)
        ax.set_xlabel("per-carrier discovery rate pi(1)")
        top = ax.secondary_xaxis("top", functions=(lambda x: 1 / (2 - x), lambda y: 2 - 1 / y))
        top.set_xticks([0.7, 0.8, 0.9, 0.95, 1.0])
        top.tick_params(labelsize=7.5)
        top.set_xlabel("pi(1)/pi(2) = 1/(2 - pi(1)) under nesting", fontsize=8)
        ax.grid(alpha=0.25, lw=0.5)
    axs[0].set_ylabel("correction of naive estimate (%)")
    axs[0].set_ylim(-62, 62)
    h, lab = axs[0].get_legend_handles_labels()
    import matplotlib.patches as mpatches
    h.append(mpatches.Patch(color="#257de0", alpha=0.25))
    lab.append("band between thin lines: naive 95% genome-bootstrap\ninterval of that target (same colour and dash)")
    h.append(mpatches.Patch(color="#999999", alpha=0.35))
    lab.append("grey: 95% interval of the depth-only bound")
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.085))
    fig.suptitle("Correction of the naive ONT-only estimates under nested ascertainment pi(k) = 1-(1-pi(1))^k, "
                 "908 genomes", fontsize=11)
    fig.text(0.5, 0.015, "pi(1) is not measured. The depth-only bound is an upper bound on pi(1) "
             "(1 - singleton shortfall against plateau depth), so the correction at the bound is a lower bound.\n"
             "The yield correction is led by 2(1 - pi(1)/pi(2)) Phi_2/Phi_1 (Phi_2/Phi_1 = 0.25, 0.21, 0.19 for "
             "Alu, L1, SVA) plus smaller terms for l >= 3. All curves use the full formula.\n"
             "t = 8 correction uses SGT and carries SGT's own error (see sgt8_own_error.tsv).",
             ha="center", fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.22, 1, 0.95))
    fig.savefig(os.path.join(OUT, "correction_size.png"), dpi=150)


if __name__ == "__main__":
    main()
