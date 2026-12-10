#!/usr/bin/env python3
"""Phase 4f task (a): parent design for pi(k).
Setting. 33 parents (in the 908) of the 39 panel children. A het allele a parent carries is transmitted to the panel child with probability 1/2; if the child's assembly shows it (probability a,
phase4f_transmission_a.py) the allele is in the graph panel, so a site with it is panel_seeded whatever the cohort detected. Define x = a/2.
For a parent p and a site class (family, k908 class, het cells, sites where p is the only panel-parent carrier; for non-parent samples: sites with no panel-parent carrier, so that transmissions of parents
do not enter the background): T = latent number of such alleles; E[O_p] = T (1-x) pi (ont_only cells), E[S_p] = T x + bg_p (panel_seeded cells; bg_p = panel-seeded cells that do not come from the child).
bg_p and the expected T pi of a non-parent with the same population and depth are estimated from the 875 non-parent samples: Poisson GLM, count ~ intercept + depth bin (1-5, 6-9, 10-14, 15+) + 26 population dummies
(ridge penalty lambda = 1 on the population dummies only, fixed, not tuned), predicted for each parent (mu_O(p), mu_S(p)). Estimators (sums over the parents):
  pi_A = x/(1-x) * sum O_p / (sum S_p - sum mu_S(p))                   (within parents; needs no model for T pi)
  pi_B = x * sum mu_O(p) / (sum S_p - sum mu_S(p))                      (parents' transmitted excess against the non-parent ont_only rate)
  check: sum O_p / sum mu_O(p) estimates 1 - x.
Bootstrap (500): parents and non-parents resampled with replacement, GLM refit each time; a drawn from Beta(h+.5, n-h+.5) of the panel_seeded singleton test and divided by (1 - f_bg), f_bg = sum mu_S/sum S at k1, all families.
Flag rule: 'off', 'main', 'sens' (phase4f_lib.keep_mask) removes sites before counting."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4f_lib import *
from phase4d_lib import load, KCLASSES
t0 = time.time()
m, sa, Da = load()
ped = pd.read_csv(PED3202, sep=r"\s+", dtype=str).set_index("SampleID")
sa["pop"] = sa["sample"].map(ped.Population); assert sa["pop"].notna().all()
pp = panel_parents(); par = sorted(set(pp[pp.in_908].parent))
isp = sa["sample"].isin(par).values; assert isp.sum() == 33 and sa["pop"].nunique() == 26
pops = sorted(sa["pop"].unique())
carr = Da >= 1; npar = carr[:, isp].sum(1)
dep = sa.depth.values
parent_lt10 = isp & (dep < 10)
Xd = np.column_stack([np.ones(len(sa))] + [(sa.pbin == b).values.astype(float) for b in ("1-5", "6-9", "10-14")] + [(sa["pop"] == p).values.astype(float) for p in pops])
LAMBDA = 1.0
pen = np.array([0.0] * 4 + [LAMBDA] * len(pops))


def fit_pred(y, X, Xnew, pen):
    b = np.zeros(X.shape[1]); b[0] = np.log(max(y.mean(), 1e-3))
    for _ in range(40):
        eta = X @ b; mu = np.exp(np.clip(eta, -20, 20)); z = eta + (y - mu) / mu
        A = X.T @ (X * mu[:, None]) + np.diag(pen) + 1e-9 * np.eye(len(b)); bn = np.linalg.solve(A, X.T @ (mu * z))
        if np.abs(bn - b).max() < 1e-8: b = bn; break
        b = bn
    return np.exp(Xnew @ b)


KC = ["k1", "k2", "k3-5"]
# transmission test (b)
tb = pd.read_csv(os.path.join(OUT4F, "transmission_a_by_family.tsv"), sep="\t")
tbp = tb[(tb.family == "all") & (tb.origin == "panel_seeded")].iloc[0]
h, n = int(tbp.n_child_carries), int(tbp.n_used)
print("panel_seeded singleton test: ", h, n, flush=True)
counts = {}
rows_counts = []
for rule in RULES:
    kp = keep_mask(m.id.values, m.origin.values, rule)
    for f in FAMILIES:
        for kc in KC:
            lo, hi = KCLASSES[kc]
            for og in ("ont_only", "panel_seeded"):
                sel = kp & (m.k908.values >= lo) & (m.k908.values <= hi) & (m.family.values == f) & (m.origin.values == og)
                het = (Da[sel] == 1); npr = npar[sel]
                y = np.where(isp[None, :], (het & (npr == 1)[:, None]), (het & (npr == 0)[:, None])).sum(0).astype(float)
                counts[(rule, f, kc, og)] = y
    # raw replicate of a hand calculation: any genotype, no site constraint, k1 only
    for f in FAMILIES:
        for og in ("ont_only", "panel_seeded"):
            sel = kp & (m.k908.values == 1) & (m.family.values == f) & (m.origin.values == og)
            y = (Da[sel] >= 1).sum(0)
            rows_counts.append(dict(rule=rule, family=f, origin=og, k_class="k1", genotype="any", site_constraint="none", n_parents=int(isp.sum()), parents_total=int(y[isp].sum()),
                                    parents_per_sample=y[isp].mean(), others_n=int((~isp).sum()), others_per_sample=y[~isp].mean()))
pd.DataFrame(rows_counts).to_csv(os.path.join(OUT4F, "parent_design_raw_counts_any_genotype.tsv"), sep="\t", index=False)


def estimate(rule, f, kc, pset, pidx, oidx, a, fbg_override=None):
    """pidx/oidx: sample indices (with repetition). Returns dict of sums and estimators."""
    out = {}
    for og in ("ont_only", "panel_seeded"):
        y = counts[(rule, f, kc, og)]
        mu = fit_pred(y[oidx], Xd[oidx], Xd[pidx], pen)
        out[og] = (y[pidx].sum(), mu.sum())
    OP, muO = out["ont_only"]; SP, muS = out["panel_seeded"]
    return OP, SP, muO, muS


rng = np.random.default_rng(RNG_SEED)
oth = np.where(~isp)[0]
res = []
NB = 500
for rule in RULES:
    for pset in ("all33", "excl_proxy_lt10"):
        pidx0 = np.where(isp & ((dep >= 10) if pset != "all33" else True))[0]
        # f_bg at k1, all families (point), used for a correction
        s_tot = sum(counts[(rule, f, "k1", "panel_seeded")][pidx0].sum() for f in FAMILIES)
        mu_tot = sum(estimate(rule, f, "k1", pset, pidx0, oth, 0)[3] for f in FAMILIES)
        fbg = mu_tot / s_tot
        a_pt = min(1.0, (h / n) / (1 - fbg))
        boots = []
        for b in range(NB):
            pb = pidx0[rng.integers(0, len(pidx0), len(pidx0))]; ob = oth[rng.integers(0, len(oth), len(oth))]
            ab = rng.beta(h + .5, n - h + .5); boots.append((pb, ob, ab))
        for f in FAMILIES:
            pt = {}
            for kc in KC:
                for xs_name, a_val in (("a_measured", a_pt), ("a_1", 1.0)):
                    x = a_val / 2
                    OP, SP, muO, muS = estimate(rule, f, kc, pset, pidx0, oth, a_val)
                    ex = SP - muS
                    pa = x / (1 - x) * OP / ex if ex > 0 else np.nan; pb_ = x * muO / ex if ex > 0 else np.nan
                    ba, bb, bo = [], [], []
                    for (pb, ob, ab) in boots:
                        a_b = min(1.0, ab / (1 - fbg)) if xs_name == "a_measured" else 1.0
                        xb = a_b / 2
                        o, s, mo, ms = estimate(rule, f, kc, pset, pb, ob, a_b)
                        exb = s - ms
                        ba.append(xb / (1 - xb) * o / exb if exb > 0 else np.nan); bb.append(xb * mo / exb if exb > 0 else np.nan); bo.append(o / mo if mo > 0 else np.nan)
                    pt[(kc, xs_name)] = (pa, pb_, ba, bb)
                    res.append(dict(rule=rule, parent_set=pset, family=f, k_class=kc, x_source=xs_name, a_used=a_val, x=x, n_parents=len(pidx0), n_others=len(oth), parents_ont_only=OP, parents_panel_seeded=SP,
                                    mu_ont_only_parents=muO, mu_panel_seeded_parents=muS, panel_seeded_excess=ex, share_panel_seeded_background=muS / SP if SP else np.nan,
                                    ratio_O_obs_over_pred=OP / muO if muO else np.nan, ratio_O_lo=pctile(bo)[0], ratio_O_hi=pctile(bo)[1],
                                    pi_A=pa, pi_A_lo=pctile(ba)[0], pi_A_hi=pctile(ba)[1], pi_B=pb_, pi_B_lo=pctile(bb)[0], pi_B_hi=pctile(bb)[1],
                                    pi_A_boot_n_finite=int(np.isfinite(ba).sum())))
            for xs_name in ("a_measured", "a_1"):
                for est_name, ii in (("pi_A", 0), ("pi_B", 1)):
                    r1 = np.array(pt[("k1", xs_name)][2 + ii], float); r2 = np.array(pt[("k2", xs_name)][2 + ii], float)
                    rr = r1 / r2
                    res.append(dict(rule=rule, parent_set=pset, family=f, k_class="ratio_k1_over_k2", x_source=xs_name, a_used=np.nan, x=np.nan, n_parents=len(pidx0), n_others=len(oth),
                                    pi_A=pt[("k1", xs_name)][ii] / pt[("k2", xs_name)][ii] if est_name == "pi_A" else np.nan,
                                    pi_A_lo=pctile(rr)[0] if est_name == "pi_A" else np.nan, pi_A_hi=pctile(rr)[1] if est_name == "pi_A" else np.nan,
                                    pi_B=pt[("k1", xs_name)][ii] / pt[("k2", xs_name)][ii] if est_name == "pi_B" else np.nan,
                                    pi_B_lo=pctile(rr)[0] if est_name == "pi_B" else np.nan, pi_B_hi=pctile(rr)[1] if est_name == "pi_B" else np.nan))
        print(rule, pset, round(time.time() - t0), "s", flush=True)
R = pd.DataFrame(res)
R.to_csv(os.path.join(OUT4F, "parent_design_pi.tsv"), sep="\t", index=False)
print(R[(R.rule == "off") & (R.x_source == "a_measured") & (R.parent_set == "all33")][["family", "k_class", "parents_ont_only", "parents_panel_seeded", "mu_panel_seeded_parents", "ratio_O_obs_over_pred", "pi_A", "pi_A_lo", "pi_A_hi", "pi_B", "pi_B_lo", "pi_B_hi"]].to_string())
