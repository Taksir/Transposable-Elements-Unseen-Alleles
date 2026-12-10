"""CORRECTED version (Request X): a from strata of child_truth_corrected_C_share.tsv (both-parent children; all-25 with a parent Delly carrier; uncorrected all-25 for comparison). Original docstring follows.
Phase 4g task 4 (second part): parent design pi_A, pi_B (estimators as in phase4f_parent_pi.py) with a from the truth side.
x = a/2, pi_A = x/(1-x) * sum O / (sum S - sum mu_S) = a/(2-a) * ...; pi_B = x * sum mu_O / (sum S - sum mu_S).
Variants of a (per family and k class; k1 uses the HPRC count-1 entry share, k2 and k3-5 the HPRC count 2-5 share from results/phase4g/child_truth_C_share.tsv, stratum all):
  a_4f        : as in 4f (child assembly shows the transmitted allele, from the panel_seeded singleton test, divided by 1 - f_bg).
  a_truth     : a_4f * (1 - notP), notP = share of child-assembly alleles with NO panel_seeded catalogue site (child_truth_C_share.tsv, notP_share).
  a_entry_only: 1 - notP (assembly shows the allele with probability 1).
  a_truth_C   : a_4f * (1 - C), C = share with no catalogue site at all.
Bootstrap (500): parents and non-parents with replacement, GLM refit; a_4f from Beta(h+.5, n-h+.5); entry from Beta on the child-cell counts."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4g_lib import *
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
tb = pd.read_csv(os.path.join(OUT4F, "transmission_a_by_family.tsv"), sep="\t")
tbp = tb[(tb.family == "all") & (tb.origin == "panel_seeded")].iloc[0]; h, n = int(tbp.n_child_carries), int(tbp.n_used)
CT = pd.read_csv(os.path.join(OUT4G, "child_truth_corrected_C_share.tsv"), sep="\t"); CT["ac_class"] = CT.ac_class.astype(str); CTall = CT
counts = {}
for rule in ("off", "main"):
    kp = keep_mask(m.id.values, m.origin.values, rule)
    for f in FAMILIES:
        for kc in KC:
            lo, hi = KCLASSES[kc]
            for og in ("ont_only", "panel_seeded"):
                sel = kp & (m.k908.values >= lo) & (m.k908.values <= hi) & (m.family.values == f) & (m.origin.values == og)
                het = (Da[sel] == 1); npr = npar[sel]
                counts[(rule, f, kc, og)] = np.where(isp[None, :], (het & (npr == 1)[:, None]), (het & (npr == 0)[:, None])).sum(0).astype(float)


def sums(rule, f, kc, pidx, oidx):
    o = {}
    for og in ("ont_only", "panel_seeded"):
        y = counts[(rule, f, kc, og)]; o[og] = (y[pidx].sum(), fit_pred(y[oidx], Xd[oidx], Xd[pidx], pen).sum())
    return o["ont_only"][0], o["panel_seeded"][0], o["ont_only"][1], o["panel_seeded"][1]


def pis(a, OP, SP, muO, muS):
    x = a / 2; ex = SP - muS
    return (x / (1 - x) * OP / ex, x * muO / ex) if ex > 0 and x < 1 else (np.nan, np.nan)


rng = np.random.default_rng(RNG_SEED); oth = np.where(~isp)[0]; NB = 500; res = []
VARS = ["a_4f", "a_both_parents", "a_parent_delly_carrier", "a_uncorrected_all25"]
STR = {"a_both_parents": "both_parents_in_908", "a_parent_delly_carrier": "all_25_parent_delly_carrier", "a_uncorrected_all25": "all_25_children"}
for rule in ("off", "main"):
    for pset in ("all33", "excl_proxy_lt10"):
        pidx0 = np.where(isp & ((dep >= 10) if pset != "all33" else True))[0]
        s_tot = sum(counts[(rule, f, "k1", "panel_seeded")][pidx0].sum() for f in FAMILIES); mu_tot = sum(sums(rule, f, "k1", pidx0, oth)[3] for f in FAMILIES); fbg = mu_tot / s_tot
        boots = [(pidx0[rng.integers(0, len(pidx0), len(pidx0))], oth[rng.integers(0, len(oth), len(oth))], rng.beta(h + .5, n - h + .5), rng.random(2)) for _ in range(NB)]
        for f in FAMILIES:
            store = {}
            for kc in KC:
                acl = "1" if kc == "k1" else "2-5"; a4 = min(1.0, (h / n) / (1 - fbg)); NC = {}
                for v, stn in STR.items():
                    r_ = CTall[(CTall.family == f) & (CTall.ac_class == acl) & (CTall.stratum == stn)].iloc[0]; NC[v] = (int(r_.n_cells), int(r_.n_C))
                aval = {"a_4f": a4}
                for v in STR: aval[v] = a4 * (1 - NC[v][1] / NC[v][0])
                pt = sums(rule, f, kc, pidx0, oth); bt = [sums(rule, f, kc, pb, ob) for (pb, ob, ab, ub) in boots]
                for v in VARS:
                    pa, pb_ = pis(aval[v], *pt); ba = []; bb = []
                    for (pb, ob, ab, ub), s4 in zip(boots, bt):
                        a4b = min(1.0, ab / (1 - fbg)); av = a4b if v == "a_4f" else a4b * rng.beta(NC[v][0] - NC[v][1] + .5, NC[v][1] + .5)
                        x1, x2 = pis(av, *s4); ba.append(x1); bb.append(x2)
                    store[(kc, v)] = (pa, pb_, np.array(ba), np.array(bb))
                    res.append(dict(rule=rule, parent_set=pset, family=f, k_class=kc, a_variant=v, n_cells_for_a=(NC[v][0] if v in NC else np.nan), n_C_for_a=(NC[v][1] if v in NC else np.nan), a_used=aval[v], x=aval[v] / 2, n_parents=len(pidx0), parents_ont_only=pt[0], parents_panel_seeded=pt[1], mu_ont_only=pt[2], mu_panel_seeded=pt[3],
                                    pi_A=pa, pi_A_lo=pctile(ba)[0], pi_A_hi=pctile(ba)[1], pi_B=pb_, pi_B_lo=pctile(bb)[0], pi_B_hi=pctile(bb)[1]))
            for v in VARS:
                for en, ii in (("pi_A", 0), ("pi_B", 1)):
                    rr = store[("k1", v)][2 + ii] / store[("k2", v)][2 + ii]
                    pt1 = store[("k1", v)][ii] / store[("k2", v)][ii]
                    res.append(dict(rule=rule, parent_set=pset, family=f, k_class="ratio_k1_over_k2", a_variant=v, **{en: pt1, en + "_lo": pctile(rr)[0], en + "_hi": pctile(rr)[1]}))
        print(rule, pset, round(time.time() - t0), "s", flush=True)
R = pd.DataFrame(res); R.to_csv(os.path.join(OUT4G, "parent_design_pi_a_corrected.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250)
print(R[(R.rule == "off") & (R.parent_set == "all33")][["family", "k_class", "a_variant", "a_used", "pi_A", "pi_A_lo", "pi_A_hi", "pi_B", "pi_B_lo", "pi_B_hi"]].round(3).to_string())
