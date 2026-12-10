#!/usr/bin/env python3
"""Phase 4g task 1 (estimates): pi(1), pi(2), pi(3+) and pi(1)/pi(2) from the Delly-K split of C cells (see phase4g_delly_K.py for definitions).
Per K_-i class k in {0,1,2+}: N_k = A_k + B_k + C_k; u_k = (C_k/N_k - m)/(1 - m); pi(k+1) = 1 - u_k (class 2+ = pi(3+), pooled over k >= 2). 'pooled' row: one u for all classes (loss independent of K).
C_k: C cells with a Delly PASS carrier call are classified by Delly K (raw) or by Delly K mapped to K_-i with the A-cell confusion matrix (deconv, NNLS);
C cells without a call: 'same' = same distribution as C cells with a call; 'zero' = all at K = 0. m = common or rare (phase 4f). Intervals: percentile over 2,000 bootstrap resamples of samples."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4g_lib import *
from scipy.optimize import nnls
M = pd.read_pickle(os.path.join(W4G, "delly_K_merged.pkl"))
T = pd.read_csv(os.path.join(WORK, "phase4c", "threeway_cells.tsv.gz"), sep="\t", keep_default_na=False)
T = T[(T.config == "W200_R0.7") & (T.ac231 == 1) & (T.hethom == "het")].copy()
T["grp"] = np.where(T.status == "A", "A", np.where(T.status.str.startswith("B"), "B", "C"))
T = T.merge(M[["cid", "sample", "dK"]], on=["cid", "sample"], how="left"); T["dK"] = T.dK.fillna(-1).astype(int)
T["catK"] = np.where(T.grp == "A", T.site_k967 - 1, np.where(T.grp == "B", T.site_k967, -1))
T["kc"] = np.where(T.grp == "C", -1, np.minimum(T.catK, 2)); T["dc"] = np.where(T.dK >= 0, np.minimum(T.dK, 2), -1)
rng = np.random.default_rng(RNG_SEED)


def sample_counts(d):
    """per-sample count vector: A(3) B(3) Ccall(3) Cnocall(1) confusion(9) = 19"""
    A, B, Cc, Cn, Cm = counts(d)
    return np.concatenate([A, B, Cc, [Cn], Cm.ravel()])


def counts(d):
    """arrays: A_k (3), B_k (3), Ccall_dk (3), Cnocall (1), confusion A cells with call (3x3)"""
    A = np.array([((d.grp == "A") & (d.kc == k)).sum() for k in range(3)], float)
    B = np.array([((d.grp == "B") & (d.kc == k)).sum() for k in range(3)], float)
    Cc = np.array([((d.grp == "C") & (d.dc == k)).sum() for k in range(3)], float)
    Cn = float(((d.grp == "C") & (d.dc < 0)).sum())
    Cm = np.array([[((d.grp == "A") & (d.kc == i) & (d.dc == j)).sum() for j in range(3)] for i in range(3)], float)
    return A, B, Cc, Cn, Cm


def est(v, m, dist, nocall):
    A, B, Cc, Cn, Cm = v[0:3], v[3:6], v[6:9], v[9], v[10:19].reshape(3, 3)
    if dist == "deconv" and Cc.sum() > 0 and (Cm.sum(1) > 0).all():
        P = Cm / Cm.sum(1, keepdims=True)
        s, _ = nnls(P.T, Cc); Ck = s
    else:
        Ck = Cc.copy()
    if nocall == "same": Ck = Ck * (Ck.sum() + Cn) / max(Ck.sum(), 1e-9)
    else: Ck = Ck.copy(); Ck[0] += Cn
    N = A + B + Ck
    with np.errstate(all="ignore"):
        u = (Ck / N - m) / (1 - m)
        up = ((Ck.sum() / N.sum()) - m) / (1 - m)
    pi = 1 - u
    return dict(pi1=pi[0], pi2=pi[1], pi3p=pi[2], ratio=pi[0] / pi[1], pi_pooled=1 - up, C0_share=Ck[0] / Ck.sum() if Ck.sum() else np.nan, A0_share=A[0] / A.sum()), (A, B, Ck)


rows = []
for ds in (15, 10):
    for fam in FAMILIES:
        d0 = T[(T.family == fam) & (T.depth_proxy >= ds)]
        samples = d0["sample"].unique(); SC = np.array([sample_counts(d0[d0["sample"] == s]) for s in samples]); tot = SC.sum(0)
        for mname, mv in (("m_common", M_COMMON[fam]), ("m_rare", M_RARE[fam])):
            for dist in ("raw", "deconv"):
                for nocall in ("same", "zero"):
                    pt, (A, B, Ck) = est(tot, mv, dist, nocall); bs = []
                    for _ in range(2000):
                        sel = rng.integers(0, len(samples), len(samples)); bs.append(est(SC[sel].sum(0), mv, dist, nocall)[0])
                    bs = pd.DataFrame(bs); r = dict(plateau_ge=ds, family=fam, m_kind=mname, m=mv, dist=dist, nocall=nocall, n_samples=len(samples),
                                                    A_K0=A[0], A_K1=A[1], A_K2p=A[2], B_total=B.sum(), C_total=Ck.sum(), C_K0=Ck[0], C_K1=Ck[1], C_K2p=Ck[2])
                    for k in ("pi1", "pi2", "pi3p", "ratio", "pi_pooled", "C0_share"):
                        lo, hi = pctile(bs[k].values); r[k] = pt[k]; r[k + "_lo"] = lo; r[k + "_hi"] = hi
                    r["A0_share"] = pt["A0_share"]; rows.append(r)
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT4G, "delly_K_pi_estimates.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250)
print(R[(R.plateau_ge == 15)][["family", "m_kind", "dist", "nocall", "C_total", "C_K0", "C_K1", "C_K2p", "pi1", "pi1_lo", "pi1_hi", "pi2", "pi2_lo", "pi2_hi", "ratio", "ratio_lo", "ratio_hi", "pi_pooled"]].round(3).to_string())
# ---- test: is the Delly-K=0 share of C cells (with call) different from that of A cells (with call)?  Fisher exact + sample bootstrap of the difference
from scipy.stats import fisher_exact
Mm = M[M.has_call].copy(); out = []
for ds in (15, 10):
    for fam in FAMILIES + ["all"]:
        d = Mm[(Mm.depth_proxy >= ds) & ((Mm.family == fam) if fam != "all" else True)]
        a = d[d.group == "A"]; c = d[d.group == "C"]
        tab = [[int((c.dK == 0).sum()), int((c.dK > 0).sum())], [int((a.dK == 0).sum()), int((a.dK > 0).sum())]]
        samples = d["sample"].unique(); g = {s: x for s, x in d.groupby("sample")}; diffs = []
        for _ in range(2000):
            db = pd.concat([g[s] for s in rng.choice(samples, len(samples))]); cb = db[db.group == "C"]; ab = db[db.group == "A"]
            if len(cb) and len(ab): diffs.append((cb.dK == 0).mean() - (ab.dK == 0).mean())
        out.append(dict(plateau_ge=ds, family=fam, C_with_call=len(c), C_dK0=tab[0][0], A_with_call=len(a), A_dK0=tab[1][0], C_share_dK0=tab[0][0] / len(c), A_share_dK0=tab[1][0] / len(a),
                        diff=tab[0][0] / len(c) - tab[1][0] / len(a), diff_lo=pctile(diffs)[0], diff_hi=pctile(diffs)[1], fisher_p=fisher_exact(tab)[1]))
pd.DataFrame(out).to_csv(os.path.join(OUT4G, "delly_K_test_C_vs_A.tsv"), sep="\t", index=False); print(pd.DataFrame(out).round(3).to_string())
# ---- implied share of C cells at K_-i = 0 under the two limiting hypotheses (m = common), compared with the observed share among C cells with a Delly call
from phase4b_lib import wilson
out = []
for ds in (15, 10):
    for fam in FAMILIES:
        d = T[(T.family == fam) & (T.depth_proxy >= ds)]; A, B, Cc, Cn, Cm = counts(d); m = M_COMMON[fam]
        Ntot = A + B; Ct = Cc.sum() + Cn
        # (i) loss independent of K: C cells distributed like A+B cells (class shares of A+B)
        s_ind = Ntot[0] / Ntot.sum()
        # (ii) K_-i identification: all loss at K = 0, k>=1 classes have only the matching failures m*N_k
        ck_ge1 = m / (1 - m) * Ntot[1:].sum(); s_id = max(0.0, (Ct - ck_ge1) / Ct)
        lo, hi = wilson(int(Cc[0]), int(Cc.sum()))
        out.append(dict(plateau_ge=ds, family=fam, C_total=Ct, C_with_call=Cc.sum(), C_with_call_dK0=Cc[0], observed_share_K0_with_call=Cc[0] / Cc.sum(), obs_wilson_lo=lo, obs_wilson_hi=hi,
                        share_K0_if_no_call_all_K0=(Cc[0] + Cn) / Ct, implied_share_K0_loss_independent_of_K=s_ind, implied_share_K0_Kmi_identification=s_id, m_used=m))
pd.DataFrame(out).to_csv(os.path.join(OUT4G, "delly_K_implied_shares.tsv"), sep="\t", index=False); print(pd.DataFrame(out).round(3).to_string())
