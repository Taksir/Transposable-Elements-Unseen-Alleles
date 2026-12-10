"""Shared code for phases 5 and 6. Same-pipeline catalogue predictions; unit = locus, flag rule main (phase 3b)."""
import os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats, special
import phase3b_lib as L
from unseen import good_toulmin as GT, zou_lp, gravel, bootstrap as BT

ROOT = L.ROOT
OUT5 = os.path.join(ROOT, "results", "phase5"); OUT6 = os.path.join(ROOT, "results", "phase6")
W5 = "/home/user/tp2/work/phase5"
for p in (OUT5, OUT6, W5): os.makedirs(p, exist_ok=True)
FAM = L.FAMILIES
GROUPS5 = ["AFR", "AMR", "EAS", "EUR", "SAS"]
BINS = ["1-5", "6-9", "10-14", "15-19", "20-29", "30+"]
SEED = 20261210

_D = {}
def data():
    if "d" not in _D:
        _D["d"] = L.load_all()
    return _D["d"]

def samples():
    """908 samples with super_pop, depth proxy, depth bin, coverage."""
    sa = pd.read_csv(os.path.join(L.WORK, "mei_matrix_samples.tsv"), sep="\t")
    dep = pd.read_csv(os.path.join(ROOT, "results", "phase1", "vienna_sample_depth.tsv"), sep="\t").set_index("sample")
    sa["depth"] = sa["sample"].map(dep.median_dr_dv)
    sa["bin"] = pd.cut(sa.depth, [0, 6, 10, 15, 20, 30, np.inf], right=False, labels=BINS).astype(str)
    sa["coverage"] = 0.28 + 1.09 * sa.depth
    return sa

def cell(family, origin="all", unit="locus", flag="main", group="ALL"):
    return L.cell_matrix(data(), unit, family, origin, flag, group)

def spectrum_of(M, cols):
    K = np.asarray(M[:, cols].sum(1)).ravel().astype(np.int64)
    return np.bincount(K, minlength=len(cols) + 1).astype(float)

def spec_from_K(K, n):
    return np.bincount(K, minlength=n + 1)[:n + 1].astype(float)

def rarefy(Acar, N, n):
    """Exact E[#loci with >=1 carrier] in a random n-subset of N, given carrier counts Acar of each locus (array)."""
    A = np.asarray(Acar)
    cnt = np.bincount(A, minlength=N + 1).astype(float)
    a = np.arange(N + 1)
    with np.errstate(all="ignore"):
        lp = special.gammaln(N - a + 1) - special.gammaln(n + 1) - special.gammaln(N - a - n + 1) - (special.gammaln(N + 1) - special.gammaln(n + 1) - special.gammaln(N - n + 1))
    pabs = np.where(N - a >= n, np.exp(lp), 0.0)
    return float((cnt[1:] * (1 - pabs[1:])).sum())

def rarefy_phi1(Acar, N, n):
    """Exact E[Phi_1] in a random n-subset."""
    A = np.asarray(Acar); cnt = np.bincount(A, minlength=N + 1).astype(float); a = np.arange(N + 1)
    with np.errstate(all="ignore"):
        lp = np.log(a) + special.gammaln(N - a + 1) - special.gammaln(n - 1 + 1) - special.gammaln(N - a - (n - 1) + 1) - (special.gammaln(N + 1) - special.gammaln(n + 1) - special.gammaln(N - n + 1))
    v = np.where((a >= 1) & (N - a >= n - 1), np.exp(lp), 0.0)
    return float((cnt * v).sum())

def predict(phi, n, ms, est=("gt", "sgt_p", "sgt_b", "zou", "gravel"), zou_kw=None):
    """Predicted NEW loci for added m in ms, by estimator. Returns dict name -> array (nan where not defined)."""
    ms = np.asarray(ms, int); t = ms / n; out = {}
    if "gt" in est:
        out["gt"] = np.array([GT.good_toulmin(phi, n, x) if x <= 1 else np.nan for x in t])
    if "sgt_p" in est:
        out["sgt_p"] = np.array([GT.sgt(phi, n, x, "poisson") for x in t])
    if "sgt_b" in est:
        out["sgt_b"] = np.array([GT.sgt(phi, n, x, "binomial") for x in t])
    if "zou" in est:
        try:
            f = zou_lp.fit(phi, n, m_max=int(ms.max()), **(zou_kw or {})); out["zou"] = np.asarray(zou_lp.predict(f, ms, 1), float)
        except Exception:
            out["zou"] = np.full(len(ms), np.nan)
    if "gravel" in est:
        try:
            M = n + int(ms.max()); p = gravel.choose_p(phi, n, M)
            lo, hi, _ = gravel.gravel_lp(phi, n, ms, r=1, M=M, p=p)
            out["gravel_lo"], out["gravel_hi"] = np.asarray(lo, float), np.asarray(hi, float)
        except Exception:
            out["gravel_lo"] = out["gravel_hi"] = np.full(len(ms), np.nan)
    return out

def pct(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0: return [np.nan] * 5
    return [x.mean(), x.std(ddof=1) if len(x) > 1 else np.nan, np.percentile(x, 2.5), np.percentile(x, 97.5), len(x)]
