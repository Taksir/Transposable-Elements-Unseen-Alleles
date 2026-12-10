#!/usr/bin/env python3
"""Phase 4g task 2 (part 2): split of the C share by HPRC count class into three parts, for plateau >= 10 and >= 15.
For each count class c (1, 2-5, 6-20, >20), family f:  c_C = C / (A + B + C) (phase 4c cells, W200_R0.7; het cells for count 1, het + hom for the others);
  call_C = share of lifted C cells with a strong raw call (strong_union: Sniffles unfiltered or graph GT carrier, or Delly PASS carrier);  call_A = same for A cells; bg = same for non-carrier controls at C loci;
  s = (call_C - bg) / (call_A - bg)   (raw-call support of C cells, scaled by the detection rate of catalogued alleles; clipped to [0, 1]);  near = share of C cells with a carried catalogue site within 1 kb (matching miss).
  M_c (matching failure)         = c_C * near
  L_c (site-level loss, supported by a raw call) = c_C * (1 - near) * s
  U_c (no raw support, no near site: label/assembly error or undetectable) = c_C * (1 - near) * (1 - s)
Assumptions (written in the README): (1) a real allele with no catalogue site is detected by a raw call at the A-cell rate; (2) L at count > 20 does not depend on k and is applied to all classes (k-independent loss L_ind = L_{>20});
(3) k-dependent loss at class c = L_c - L_ind (can be negative); (4) matching misses beyond the 1-kb proxy are in U. Bootstrap: 2,000 resamples of samples (cells of a sample kept together)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4g_lib import *
T = pd.read_csv(os.path.join(WORK, "phase4c", "threeway_cells.tsv.gz"), sep="\t", keep_default_na=False)
T = T[T.config == "W200_R0.7"].copy(); T["grp"] = np.where(T.status == "A", "A", np.where(T.status.str.startswith("B"), "B", "C"))
T = T[((T.ac_class == "1") & (T.hethom == "het")) | ((T.ac_class != "1") & T.hethom.isin(["het", "hom"]))]
R1 = pd.read_csv(os.path.join(W4F, "rawcalls_cells.tsv.gz"), sep="\t", dtype={"chrom": str}, keep_default_na=False); R1 = R1[(R1.hethom == "het") | (R1.group.str.startswith("noncarrier"))].assign(ac_class="1")
RK = pd.read_csv(os.path.join(W4G, "rawcells_k.tsv.gz"), sep="\t", dtype={"chrom": str}, keep_default_na=False)
RC = pd.concat([R1[["sample", "group", "family", "ac_class", "depth_proxy", "strong_union", "near_cat_carried_1kb"]], RK[["sample", "group", "family", "ac_class", "depth_proxy", "strong_union", "near_cat_carried_1kb"]]])
CL = ["1", "2-5", "6-20", ">20"]
rng = np.random.default_rng(RNG_SEED)


def per_sample(fam, ds):
    t = T[(T.depth_proxy >= ds) & ((T.family == fam) if fam != "all" else True)]; r = RC[(RC.depth_proxy >= ds) | RC.group.str.startswith("noncarrier")]
    r = r[(r.family == fam) if fam != "all" else slice(None)] if fam != "all" else r
    smp = sorted(set(t["sample"]) | set(r["sample"])); out = {}
    for c in CL:
        tc = t[t.ac_class == c]; rc = r[r.ac_class == c]
        cols = np.zeros((len(smp), 9)); ix = {s: i for i, s in enumerate(smp)}
        for s, g in tc.groupby("sample"):
            cols[ix[s], 0] = len(g); cols[ix[s], 1] = (g.grp == "C").sum()
        for s, g in rc[rc.group == "C"].groupby("sample"): cols[ix[s], 2] = len(g); cols[ix[s], 3] = g.strong_union.sum(); cols[ix[s], 8] = g.near_cat_carried_1kb.sum()
        for s, g in rc[rc.group == "A"].groupby("sample"): cols[ix[s], 4] = len(g); cols[ix[s], 5] = g.strong_union.sum()
        for s, g in rc[rc.group == "noncarrier_at_C_locus"].groupby("sample"): cols[ix[s], 6] = len(g); cols[ix[s], 7] = g.strong_union.sum()
        out[c] = cols
    return out


def comp(v):
    N, C, Cl, Cc, Al, Ac, Bl, Bc, nr = v
    cC = C / N; callC = Cc / Cl; callA = Ac / Al; bg = Bc / Bl if Bl else 0.0
    s = np.clip((callC - bg) / (callA - bg), 0, 1); near = nr / Cl
    return dict(C_share=cC, call_C=callC, call_A=callA, bg=bg, support_s=s, near=near, M=cC * near, L=cC * (1 - near) * s, U=cC * (1 - near) * (1 - s))


rows = []
for ds in (10, 15):
    for fam in FAMILIES + ["all"]:
        ps = per_sample(fam, ds); n = len(next(iter(ps.values())))
        pts = {c: comp(ps[c].sum(0)) for c in CL}
        bs = {c: [] for c in CL}; bk = {c: [] for c in CL}
        for _ in range(2000):
            k = rng.integers(0, n, n)
            cc = {c: comp(ps[c][k].sum(0)) for c in CL}
            for c in CL: bs[c].append(cc[c]); bk[c].append(cc[c]["L"] - cc[">20"]["L"])
        for c in CL:
            r = dict(plateau_ge=ds, family=fam, hprc_count_class=c, n_samples=n, n_cells_total=int(ps[c][:, 0].sum()), n_C=int(ps[c][:, 1].sum()), n_C_lifted=int(ps[c][:, 2].sum()), n_C_with_raw_call=int(ps[c][:, 3].sum()), n_A_lifted=int(ps[c][:, 4].sum()), n_bg=int(ps[c][:, 6].sum()))
            for k, v in pts[c].items():
                b = [x[k] for x in bs[c]]; r[k] = v; r[k + "_lo"], r[k + "_hi"] = pctile(b)
            r["L_k_dependent_vs_gt20"] = pts[c]["L"] - pts[">20"]["L"]; r["L_k_dep_lo"], r["L_k_dep_hi"] = pctile(bk[c]); r["L_k_independent_gt20"] = pts[">20"]["L"]
            rows.append(r)
D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT4G, "C_decomposition_by_count_class.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250)
print(D[D.plateau_ge == 10][["family", "hprc_count_class", "n_C", "C_share", "call_C", "call_A", "bg", "support_s", "near", "M", "L", "U", "L_k_dependent_vs_gt20", "L_k_dep_lo", "L_k_dep_hi"]].round(3).to_string())
