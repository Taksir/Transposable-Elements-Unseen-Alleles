#!/usr/bin/env python3
"""Phase 4d task 5 numbers: upper bound on the false-positive share of Alu singletons from HPRC precision relative to the common-site ceiling.
Singleton precision p_s (Alu, ont_only, k1; kdef 908, W200_R0.7) and ceiling c (Alu, all origins, k>5). If p_s = c * (1 - f), f = 1 - p_s / c.
Upper bound of f uses the lower interval limit of p_s (Wilson, and sample bootstrap) with c at its point estimate; second column uses the
upper limit of c as well (conservative)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4d_lib import *
P = pd.read_csv(os.path.join(REPO, "results", "phase4b", "hprc_precision_pooled.tsv"), sep="\t")
P = P[(P.kdef == 908) & (P.cell_type == "carrier") & (P.vienna_genotype == "any") & (P.config == "W200_R0.7") & (P.family == "Alu")]
g = lambda o, k: P[(P.origin == o) & (P.k_class == k)].iloc[0]
s = g("ont_only", "k1"); c = g("all", "k>5"); ps = g("panel_seeded", "k1"); pc = g("panel_seeded", "k>5")
rows = []
for nm, lo, hi in [("wilson", s.wilson_lo, s.wilson_hi), ("sample_bootstrap", s.sample_bootstrap_lo, s.sample_bootstrap_hi)]:
    rows.append(dict(interval=nm, singleton_hit=int(s.n_hit), singleton_n=int(s.n_cells_used), singleton_precision=s.share, singleton_lo=lo, singleton_hi=hi,
                     ceiling_precision=c.share, ceiling_lo=c.wilson_lo, ceiling_hi=c.wilson_hi, fp_share_point=1 - s.share / c.share,
                     fp_share_upper_bound=1 - lo / c.share, fp_share_upper_bound_conservative=1 - lo / c.wilson_hi))
B = pd.DataFrame(rows); B.to_csv(f"{OUT}/hprc_singleton_fp_bound.tsv", sep="\t", index=False, float_format="%.4g"); print(B.T.to_string())
print("panel_seeded k1 Alu:", int(ps.n_hit), "/", int(ps.n_cells_used), ps.share, ps.wilson_lo, ps.wilson_hi, "; panel_seeded k>5:", pc.share)
