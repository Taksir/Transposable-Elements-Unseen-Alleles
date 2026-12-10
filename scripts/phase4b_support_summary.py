#!/usr/bin/env python3
"""Phase 4b test c (part 1b): summarise support_cells.tsv.gz (made by phase4b_support.py) -> results/phase4b/support_summary.tsv.
Groups: k1_908 (site k908==1, carrier in the 908), k1_967 (k967==1), k2_908, k3-5_908 (carriers in the 908), common_k908>=20 (random 600 sites per family)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4b_lib import *
c = pd.read_csv(os.path.join(W4B, "support_cells.tsv.gz"), sep="\t", keep_default_na=False, na_values=[""])
c["delly_has_rec"] = c.delly_rec.notna()
c["delly_af_rv"] = c.delly_RV / (c.delly_RV + c.delly_RR).replace(0, np.nan)
import scipy.sparse as sp
_rec = pd.read_csv(os.path.join(P4A, "delly_graph_records.tsv.gz"), sep="\t"); assert _rec.id.is_unique
_gt = sp.load_npz(os.path.join(P4A, "delly_graph_gt.npz")).tocsr(); _gt.data = (_gt.data >= 3).astype(np.int8); _gt.eliminate_zeros()
_nc = pd.Series(_gt.sum(axis=1).A1, index=_rec.id)           # number of the 967 samples with a DELLY GT carrier call at the record
c["delly_n_gt_carriers_967"] = c.delly_rec.map(_nc)
groups = {"k1_908": (c.k908 == 1) & c.in908, "k1_967": c.k967 == 1, "k2_908": (c.k908 == 2) & c.in908, "k3-5_908": c.k908.between(3, 5) & c.in908,
          "common_k908>=20": (c.k908 >= 20) & c.in908}
rows = []
def q(x, p): return float(np.nanpercentile(x, p)) if len(x) else np.nan
for g, m in groups.items():
    for f in FAMILIES + ["all"]:
        for o in ["ont_only", "panel_seeded", "all"]:
            s = c[m & ((c.family == f) if f != "all" else True) & ((c.origin == o) if o != "all" else True)]
            if len(s) == 0: continue
            r = dict(group=g, family=f, origin=o, n_cells=len(s), n_sites=s.site_id.nunique())
            def share(name, x, n):
                lo, hi = wilson(int(x), int(n)); r[name] = x / n if n else np.nan; r[name + "_lo"] = lo; r[name + "_hi"] = hi; r[name + "_n"] = int(n)
            # DELLY (graph-input, re-genotype at merged sites)
            share("delly_has_matched_record", s.delly_has_rec.sum(), len(s))
            d = s[s.delly_has_rec & s.delly_GT.notna()]
            share("delly_gt_carrier_given_rec", d.delly_GT.isin(["0/1", "1/0", "1/1"]).sum(), len(d))
            share("delly_ft_pass_given_rec", (d.delly_FT == "PASS").sum(), len(d))
            share("delly_RV_ge3_given_rec", (d.delly_RV >= 3).sum(), len(d))
            share("delly_RV_le1_given_rec", (d.delly_RV <= 1).sum(), len(d))
            dd = s.drop_duplicates("site_id"); dd = dd[dd.delly_has_rec]
            share("delly_site_carriers_eq_k967", (dd.delly_n_gt_carriers_967 == dd.k967).sum(), len(dd))
            share("delly_site_carriers_le_2xk967_plus1", (dd.delly_n_gt_carriers_967 <= 2 * dd.k967 + 1).sum(), len(dd))
            r["delly_site_n_gt_carriers_median"] = q(dd.delly_n_gt_carriers_967.values, 50); r["delly_site_n_gt_carriers_q75"] = q(dd.delly_n_gt_carriers_967.values, 75)
            r["delly_site_n_gt_carriers_q90"] = q(dd.delly_n_gt_carriers_967.values, 90)
            for nm in ("delly_RV", "delly_RR", "delly_DV", "delly_GQ", "delly_af_rv"):
                v = d[nm].dropna().values
                r[nm + "_median"] = q(v, 50); r[nm + "_q25"] = q(v, 25); r[nm + "_q75"] = q(v, 75)
            # Sniffles unfiltered 1,027 merge, and graph-input 967 file
            for tag in ("snu", "sng"):
                ok = s[s[f"{tag}_sample_in_file"]]
                share(f"{tag}_has_matched_record", ok[f"{tag}_rec"].sum(), len(ok))
                share(f"{tag}_entry_in_carrier_given_rec", (ok[f"{tag}_rec"] & ok[f"{tag}_entry"]).sum(), ok[f"{tag}_rec"].sum())
                share(f"{tag}_gt_carrier_in_carrier_given_rec", (ok[f"{tag}_rec"] & ok[f"{tag}_gtcarrier"]).sum(), ok[f"{tag}_rec"].sum())
                share(f"{tag}_gt_carrier_of_all_cells", ok[f"{tag}_gtcarrier"].sum(), len(ok))
                e = ok[ok[f"{tag}_rec"] & ok[f"{tag}_entry"]]
                v = e[f"{tag}_dv"].dropna().values
                r[f"{tag}_DV_median"] = q(v, 50); r[f"{tag}_DV_q25"] = q(v, 25); r[f"{tag}_DV_q75"] = q(v, 75)
                share(f"{tag}_DV_ge3_given_entry", (v >= 3).sum(), len(v))
            ok = s[s.sv_sample_in_file]
            share("svarp_gt_carrier_of_all_cells", ok.sv_gtcarrier.sum(), len(ok))
            rows.append(r)
S = pd.DataFrame(rows); S.to_csv(os.path.join(OUT4B, "support_summary.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250)
print(S[S.origin.isin(["ont_only"]) | (S.origin == "all")][["group", "family", "origin", "n_cells", "delly_has_matched_record", "delly_gt_carrier_given_rec", "delly_RV_median", "delly_af_rv_median",
        "delly_RV_ge3_given_rec", "snu_has_matched_record", "snu_gt_carrier_of_all_cells", "snu_DV_median", "sng_has_matched_record", "svarp_gt_carrier_of_all_cells"]].round(3).to_string())
