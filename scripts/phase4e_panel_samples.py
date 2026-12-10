#!/usr/bin/env python3
"""Phase 4e tasks 1-3. Task 1: which panel individuals are among the 967 / 908 (none of the 908 -> task 2 cannot be run).
Task 3 (what can still be done): per-sample distribution of panel_seeded k1-k5 counts and a re-run of the phase 4d depth GLM
for panel_seeded k classes with all sites vs sites not flagged (results/phase4e/site_quality_flags.tsv.gz).
Run after phase4e_quality_flags.py: python3 -I scripts/phase4e_panel_samples.py"""
import os, sys, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4d_lib import *
from scipy.special import gammaln
OUT = os.path.join(REPO, "results", "phase4e")
panel = os.path.join(VIENNA, "giggles-panel-biallelic.vcf.gz")
hdr = subprocess.run(f"zcat {panel} | grep -m1 '^#CHROM'", shell=True, capture_output=True, text=True, check=True).stdout.rstrip("\n").split("\t")[9:]
assert len(hdr) == 256
named = [h for h in hdr if not (h.startswith("SVarp_path") or h.startswith("sniffles_path") or h.startswith("delly_path"))]
paths = [h for h in hdr if h not in named]
assert len(named) == 44 and len(paths) == 212
st = pd.read_csv(os.path.join(RES, "sample_table.tsv"), sep="\t").set_index("sample")
rows = []
for h in named:
    r = st.loc[h] if h in st.index else None
    rows.append(dict(panel_sample=h, in_sample_table=r is not None, pop=(r["pop"] if r is not None else ""), super_pop=(r["super_pop"] if r is not None else ""),
                     in_vienna_sniffles_1027=int(r["vienna_sniffles_1027"]) if r is not None else 0, in_genotyped_967=int(r["vienna_genotyped_967"]) if r is not None else 0,
                     in_phased_908=int(r["vienna_phased_908"]) if r is not None else 0, in_hprc_r2_231=int(r["hprc_r2_231"]) if r is not None else 0))
pn = pd.DataFrame(rows); pn.to_csv(os.path.join(OUT, "panel_samples.tsv"), sep="\t", index=False)
ps = pd.Series({"named_assemblies": len(named), "pseudohaplotype_paths": len(paths), "SVarp_paths": sum(h.startswith("SVarp") for h in paths),
                "sniffles_paths": sum(h.startswith("sniffles") for h in paths), "delly_paths": sum(h.startswith("delly") for h in paths),
                "named_in_sample_table": int(pn.in_sample_table.sum()), "named_in_vienna_sniffles_1027": int(pn.in_vienna_sniffles_1027.sum()),
                "named_in_genotyped_967": int(pn.in_genotyped_967.sum()), "named_in_phased_908": int(pn.in_phased_908.sum()), "named_in_hprc_r2_231": int(pn.in_hprc_r2_231.sum())})
ps.to_csv(os.path.join(OUT, "panel_sample_overlap_summary.tsv"), sep="\t", header=["value"], index_label="item")
print(ps.to_string()); print(pn[pn.in_genotyped_967 == 1].to_string())

# ---- task 3
m, sa, Da = load()
fl = pd.read_csv(os.path.join(OUT, "site_quality_flags.tsv.gz"), sep="\t").set_index("id")
m["flag_any"] = m["id"].map(fl.flag_any).values.astype(bool)
X2 = design(sa); npb = sa.pbin.value_counts().to_dict()
b15 = (sa.pbin == "1-5").values  # not used; bin masks below
inb = (sa.bin == "1-5").values
rows = []; drows = []
for fam in ["Alu", "L1", "SVA", "all"]:
    for kc in ["k1", "k2", "k3-5", "k1-5"]:
        lo, hi = (1, 5) if kc == "k1-5" else KCLASSES[kc]
        for sites in ["all_sites", "unflagged_sites"]:
            sel = (m.k908.values >= lo) & (m.k908.values <= hi) & (m.origin.values == "panel_seeded")
            if fam != "all": sel &= (m.family.values == fam)
            if sites == "unflagged_sites": sel &= ~m.flag_any.values
            y = (Da[sel] >= 1).sum(0).astype(float)
            base = dict(family=fam, k_class=kc, sites=sites, n_sites=int(sel.sum()), total_count=int(y.sum()))
            r = pois(y, X2)
            for b in ["1-5", "6-9", "10-14"]:
                if r is None: rows.append(dict(base, depth_bin=b, rate_ratio=np.nan, ci_lo=np.nan, ci_hi=np.nan)); continue
                c, s = r.params[b], r.bse[b]
                rows.append(dict(base, depth_bin=b, n_samples=npb[b], rate_ratio=np.exp(c), ci_lo=np.exp(c - 1.96 * s), ci_hi=np.exp(c + 1.96 * s)))
            if sites == "all_sites":
                tot = y.sum(); o = np.argsort(-y)
                # raw mean per sample by depth bin and dispersion
                mean_in = y[inb].mean(); mean_pl = y[(sa.pbin == "15+").values].mean()
                drows.append(dict(base, share_top1_sample=y.max() / tot, share_top5_samples=np.sort(y)[-5:].sum() / tot, max_count=int(y.max()), median_count=float(np.median(y)),
                                  n_samples_zero=int((y == 0).sum()), dispersion_var_over_mean=float(y.var(ddof=1) / y.mean()) if y.mean() > 0 else np.nan,
                                  share_held_by_bin_1_5=float(y[inb].sum() / tot), share_of_samples_in_bin_1_5=float(inb.mean()),
                                  mean_per_sample_bin_1_5=float(mean_in), mean_per_sample_plateau_15plus=float(mean_pl),
                                  share_held_by_panel_samples=0.0, n_panel_samples_in_908=0))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "panel_seeded_lowk_depth_glm.tsv"), sep="\t", index=False, float_format="%.4g")
pd.DataFrame(drows).to_csv(os.path.join(OUT, "panel_seeded_lowk_per_sample_distribution.tsv"), sep="\t", index=False, float_format="%.4g")
# per-sample long table for panel_seeded k1-5 (Alu/L1/SVA) so counts can be checked
lt = []
for fam in ["Alu", "L1", "SVA"]:
    sel = (m.k908.values <= 5) & (m.k908.values >= 1) & (m.origin.values == "panel_seeded") & (m.family.values == fam)
    lt.append(pd.DataFrame(dict(sample=sa["sample"], group=sa.super_pop, depth_proxy=sa.depth, depth_bin=sa.bin, family=fam, count_k1_5=(Da[sel] >= 1).sum(0))))
pd.concat(lt).to_csv(os.path.join(OUT, "panel_seeded_k1_5_per_sample.tsv.gz"), sep="\t", index=False, compression="gzip")
# HWE expectation for a homozygous singleton: P(0 hets | n=908, 2 alt alleles) = 1/(2n-1)
n = 908; print("P(h=0|a=2,n=908) =", 1 / (2 * n - 1))
pd.Series({"p_hom_given_2_alt_alleles_n908_pooled_single_group": 1 / (2 * n - 1)}).to_csv(os.path.join(OUT, "hwe_expectation_singleton.tsv"), sep="\t", header=["value"], index_label="item")
