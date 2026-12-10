#!/usr/bin/env python3
"""Phase 4b test b: precision of Vienna MEI carrier calls against the sample's own HPRC r2 assembly (CHM13 wave VCF).
Samples: 42 shared Vienna-967 x HPRC-r2 samples minus the 1 assembly that is in the graph panel (41 samples).
For each (site, carrier sample) cell (autosomal sites, Vienna dosage >= 1, HPRC genotype not missing) the cell is a hit when the sample's
HPRC genotype carries an insertion allele >= 50 bp within +-W bp (CHM13 POS) of the site with length ratio >= R (R=0: no length test).
Config tag W<window>_R<ratio>. k classes: k1, k2, k3-5, k>5 by number of carriers among the 908 (kdef=908; only samples in the 908) or among the 967 (kdef=967).
Outputs (results/phase4b): hprc_precision_pooled.tsv (all 9 configs, with Wilson and sample-bootstrap intervals; cell_type=carrier plus noncarrier background),
hprc_precision_per_sample.tsv (primary config W200_R0.7), hprc_samples.tsv."""
import os, sys, re, itertools
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4b_lib import *
sites, s967, in908, G = load_all()
ix967 = {s: i for i, s in enumerate(s967)}
hs = open(os.path.join(W4B, "hprc_shared_samples.txt")).read().split()
panel44 = {s for s in vcf_samples(os.path.join(VIENNA, "giggles-panel-biallelic.vcf.gz")) if re.fullmatch(r"(HG|NA)\d+", s)}
keep = np.array([s not in panel44 for s in hs]); assert keep.sum() == 41, keep.sum()
samp = [s for s, k in zip(hs, keep) if k]
sc = np.array([ix967[s] for s in samp]); s_in908 = in908[sc]
print("41 samples; in 908:", int(s_in908.sum()))
pd.DataFrame(dict(sample=samp, in_908=s_in908.astype(int), hprc_assembly_in_graph_panel=0)).to_csv(os.path.join(OUT4B, "hprc_samples.tsv"), sep="\t", index=False)
# HPRC alleles
A = pd.read_csv(os.path.join(W4B, "hprc_ins_alleles.tsv"), sep="\t", header=None, names=["chrom", "pos", "len", "st"], dtype={"chrom": str, "st": str})
ST = np.array([[int(c) for c in s] for s in A.st], dtype=np.int8)[:, keep]       # alleles x 41; 1 carried, 0 not, 9 missing
A = A.drop(columns="st")
byc = {c: (g.index.values, g.pos.values, g.len.values) for c, g in A.groupby("chrom")}
for c in byc:
    o = np.argsort(byc[c][1], kind="stable"); byc[c] = tuple(x[o] for x in byc[c])
WINS = [50, 200, 500]; RAT = [0.5, 0.7, 0.0]
cfgs = [(w, r) for w in WINS for r in RAT]
nS = len(sites)
H = {cf: np.zeros((nS, 41), dtype=np.int8) for cf in cfgs}   # 0 no carried match, 1 carried match, 9 missing and no carried match
nmatchall = np.zeros(nS, int)                                  # alleles within 500 (diagnostic)
for i, (ch, pos, L) in enumerate(zip(sites.chrom, sites.pos, sites.alt_minus_ref.values.astype(float))):
    if ch not in byc: continue
    ids, P, Ln = byc[ch]
    lo = np.searchsorted(P, pos - 500); hi = np.searchsorted(P, pos + 500, side="right")
    if hi <= lo: continue
    d = np.abs(P[lo:hi] - pos); l = Ln[lo:hi].astype(float); rr = np.minimum(l, L) / np.maximum(l, L); st = ST[ids[lo:hi]]
    for (w, r) in cfgs:
        m = (d <= w) & (rr >= r)
        if m.any():
            s = st[m]
            H[(w, r)][i] = np.where((s == 1).any(0), 1, np.where((s == 9).any(0), 9, 0))
# cells
aut = sites.autosome.values == 1
fam = sites.family.values; org = sites.origin.values
D = G[:, sc]                                                     # sites x 41
si, sj = np.where(aut[:, None] & (D >= 0))                       # all called cells (carrier or noncarrier)
dos = D[si, sj]
cell = pd.DataFrame(dict(sample=np.array(samp)[sj], in908=s_in908[sj], family=fam[si], origin=org[si], k908=sites.k908.values[si], k967=sites.k967.values[si],
                         dosage=dos, hprc_missing=np.zeros(len(si), bool)))
for (w, r) in cfgs:
    h = H[(w, r)][si, sj]
    cell[f"hit_W{w}_R{r}"] = (h == 1); cell[f"miss_W{w}_R{r}"] = (h == 9)
cell["cell_type"] = np.where(cell.dosage >= 1, "carrier", "noncarrier")
cell.to_pickle(os.path.join(W4B, "hprc_cells.pkl"))
print("cells", len(cell), "carrier cells", int((cell.cell_type == "carrier").sum()))

def classes(c, kdef):
    k = c["k908"] if kdef == "908" else c["k967"]
    return kbin(k)
rows = []; prow = []
PRIMARY = "W200_R0.7"
for kdef in ("908", "967"):
    cc = cell if kdef == "967" else cell[cell.in908]
    cc = cc.assign(kclass=classes(cc, kdef))
    for ctype in ("carrier", "noncarrier"):
        c1 = cc[cc.cell_type == ctype]
        if ctype == "noncarrier":
            # background: sample is NOT a carrier at a site of class k (k counts others only)
            c1 = c1[c1.kclass != "k0"]
        for geno in (["any", "het", "hom"] if ctype == "carrier" else ["any"]):
            c2 = c1 if geno == "any" else c1[c1.dosage == (1 if geno == "het" else 2)]
            for f in FAMILIES + ["all"]:
                c3 = c2 if f == "all" else c2[c2.family == f]
                for o in ["ont_only", "panel_seeded", "all"]:
                    c4 = c3 if o == "all" else c3[c3.origin == o]
                    for kc in ["k1", "k2", "k3-5", "k>5"]:
                        c5 = c4[c4.kclass == kc]
                        if len(c5) == 0: continue
                        for (w, r) in cfgs:
                            tag = f"W{w}_R{r}"
                            ok = ~c5[f"miss_{tag}"].values
                            n = int(ok.sum()); x = int((c5[f"hit_{tag}"].values & ok).sum())
                            lo, hi = wilson(x, n)
                            blo = bhi = np.nan
                            if tag == PRIMARY and ctype == "carrier":
                                g = pd.DataFrame(dict(s=c5["sample"].values[ok], h=c5[f"hit_{tag}"].values[ok])).groupby("s").h.agg(["sum", "count"])
                                if len(g) >= 2:
                                    rng = np.random.default_rng(11); est = []
                                    for _ in range(1000):
                                        pk = rng.integers(0, len(g), len(g)); dd = g["count"].values[pk].sum()
                                        if dd > 0: est.append(g["sum"].values[pk].sum() / dd)
                                    blo, bhi = np.percentile(est, [2.5, 97.5])
                            rows.append(dict(kdef=kdef, cell_type=ctype, vienna_genotype=geno, family=f, origin=o, k_class=kc, config=tag, window=w, ratio=r,
                                             n_samples=int(c5["sample"].nunique()), n_cells=len(c5), n_hprc_missing=int((~ok).sum()), n_cells_used=n, n_hit=x,
                                             share=x / n if n else np.nan, wilson_lo=lo, wilson_hi=hi, sample_bootstrap_lo=blo, sample_bootstrap_hi=bhi))
                        if ctype == "carrier":
                            tag = PRIMARY
                            for s, g in c5.groupby("sample"):
                                ok = ~g[f"miss_{tag}"].values; n = int(ok.sum()); x = int((g[f"hit_{tag}"].values & ok).sum()); lo, hi = wilson(x, n)
                                prow.append(dict(sample=s, in_908=int(g.in908.iloc[0]), kdef=kdef, vienna_genotype=geno, family=f, origin=o, k_class=kc, config=tag,
                                                 n_cells=len(g), n_hprc_missing=int((~ok).sum()), n_cells_used=n, n_hit=x, share=x / n if n else np.nan, wilson_lo=lo, wilson_hi=hi))
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT4B, "hprc_precision_pooled.tsv"), sep="\t", index=False)
pd.DataFrame(prow).to_csv(os.path.join(OUT4B, "hprc_precision_per_sample.tsv"), sep="\t", index=False)
v = R[(R.config == PRIMARY) & (R.vienna_genotype == "any") & (R.origin != "panel_seeded")]
print(v[(v.kdef == "908")][["cell_type", "family", "origin", "k_class", "n_cells_used", "n_hit", "share", "wilson_lo", "wilson_hi"]].to_string())
