#!/usr/bin/env python3
"""Phase 4f task K: pi(1) and pi(1)/pi(2) from HPRC truth genomes with the K_{-i} identification (theory/detection_theory.tex, Prop. ident).
Cells = (HPRC sample i, MEI cluster of phase 4c carried by i on exactly one haplotype with the other haplotype called 0 = 'het'), autosomes.
Cohort = the 967 genotyped samples (the catalogue was built from them). Matching W200_R0.7 as in phase 4c, redone here so that the flag rule can remove sites
(a flagged site is treated as not in the catalogue; a cell that matched only removed sites becomes C).
Status: A = a kept matched site carried (dosage>=1) by i: K_-i = k967(site) - 1 (first carried site, as phase 4c).
        B = kept matched site(s), none carried by i: K_-i = k967 of the matched site with the smallest k967.   C = no kept matched site.
Estimator (Prop. ident 4 with pi(k)=1 for k>=2, or pi(2) = p2 given): pi(1) = N1[0] / (gm*N - N1[1]/p2 - sum_{k>=2} N1[k]), N = all het cells of the class, N1[k] = A cells with K_-i = k.
gm = probability that a cell with an assembly allele of count 1 in a common allele class (HPRC haplotype count > 20, where pi = 1) is A: gm = A/N at ac231>20. This contains genotyping sensitivity and
the common-allele matching error m_c. 'rare' variant: gm = [A/(A+B) at ac231>20] * (1 - m_r), m_r = 1 - HPRC precision at k=1 (phase 4b table).
Ratio: pi(1)/pi(2) = g * N0[1] / ((1-g) * N1[1]), g = A/(A+B) at ac231>20, N0[1] = B cells with K_-i = 1.
Intervals: 2,000 bootstrap resamples of samples (percentile)."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4f_lib import *
from phase4b_lib import load_all
t0 = time.time()
sites, s967, in908, G = load_all()
ix = {s: i for i, s in enumerate(s967)}
shared = pd.read_csv(os.path.join(REPO, "results", "phase4b", "hprc_samples.tsv"), sep="\t")["sample"].tolist()
dep = pd.read_csv(os.path.join(RES, "vienna_sample_depth.tsv"), sep="\t").set_index("sample")["median_dr_dv"]
scol = np.array([ix[s] for s in shared])
H = pd.read_csv(os.path.join(WORK, "phase4c", "hprc_clusters.tsv.gz"), sep="\t", dtype={"chrom": str, "states41": str})
Hs = H[(H.family != "other") & H.chrom.str.match(r"chr\d+$")].reset_index(drop=True)
st = np.array([list(s) for s in Hs.states41]).reshape(len(Hs), 41, 2)
carry = (st == "1").any(2); het = ((st[:, :, 0] == "1") & (st[:, :, 1] == "0")) | ((st[:, :, 0] == "0") & (st[:, :, 1] == "1"))
keep = carry.any(1); Hs = Hs[keep].reset_index(drop=True); het = het[keep]
print("clusters", len(Hs), "het cells", int(het.sum()), flush=True)
W, R = 200, 0.7
bysite = {c: g for c, g in sites.reset_index().groupby("chrom")}
matched = []
for r in Hs.itertuples():
    sg = bysite.get(r.chrom); ms = []
    if sg is not None:
        m = np.abs(sg.pos.values - r.pos) <= W
        if m.any():
            sub = sg[m]; l = sub.alt_minus_ref.values.astype(float)
            ms = sub.index[np.minimum(l, r.d) / np.maximum(l, r.d) >= R].tolist()
    matched.append(ms)
k967 = sites.k967.values; origin = sites.origin.values
rows = []
for rule in RULES:
    kp = keep_mask(sites.id.values, origin, rule)
    for i, r in enumerate(Hs.itertuples()):
        ms = [s for s in matched[i] if kp[s]]
        for j in np.where(het[i])[0]:
            if ms:
                d = G[ms, scol[j]]
                if (d >= 1).any():
                    stt = "A"; p = ms[int(np.argmax(d >= 1))]; K = int(k967[p]) - 1
                else:
                    stt = "B"; p = ms[int(np.argmin(k967[ms]))]; K = int(k967[p])
                og = origin[p]
            else:
                stt = "C"; K = -1; og = ""
            rows.append((rule, shared[j], r.family, r.ac231, stt, K, og, int(len(matched[i]) >= 2 or r.lv_max > 0)))
T = pd.DataFrame(rows, columns=["rule", "sample", "family", "ac231", "status", "Kmi", "site_origin", "ambiguous"])
T["depth"] = T["sample"].map(dep)
T.to_csv(os.path.join(W4F, "k_cells.tsv.gz"), sep="\t", index=False)
chk = T[(T.rule == "off") & (T.family == "Alu") & (T.ac231 == 1) & (T.depth >= 10)]
print("check Alu count-1 het plateau>=10 (off):", chk.status.value_counts().to_dict(), "K_-i=0 A:", int(((chk.status == "A") & (chk.Kmi == 0)).sum()), flush=True)

# matching error at rare alleles from phase 4b (HPRC precision at k=1, ont_only, 908 definition, primary config)
pp = pd.read_csv(os.path.join(REPO, "results", "phase4b", "hprc_precision_pooled.tsv"), sep="\t")
sel = pp[(pp.kdef == 908) & (pp.cell_type == "carrier") & (pp.vienna_genotype == "any") & (pp.origin == "ont_only") & (pp.k_class == "k1") & (pp.config == "W200_R0.7")]
m_rare = {r.family: 1 - r.share for r in sel.itertuples()}
print("m_rare", m_rare)


def agg(df):
    """per-sample count table for bootstrap: columns by (family, class) -> counts."""
    out = {}
    for f in FAMILIES:
        d = df[df.family == f]
        for cls, sub in (("c1", d[d.ac231 == 1]), ("c2_5", d[(d.ac231 >= 2) & (d.ac231 <= 5)]), ("call", d), ("cgt20", d[d.ac231 > 20])):
            g = sub.groupby("sample")
            out[(f, cls, "N")] = g.size()
            out[(f, cls, "A")] = sub[sub.status == "A"].groupby("sample").size()
            out[(f, cls, "B")] = sub[sub.status == "B"].groupby("sample").size()
            for k in (0, 1):
                out[(f, cls, f"N1_{k}")] = sub[(sub.status == "A") & (sub.Kmi == k)].groupby("sample").size()
            out[(f, cls, "N1_2p")] = sub[(sub.status == "A") & (sub.Kmi >= 2)].groupby("sample").size()
            out[(f, cls, "N0_1")] = sub[(sub.status == "B") & (sub.Kmi == 1)].groupby("sample").size()
    return pd.DataFrame(out).fillna(0).reindex(shared).fillna(0)


def pi_vec(Sr, So, f, cls, variant, mr, p2):
    """Vectorised over bootstrap rows. Sr: dict of count vectors under the flag rule (numerator N1[0]); So: same under rule 'off' (denominator: v(0) must not
    be contaminated by sites the flag removed, so N, N1[k>=1] and gm come from the unfiltered catalogue). pi1(rule) = N1_rule[0] / (gm N - N1_off[1]/p2 - N1_off[2+])."""
    N = So[(cls, "N")]; n11 = So[(cls, "N1_1")]; n12 = So[(cls, "N1_2p")]; n10 = Sr[(cls, "N1_0")]
    A = So[("cgt20", "A")]; B = So[("cgt20", "B")]; Nc = So[("cgt20", "N")]
    with np.errstate(all="ignore"):
        gm = A / Nc if variant == "common" else (A / (A + B)) * (1 - mr)
        den = gm * N - n11 / p2 - n12
        p1 = np.where(den > 0, n10 / den, np.nan)
        g = A / (A + B); n01 = So[(cls, "N0_1")]
        rt = np.where(n11 > 0, g * n01 / ((1 - g) * n11), np.nan)
    return p1, rt, gm


def colsum(tab, f, idx=None):
    cols = {c[1:]: i for i, c in enumerate(tab.columns) if c[0] == f}
    v = tab.values if idx is None else None
    if idx is None:
        s = v.sum(0)[None, :]
    else:
        s = np.stack([tab.values[i].sum(0) for i in idx])
    return {k: s[:, i] for k, i in cols.items()}


rng = np.random.default_rng(RNG_SEED)
res = []
NB = 2000
for sset, thr in (("plateau>=15", PLATEAU), ("plateau>=10", PLATEAU_SENS)):
    for filt in ("all", "excl_ambiguous"):
        base = T[(T.depth >= thr)]
        if filt != "all": base = base[base.ambiguous == 0]
        samp = sorted(base[base.rule == "off"]["sample"].unique())
        tabs = {r: agg(base[base.rule == r]).reindex(samp).fillna(0) for r in RULES}
        idx = rng.integers(0, len(samp), (NB, len(samp)))
        for rule in RULES:
            for f in FAMILIES:
                Sr0 = colsum(tabs[rule], f); So0 = colsum(tabs["off"], f)
                Srb = colsum(tabs[rule], f, idx); Sob = colsum(tabs["off"], f, idx)
                for cls in ("c1", "c2_5", "call"):
                    for variant, mr in (("common", 0.0), ("rare", m_rare[f])):
                        for p2 in (1.0, 0.9, 0.8):
                            p1, rt, gm = pi_vec(Sr0, So0, f, cls, variant, mr, p2)
                            pb, rb, _ = pi_vec(Srb, Sob, f, cls, variant, mr, p2)
                            lo, hi = pctile(pb); rlo, rhi = pctile(rb)
                            res.append(dict(rule=rule, sample_set=sset, filt=filt, family=f, hprc_count_class=cls, gm_variant=variant, pi2_assumed=p2, n_samples=len(samp),
                                            N=So0[(cls, "N")][0], N1_K0=Sr0[(cls, "N1_0")][0], N1_K0_unfiltered=So0[(cls, "N1_0")][0], N1_K1=So0[(cls, "N1_1")][0],
                                            N1_K2plus=So0[(cls, "N1_2p")][0], N0_K1=So0[(cls, "N0_1")][0], gm=gm[0], pi1=p1[0], pi1_lo=lo, pi1_hi=hi,
                                            pi1_over_pi2=rt[0], ratio_lo=rlo, ratio_hi=rhi, ratio_boot_n_finite=int(np.isfinite(rb).sum())))
    print(sset, filt, round(time.time() - t0), "s", flush=True)
R_ = pd.DataFrame(res)
R_.to_csv(os.path.join(OUT4F, "k_identification_pi1.tsv"), sep="\t", index=False)
# K_-i distribution of A cells and B cells (Alu etc., plateau>=15, rule off)
d = T[(T.rule == "off") & (T.depth >= PLATEAU)]
dist = d.assign(Kc=np.where(d.status == "C", "uncat", np.minimum(d.Kmi, 6).astype(str))).groupby(["family", "ac231" if False else d.ac231.clip(upper=3).rename("hprc_count_1_2_3plus"), "status", "Kc"]).size().rename("n").reset_index()
dist.to_csv(os.path.join(OUT4F, "k_identification_Kmi_distribution.tsv"), sep="\t", index=False)
# by site origin of the A cells at K_-i = 0 (count 1)
o = d[(d.ac231 == 1) & (d.status == "A")].groupby(["family", "site_origin", d.Kmi.clip(upper=3).rename("K_mi_capped")]).size().rename("n").reset_index()
o.to_csv(os.path.join(OUT4F, "k_identification_A_by_origin.tsv"), sep="\t", index=False)
print(R_[(R_.hprc_count_class == "c1") & (R_.pi2_assumed == 1.0) & (R_.filt == "all")][["rule", "sample_set", "family", "gm_variant", "N", "N1_K0", "pi1", "pi1_lo", "pi1_hi", "pi1_over_pi2", "ratio_lo", "ratio_hi"]].to_string())
