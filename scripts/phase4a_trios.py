#!/usr/bin/env python3
"""Phase 4a task 6: pedigree counts for the 59 related samples (967 genotyped minus 908 unrelated) and
Mendelian-inconsistent child carriers at the 31,302 MEI sites.
Pedigree: 1000 Genomes 3,202-sample file (FatherID/MotherID, 0 = unknown).
Genotypes: final unphased VCF (967 samples), dosage >=1 = carrier, -1 (missing) = not a carrier except where stated.
Autosomal sites only. Output: results/phase4a/pedigree_related59.tsv, trio_mendelian_by_family.tsv, trio_summary.tsv"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
P = os.path.join(WORK, "phase4a"); OUT = os.path.join(REPO, "results", "phase4a")
ped = pd.read_csv(PED3202, sep=r"\s+", dtype=str).set_index("SampleID")
s967 = open(os.path.join(P, "geno967_samples.txt")).read().split()
s908 = pd.read_csv(os.path.join(WORK, "mei_matrix_samples.tsv"), sep="\t")["sample"].tolist()
set967, set908 = set(s967), set(s908)
rel = sorted(set967 - set908)
rows = []
for s in rel:
    f, m = ped.loc[s, "FatherID"], ped.loc[s, "MotherID"]
    f = None if f == "0" else f; m = None if m == "0" else m
    rows.append(dict(sample=s, family=ped.loc[s, "FamilyID"], father=f or "", mother=m or "",
                     n_parents_listed=int(f is not None) + int(m is not None),
                     n_parents_in_908=int(f in set908) + int(m in set908),
                     n_parents_in_967=int(f in set967) + int(m in set967),
                     complete_trio_in_967=int(f in set967 and m in set967)))
R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT, "pedigree_related59.tsv"), sep="\t", index=False)
summ = [("n_related_samples_967_minus_908", len(R))]
for col in ("n_parents_listed", "n_parents_in_908", "n_parents_in_967"):
    for v in (0, 1, 2):
        summ.append((f"{col}=={v}", int((R[col] == v).sum())))
summ.append(("complete_trios_among_59_(child_in_59,both_parents_in_967)", int(R.complete_trio_in_967.sum())))
# complete trios among all 967 (child any of 967, both parents in 967)
trios = []
for s in s967:
    f, m = ped.loc[s, "FatherID"], ped.loc[s, "MotherID"]
    if f in set967 and m in set967:
        trios.append((s, f, m))
summ.append(("complete_trios_in_967_any_child", len(trios)))
sites = pd.read_csv(os.path.join(WORK, "mei_matrix_sites.tsv"), sep="\t")
G = np.load(os.path.join(P, "geno967_dosage.npy"))
ix = {s: i for i, s in enumerate(s967)}
aut = sites.autosome.values == 1
out = []
for c, f, m in trios:
    gc, gf, gm = G[:, ix[c]], G[:, ix[f]], G[:, ix[m]]
    for fam in FAMILIES + ["all"]:
        sel = aut & ((sites.family == fam).values if fam != "all" else True)
        cc = sel & (gc >= 1)
        strict = cc & (gf == 0) & (gm == 0)                      # both parents genotyped and non-carrier
        lenient = cc & (gf < 1) & (gm < 1)                       # parent missing counts as non-carrier
        out.append(dict(child=c, father=f, mother=m, family_id=ped.loc[c, "FamilyID"], child_in_908=int(c in set908),
                        mei_family=fam, child_carried_sites=int(cc.sum()), carried_by_neither_parent_strict=int(strict.sum()),
                        carried_by_neither_parent_missing_as_noncarrier=int(lenient.sum()),
                        child_carried_with_a_parent_missing=int((cc & ((gf < 0) | (gm < 0))).sum()),
                        child_missing_sites=int((sel & (gc < 0)).sum())))
pd.DataFrame(out).to_csv(os.path.join(OUT, "trio_mendelian_by_family.tsv"), sep="\t", index=False)
pd.DataFrame(summ, columns=["quantity", "value"]).to_csv(os.path.join(OUT, "trio_summary.tsv"), sep="\t", index=False)
print(pd.DataFrame(summ)); print(pd.DataFrame(out).to_string())
