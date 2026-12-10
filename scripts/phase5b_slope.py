#!/usr/bin/env python3
"""Reviewer item 3: slope validation. (A) 300 -> 900 runs: observed increment from 600 to 900 genomes vs predicted increment U(t=2)-U(t=1) from the 300-genome spectrum.
(B) predicted yield (slope of the accumulation curve) at 908 genomes from random 454-genome subsets vs the observed Y1 = Phi1/908 of the full cohort.
R = 200 draws per family; same-pipeline catalogue; locus unit, main flag rule, origin all.  Output results/phase5/slope_validation_*.tsv"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase5_lib import *
R = 200; rows = []
for fi, fam in enumerate(FAM):
    M = cell(fam, "all"); N = 908; rng = np.random.default_rng(SEED + 5000 + fi)
    Kfull = np.asarray(M.sum(1)).ravel().astype(int); Y1obs = (Kfull == 1).sum() / N   # Phi1/n of the whole cohort
    for rep in range(R):
        # (A)
        tot = rng.choice(N, 900, replace=False); K300 = np.asarray(M[:, tot[:300]].sum(1)).ravel().astype(np.int64)
        s300 = (K300 > 0).sum(); o600 = float((np.asarray(M[:, tot[:600]].sum(1)).ravel() > 0).sum()); o900 = float((np.asarray(M[:, tot].sum(1)).ravel() > 0).sum())
        phi = spec_from_K(K300, 300); pr = predict(phi, 300, [300, 600], est=("sgt_b", "sgt_p", "zou", "gravel"))
        for e in ("sgt_b", "sgt_p", "zou"):
            rows.append(dict(family=fam, test="A_increment_600_to_900_from_300", rep=rep, estimator=e, predicted=(pr[e][1] - pr[e][0]), observed=o900 - o600, per_genome_pred=(pr[e][1] - pr[e][0]) / 300, per_genome_obs=(o900 - o600) / 300))
        rows.append(dict(family=fam, test="A_increment_600_to_900_from_300", rep=rep, estimator="gravel_lo", predicted=pr["gravel_lo"][1] - pr["gravel_lo"][0], observed=o900 - o600))
        rows.append(dict(family=fam, test="A_increment_600_to_900_from_300", rep=rep, estimator="gravel_hi", predicted=pr["gravel_hi"][1] - pr["gravel_hi"][0], observed=o900 - o600))
        # (B)
        cols = rng.choice(N, 454, replace=False); K454 = np.asarray(M[:, cols].sum(1)).ravel().astype(np.int64); phi = spec_from_K(K454, 454)
        ms = [363, 454, 545]; pr = predict(phi, 454, ms, est=("sgt_b", "zou"))
        U = pr["sgt_b"]; Uz = pr["zou"]
        sgt_two_chord = 0.5 * ((U[1] - U[0]) / (454 - 363) + (U[2] - U[1]) / (545 - 454))
        zou_chord = (Uz[2] - Uz[0]) / (545 - 363)
        for e, v in (("sgt_b_two_chords (GT below t=1, SGT-b above)", sgt_two_chord), ("zou_chord_t0.8_to_1.2", zou_chord)):
            rows.append(dict(family=fam, test="B_yield_at_908_from_454", rep=rep, estimator=e, predicted=v, observed=Y1obs, per_genome_pred=v, per_genome_obs=Y1obs))
D = pd.DataFrame(rows); D["rel_err"] = (D.predicted - D.observed) / D.observed
D.round(5).to_csv(os.path.join(W5, "slope_validation_per_draw.tsv.gz"), sep="\t", index=False, compression="gzip")
S = []
for k, g in D.groupby(["family", "test", "estimator"]):
    e = g.rel_err.dropna()
    S.append(dict(family=k[0], test=k[1], estimator=k[2], n_draws=len(e), observed_mean=g.observed.mean(), predicted_mean=g.predicted.mean(), rel_err_mean=e.mean(), rel_err_sd=e.std(ddof=1),
                  rel_err_p2_5=np.percentile(e, 2.5), rel_err_p97_5=np.percentile(e, 97.5),
                  note="observed = loci added going from 600 to 900 genomes; per-genome slope = increment/300" if k[1].startswith("A") else "observed = Y1 = Phi1/908 of the full cohort (fixed); draws differ only in the 454-genome subset"))
pd.DataFrame(S).round(5).to_csv(os.path.join(OUT5, "slope_validation_summary.tsv"), sep="\t", index=False)
print(pd.DataFrame(S).round(4).drop(columns="note").to_string())
