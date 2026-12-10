"""Reviewer item 3: add a column to the stopping table marking crossings beyond 2,724 genomes (t > 2 for n = 908). Output results/phase6/stopping_thresholds_v2.tsv (supersedes stopping_thresholds.tsv)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase5_lib import *
d = pd.read_csv(os.path.join(OUT6, "stopping_thresholds.tsv"), sep="\t")
c = d.cohort_size_at_crossing.astype(float)
beyond = (d.status == "not reached by 9n") | (c > 2724.0001)
d["validation_range_flag"] = np.where(beyond, "supplement, at least", "main (within 2,724 genomes, t<=2)")
d["note_on_direction"] = np.where(beyond, "slope validation (results/phase5/slope_validation_summary.tsv) shows predicted slopes 2-8% below observed; the true crossing is likely later than stated, so the size is a likely lower bound", "")
d.to_csv(os.path.join(OUT6, "stopping_thresholds_v2.tsv"), sep="\t", index=False)
print(d[d.group == "ALL"][["family", "estimator", "threshold_new_loci_per_genome", "cohort_size_at_crossing", "status", "validation_range_flag"]].round(0).to_string())
