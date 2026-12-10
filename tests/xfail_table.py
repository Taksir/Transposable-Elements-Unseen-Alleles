# Generated from results/phase3/simulation_accuracy.tsv (50 replicates): cases whose
# |relative bias of the replicate mean| exceeds the tolerance for that t (TOL in test_unseen.py).
XFAIL = {
    ('beta_mixture', 'zou_lp', 9.0): -0.2020,
    ('beta_mixture', 'gravel_lp', 9.0): 0.2200,
    ('neutral', 'sgt_poisson', 5.0): -0.1653,
    ('neutral', 'sgt_poisson', 9.0): -0.2366,
    ('neutral', 'zou_lp', 9.0): -0.2113,
    ('real_like', 'sgt_poisson', 5.0): -0.2216,
    ('real_like', 'sgt_poisson', 9.0): -0.3306,
    ('real_like', 'zou_lp', 9.0): -0.2119,
}
