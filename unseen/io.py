"""Read incidence spectra from the long TSV tables produced in phase 1 / 1b."""
import numpy as np
import pandas as pd


def read_table(path):
    d = pd.read_csv(path, sep="\t")
    if "n_sites" not in d.columns and "n_loci" in d.columns:
        d = d.rename(columns={"n_loci": "n_sites"})
    need = {"family", "group", "n_samples", "k", "n_sites"}
    if not need <= set(d.columns):
        raise ValueError(f"{path}: missing columns {need - set(d.columns)}")
    return d


def spectrum(table, family, group="ALL"):
    """Return (phi, n): phi has length n+1, phi[0] is the k=0 count if present
    in the table (never used by estimators)."""
    s = table[(table.family == family) & (table.group == group)]
    if s.empty:
        raise KeyError(f"no rows for family={family} group={group}")
    n = int(s.n_samples.iloc[0])
    phi = np.zeros(n + 1)
    phi[s.k.to_numpy(int)] = s.n_sites.to_numpy(float)
    return phi, n


def families_groups(table):
    return sorted(set(zip(table.family, table.group)))
