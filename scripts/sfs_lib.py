"""Counting logic for site-frequency spectra (tested in tests/test_sfs.py).

Genotype coding: dosage = number of ALT alleles in a diploid call (0/1/2); -1 = missing
(any '.' allele in the call). Haploid calls give 0/1. Carrier = dosage >= 1.
"""
import subprocess
import numpy as np

_CACHE = {}


def gt_to_dosage(tok):
    v = _CACHE.get(tok)
    if v is None:
        if "." in tok:
            v = -1
        else:
            v = sum(1 for a in tok.replace("|", "/").split("/") if a not in ("0",))
        _CACHE[tok] = v
    return v


def load_dosage(vcf, ids, samples):
    """Return (matrix sites x samples int8 in the order of `ids`/`samples`, set of ids found).
    Rows for ids absent from the VCF stay 0 (not found); caller decides how to treat them."""
    idx = {s: i for i, s in enumerate(ids)}
    hdr = subprocess.run(["bcftools", "query", "-l", vcf], capture_output=True, text=True, check=True).stdout.split()
    hpos = {s: i for i, s in enumerate(hdr)}
    cols = np.array([hpos[s] for s in samples])
    M = np.zeros((len(ids), len(samples)), dtype=np.int8)
    found = set()
    # full scan keyed by ID (record POS can differ between unphased and phased files, so no region query)
    p = subprocess.Popen(["bcftools", "query", "-f", "%ID[\t%GT]\n", vcf],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    for line in p.stdout:
        i = idx.get(line[:line.index("\t")])
        if i is None:
            continue
        parts = line.rstrip("\n").split("\t")
        toks = parts[1:]
        M[i, :] = [gt_to_dosage(toks[c]) for c in cols]
        found.add(parts[0])
    p.stdout.close()
    if p.wait() != 0:
        raise RuntimeError("bcftools query failed")
    return M, found


def incidence_spectrum(D):
    """D: sites x samples dosage (-1 missing). Returns array length n+1: sites with exactly k carriers
    (missing counts as non-carrier)."""
    n = D.shape[1]
    k = (D >= 1).sum(axis=1)
    return np.bincount(k, minlength=n + 1)


def allele_count_spectrum(D):
    """Sites by ALT allele count among 2n chromosomes (missing counts 0). Length 2n+1."""
    n = D.shape[1]
    ac = np.clip(D, 0, None).sum(axis=1)
    return np.bincount(ac, minlength=2 * n + 1)


def summary(D):
    """n_samples, segregating, singletons, doubletons, mean carried / het / hom per individual."""
    n = D.shape[1]
    inc = incidence_spectrum(D)
    return dict(n_samples=n, n_sites=D.shape[0], segregating=int(inc[1:].sum()),
                singletons=int(inc[1]) if n >= 1 else 0, doubletons=int(inc[2]) if n >= 2 else 0,
                mean_carried=float((D >= 1).sum(axis=0).mean()) if n else float("nan"),
                mean_het=float((D == 1).sum(axis=0).mean()) if n else float("nan"),
                mean_hom=float((D == 2).sum(axis=0).mean()) if n else float("nan"))
