#!/usr/bin/env python3
"""Phase 4a step A: stream stage-1 caller VCFs near the 31,302 MEI sites (hg38 lifted positions) and save
candidate insertion records plus per-sample call data.

Usage: python3 -I phase4a_extract.py {sniffles_unfiltered,sniffles_graph,delly_graph,svarp_graph}

Outputs in WORK/phase4a/<caller>_records.tsv.gz and <caller>_samples.npz (sparse record x sample matrices).
Only records within +-REGION_PAD bp of a lifted site are read (bcftools -R). Only insertions with net length >= 50.
Sniffles: sample entry present when FORMAT/ID != NULL (the sample's own SNF candidate merged into the record);
          stored: DV (variant reads), GT code (0 ref, 1 het, 2 hom, -1 missing).
Delly:    all samples are genotyped at every site; stored: GT code, DV, FT pass flag (entries with GT carrier only).
SVarp:    GT from per-sample svtig calls; stored GT code (carrier entries only).
"""
import os, sys, subprocess
import numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

REGION_PAD = 700
OUT = os.path.join(WORK, "phase4a"); os.makedirs(OUT, exist_ok=True)
GRAPH = os.path.join(DATA, "graphinput")
CALLERS = {
    "sniffles_unfiltered": SNIFFLES,
    "sniffles_graph": os.path.join(GRAPH, "delins.sniffles.hg38.liftedT2T.13Nov2023.nygc.vcf.gz"),
    "delly_graph": os.path.join(GRAPH, "delins.delly.hg38.liftedT2T.13Nov2023.nygc.vcf.gz"),
    "svarp_graph": os.path.join(GRAPH, "SVarp-hg38_biallelic_truvari_filtered.vcf.gz"),
}


def gtcode(g):
    if g in ("0/0", "0|0"): return 0
    if g in ("0/1", "1/0", "0|1", "1|0"): return 1
    if g in ("1/1", "1|1"): return 2
    return -1 if "." in g else 3   # 3: other alt (e.g. 1/2), treated as carrier


def main(name):
    vcf = CALLERS[name]
    sites = pd.read_csv(os.path.join(WORK, "mei_matrix_sites.tsv"), sep="\t")
    s = sites.dropna(subset=["hg38_pos"])
    reg = os.path.join(OUT, "regions_hg38.tsv")
    with open(reg, "w") as f:
        for c, p in sorted(zip(s.hg38_chrom, s.hg38_pos.astype(int))):
            f.write(f"{c}\t{max(1, p - REGION_PAD)}\t{p + REGION_PAD}\n")
    # sort by chrom order of VCF
    subprocess.run(f"sort -k1,1V -k2,2n {reg} > {reg}.s && mv {reg}.s {reg}", shell=True, check=True)
    samples = vcf_samples(vcf)
    ns = len(samples)
    if name.startswith("sniffles"):
        fmt = "%CHROM\t%POS\t%ID\t%FILTER\t%INFO/SVLEN\t%INFO/SUPPORT\t%INFO/AC[\t%GT|%DV|%ID]\n"
        incl = ["-i", 'INFO/SVTYPE="INS"']
    elif name.startswith("delly"):
        fmt = "%CHROM\t%POS\t%ID\t%FILTER\t%INFO/SVLEN\t%INFO/PE\t%INFO/SR[\t%GT|%DV|%FT]\n"
        incl = ["-i", 'INFO/SVTYPE="INS"']
    else:
        fmt = "%CHROM\t%POS\t%ID\t%FILTER\t%REF\t%ALT\t%INFO/NumCollapsed[\t%GT]\n"
        incl = []
    if name.startswith("svarp"):
        # bcftools view -R is very slow on this file (large COMPLEX records): stream everything, keep records near a site
        p1 = None
        p2 = subprocess.Popen(["bcftools", "query", "-f", fmt, vcf], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        import bisect
        near_by_chrom = {}
        for c, p in zip(s.hg38_chrom, s.hg38_pos.astype(int)): near_by_chrom.setdefault(c, []).append(p)
        for c in near_by_chrom: near_by_chrom[c].sort()
        def near(c, pos):
            a = near_by_chrom.get(c)
            if not a: return False
            i = bisect.bisect_left(a, pos - REGION_PAD)
            return i < len(a) and a[i] <= pos + REGION_PAD
    else:
        cmd = ["bcftools", "view", "-R", reg] + incl + ["-Ou", vcf]
        p1 = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        p2 = subprocess.Popen(["bcftools", "query", "-f", fmt], stdin=p1.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        p1.stdout.close()
    recs = []; ri = []; ci = []; v1 = []; v2 = []; v3 = []
    n = 0
    for line in p2.stdout:
        t = line.rstrip("\n").split("\t")
        if name.startswith("sniffles"):
            svlen = abs(int(t[4])) if t[4] not in (".", "") else 0
            if svlen < 50: continue
            ent = t[7:]
            for j, e in enumerate(ent):
                g, dv, sid = e.split("|")
                if sid == "NULL" and gtcode(g) < 1: continue
                ri.append(n); ci.append(j); v1.append(int(dv) if dv != "." else 0); v2.append(gtcode(g))
            recs.append((t[0], int(t[1]), t[2], t[3], svlen, int(t[5]) if t[5] != "." else 0, int(t[6]) if t[6] != "." else 0))
        elif name.startswith("delly"):
            svlen = abs(int(t[4])) if t[4] not in (".", "") else 0
            if svlen < 50: continue
            ent = t[7:]
            for j, e in enumerate(ent):
                g, dv, ft = e.split("|")
                gc = gtcode(g)
                if gc < 1: continue
                ri.append(n); ci.append(j); v1.append(int(dv) if dv != "." else 0); v2.append(gc); v3.append(1 if ft == "PASS" else 0)
            recs.append((t[0], int(t[1]), t[2], t[3], svlen, int(t[5]) if t[5] != "." else 0, int(t[6]) if t[6] != "." else 0))
        else:
            d = len(t[5]) - len(t[4])
            if d < 50 or t[5][0] in "<*" or not near(t[0], int(t[1])): continue
            ent = t[7:]
            for j, e in enumerate(ent):
                gc = gtcode(e)
                if gc < 1: continue
                ri.append(n); ci.append(j); v2.append(gc)
            recs.append((t[0], int(t[1]), t[2], t[3], d, int(t[6]) if t[6] not in (".", "") else 0, 0))
        n += 1
        if n % 20000 == 0: print(name, n, flush=True)
    assert p2.wait() == 0 and (p1 is None or p1.wait() == 0)
    r = pd.DataFrame(recs, columns=["chrom", "pos", "id", "filter", "svlen", "support", "ac"])
    r.to_csv(os.path.join(OUT, f"{name}_records.tsv.gz"), sep="\t", index=False)
    shape = (n, ns)
    ri = np.array(ri); ci = np.array(ci)
    arrs = {"samples": np.array(samples)}
    arrs["gt"] = sp.csr_matrix((np.array(v2, dtype=np.int8) + 2, (ri, ci)), shape=shape)   # code+2 so -1 -> 1, nonzero entries only
    if v1: arrs["dv"] = sp.csr_matrix((np.array(v1, dtype=np.int32), (ri, ci)), shape=shape)
    if v3: arrs["ftpass"] = sp.csr_matrix((np.array(v3, dtype=np.int8), (ri, ci)), shape=shape)
    with open(os.path.join(OUT, f"{name}_samples.npz"), "wb") as f:
        np.savez_compressed(f, samples=arrs["samples"], **{k: None for k in []})
    for k in ("gt", "dv", "ftpass"):
        if k in arrs: sp.save_npz(os.path.join(OUT, f"{name}_{k}.npz"), arrs[k])
    print(name, "records", n, "entries", len(ri), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
