#!/usr/bin/env python3
"""Phase 4c step 2: all insertion alleles (len(ALT)-len(REF) >= 50) from the HPRC r2 CHM13 wave VCF, streamed per chromosome (restartable).
Usage: phase4c_extract_hprc.py chr1 chr2 ...   Output WORK/phase4c/hprc/<chrom>.tsv (+ .done).
One line per (record, ALT allele). Columns: chrom pos reflen d alt_idx n_alt lv ps recid hap (462 chars: for each of the 231 samples, 2 haplotype
states; 1 carries this ALT allele, 0 does not, 9 missing '.') seq (inserted sequence, common prefix/suffix with REF trimmed).
Multi-allelic records: each ALT with d >= 50 gets its own line; a haplotype carries it only if its GT index equals that allele index (other ALT
alleles of the same record count as 0). Column 'GRCh38' (the CHM13 reference sample column) is dropped. A haploid GT (one allele) is written as its state in hap1 and '8' (absent) in hap2."""
import os, sys, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4c_lib import *
od = os.path.join(W4C, "hprc"); os.makedirs(od, exist_ok=True)
samples = vcf_samples(HPRC_CHM13)
assert samples[0] == "GRCh38" and len(samples) == 232
open(os.path.join(W4C, "hprc_samples_231.txt"), "w").write("\n".join(samples[1:]) + "\n")
for chrom in sys.argv[1:]:
    out = os.path.join(od, chrom + ".tsv")
    if os.path.exists(out + ".done"): continue
    p = subprocess.Popen(["bcftools", "view", "-H", "-r", chrom, HPRC_CHM13], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1 << 20)
    nrec = nal = 0
    with open(out + ".tmp", "w") as fo:
        for line in p.stdout:
            t = line.split("\t", 9)
            ref, alts = t[3], t[4].split(",")
            nrec += 1
            sel = [(i + 1, len(a) - len(ref)) for i, a in enumerate(alts) if len(a) - len(ref) >= 50 and a[0] not in "<*."]
            if not sel: continue
            info = t[7]; lv = ps = "."
            for f in info.split(";"):
                if f.startswith("LV="): lv = f[3:]
                elif f.startswith("PS="): ps = f[3:]
            gts = t[9].rstrip("\n").split("\t")[1:]          # drop the GRCh38 column
            for a, d in sel:
                s = []
                for g in gts:
                    h = g.replace("/", "|").split("|")
                    if len(h) == 1: h.append("8")
                    s.append("".join("1" if x == str(a) else ("9" if x == "." else ("8" if x == "8" else "0")) for x in h[:2]))
                fo.write(f"{t[0]}\t{t[1]}\t{len(ref)}\t{d}\t{a}\t{len(alts)}\t{lv}\t{ps}\t{t[2]}\t{''.join(s)}\t{inserted_seq(ref, alts[a - 1])}\n"); nal += 1
    assert p.wait() == 0
    os.replace(out + ".tmp", out)
    open(out + ".done", "w").write(f"records {nrec} alleles {nal}\n")
    print(chrom, "records", nrec, "ins alleles", nal, flush=True)
