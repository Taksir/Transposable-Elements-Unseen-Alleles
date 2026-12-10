"""Tests for SFS counting logic on a tiny synthetic VCF. Run: python3 -I -m unittest scripts/tests/test_sfs.py (or python3 scripts/tests/test_sfs.py)"""
import os, sys, subprocess, tempfile, unittest, gzip
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import sfs_lib, build_sfs

SAMPLES = ["s1", "s2", "s3", "s4", "s5", "s6"]
POPS = ["AFR", "AFR", "AFR", "EUR", "EUR", "EUR"]
# id, chrom, family, genotypes of s1..s6
SITES = [
    ("a1", "chr1", "Alu", ["0/1", "0/0", "0/0", "0/0", "0/0", "0/0"]),   # singleton in ALL and AFR, absent in EUR
    ("a2", "chr1", "Alu", ["1/0", "1/1", "0/0", "0/1", "./.", "0/0"]),   # 1/0 counts as het; missing is non-carrier
    ("a3", "chr2", "Alu", ["0/0", "0/0", "0/0", "1/1", "1/1", "0/0"]),   # EUR only, hom in 2
    ("l1", "chr3", "L1", ["0/1", "0/1", "0/1", "0/1", "0/1", "0/1"]),    # fixed-ish: k=6
    ("l2", "chr3", "L1", ["./.", "./.", "0/0", "0/0", "0/0", "0/0"]),    # no carriers, 2 missing
    ("x1", "chrX", "SVA", ["0/1", "0/0", "0/0", "0/0", "0/0", "0/0"]),   # non-autosomal
]
VCF_HDR = "##fileformat=VCFv4.2\n##contig=<ID=chr1,length=1000>\n##contig=<ID=chr2,length=1000>\n##contig=<ID=chr3,length=1000>\n##contig=<ID=chrX,length=1000>\n" \
          '##FORMAT=<ID=GT,Number=1,Type=String,Description="GT">\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t' + "\t".join(SAMPLES) + "\n"


def write_vcf(path, phased=False):
    lines = [VCF_HDR]
    for i, (sid, chrom, fam, gts) in enumerate(SITES):
        g = [x.replace("/", "|") if phased and "." not in x else x for x in gts]
        lines.append(f"{chrom}\t{100 + i}\t{sid}\tA\tAT\t.\tPASS\t.\tGT\t" + "\t".join(g) + "\n")
    raw = path[:-3]
    open(raw, "w").write("".join(lines))
    subprocess.run(["bgzip", "-f", raw], check=True)
    subprocess.run(["tabix", "-f", "-p", "vcf", path], check=True)


class TestDosage(unittest.TestCase):
    def test_tokens(self):
        self.assertEqual(sfs_lib.gt_to_dosage("0/0"), 0)
        self.assertEqual(sfs_lib.gt_to_dosage("0/1"), 1)
        self.assertEqual(sfs_lib.gt_to_dosage("1/0"), 1)
        self.assertEqual(sfs_lib.gt_to_dosage("1|1"), 2)
        self.assertEqual(sfs_lib.gt_to_dosage("./."), -1)
        self.assertEqual(sfs_lib.gt_to_dosage("."), -1)
        self.assertEqual(sfs_lib.gt_to_dosage("1"), 1)

    def test_spectra_missing_het_hom(self):
        D = np.array([[1, 0, 0], [2, 1, -1], [-1, -1, 0]], dtype=np.int8)
        self.assertEqual(list(sfs_lib.incidence_spectrum(D)), [1, 1, 1, 0])   # k=0,1,2,3
        self.assertEqual(list(sfs_lib.allele_count_spectrum(D)), [1, 1, 0, 1, 0, 0, 0])  # ac 0,1,3
        s = sfs_lib.summary(D)
        self.assertEqual((s["segregating"], s["singletons"], s["doubletons"]), (2, 1, 1))
        self.assertAlmostEqual(s["mean_carried"], 3 / 3)  # carriers: col0 2 (sites0,1), col1 1, col2 0 -> mean 1
        self.assertAlmostEqual(s["mean_het"], 2 / 3)
        self.assertAlmostEqual(s["mean_hom"], 1 / 3)


class TestPipeline(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            vcf = os.path.join(td, "u.vcf.gz"); pvcf = os.path.join(td, "p.vcf.gz")
            write_vcf(vcf); write_vcf(pvcf, phased=True)
            sites = pd.DataFrame([(sid, c, 100 + i, f, 1 if c != "chrX" else 0) for i, (sid, c, f, _) in enumerate(SITES)],
                                 columns=["id", "chrom", "pos", "family", "autosome"])
            sites.to_csv(os.path.join(td, "sites.tsv"), sep="\t", index=False)
            open(os.path.join(td, "samples.txt"), "w").write("\n".join(SAMPLES) + "\n")
            pd.DataFrame({"sample": SAMPLES, "super_pop": POPS}).to_csv(os.path.join(td, "labels.tsv"), sep="\t", index=False)
            res = os.path.join(td, "res"); work = os.path.join(td, "work")
            ns = type("A", (), dict(sites=os.path.join(td, "sites.tsv"), unphased=vcf, phased=pvcf, samples=os.path.join(td, "samples.txt"),
                                    labels=os.path.join(td, "labels.tsv"), res=res, work=work))
            build_sfs.main(ns)
            inc = pd.read_csv(os.path.join(res, "sfs_incidence.tsv"), sep="\t")
            get = lambda f, g: inc[(inc.family == f) & (inc.group == g)].sort_values("k").n_sites.tolist()
            # Alu ALL (6 samples): a1 k=1, a2 k=3 (s1,s2,s4; s5 missing), a3 k=2
            self.assertEqual(get("Alu", "ALL"), [0, 1, 1, 1, 0, 0, 0])
            # AFR (s1-s3): a1 k=1, a2 k=2 (s1,s2), a3 k=0
            self.assertEqual(get("Alu", "AFR"), [1, 1, 1, 0])
            # EUR (s4-s6): a1 k=0, a2 k=1 (s4; s5 missing), a3 k=2
            self.assertEqual(get("Alu", "EUR"), [1, 1, 1, 0])
            # L1: l1 k=6, l2 k=0
            self.assertEqual(get("L1", "ALL"), [1, 0, 0, 0, 0, 0, 1])
            # SVA only on chrX -> excluded from autosomal tables, counted separately
            self.assertEqual(sum(get("SVA", "ALL")), 0)
            xy = pd.read_csv(os.path.join(res, "sfs_nonautosomal_site_counts.tsv"), sep="\t")
            self.assertEqual(xy.to_dict("records"), [{"chrom": "chrX", "family": "SVA", "n_sites": 1}])
            # allele counts, Alu ALL: a1 ac=1, a2 ac=1+2+1=4 (missing as 0), a3 ac=4
            ac = pd.read_csv(os.path.join(res, "sfs_allele_count.tsv"), sep="\t")
            a = ac[(ac.family == "Alu") & (ac.group == "ALL")].sort_values("ac")
            self.assertEqual(a.n_chromosomes.iloc[0], 12)
            self.assertEqual(a.n_sites.tolist(), [0, 1, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0])
            summ = pd.read_csv(os.path.join(res, "sfs_summary.tsv"), sep="\t").set_index(["family", "group"])
            r = summ.loc[("Alu", "ALL")]
            self.assertEqual((r.n_samples, r.segregating, r.singletons, r.doubletons), (6, 3, 1, 1))
            # het: a1 1 + a2 (s1,s4) 2 = 3 ; hom: a2 s2 1 + a3 2 = 3 ; per individual mean over 6
            self.assertAlmostEqual(r.mean_het_per_ind, 3 / 6, places=3)
            self.assertAlmostEqual(r.mean_hom_per_ind, 3 / 6, places=3)
            mis = pd.read_csv(os.path.join(res, "missingness_by_family.tsv"), sep="\t").set_index(["family", "group"])
            self.assertEqual(mis.loc[("L1", "ALL"), "n_sites_gt5pct"], 1)
            self.assertAlmostEqual(mis.loc[("L1", "ALL"), "mean_site_missing"], (2 / 6) / 2, places=4)
            # phased file identical except no "." conversion: spectra equal
            ph = pd.read_csv(os.path.join(res, "sfs_incidence_phased.tsv"), sep="\t")
            self.assertTrue(ph.equals(inc))


if __name__ == "__main__":
    unittest.main()
