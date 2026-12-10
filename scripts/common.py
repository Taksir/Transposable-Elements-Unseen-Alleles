"""Shared paths and helpers for phase-1 scripts."""
import os, subprocess, csv

DATA = os.environ.get("TP2_DATA", "/home/user/tp2/data")
WORK = os.environ.get("TP2_WORK", "/home/user/tp2/work")
REPO = os.environ.get("TP2_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(REPO, "results", "phase1")

VIENNA = os.path.join(DATA, "vienna")
GT_UNPHASED = os.path.join(VIENNA, "final-vcf.unphased.vcf.gz")
GT_PHASED = os.path.join(VIENNA, "final-vcf.phased.vcf.gz")
SVAN = os.path.join(VIENNA, "final-vcf.unphased.SVAN_1.3.vcf.gz")
SNIFFLES = os.path.join(VIENNA, "all.sniffles.hg38.1kGP.ont.7Aug2023.vcf.gz")
SVIM = os.path.join(VIENNA, "svim.asm.hg38.bcf")
GUST_VCF = os.path.join(DATA, "gustafson", "20240423_jasmine_intrasample_noBND_custom_suppvec_alphanumeric_header_JASMINE.vcf.gz")
GUST_META = os.path.join(DATA, "gustafson", "1kGP_LRSC_500_ONT_Metadata.tsv")
HPRC = os.path.join(DATA, "hprc", "hprc-v2.0-mc-grch38.wave.vcf.gz")
HPRC_CHM13 = os.path.join(DATA, "hprc", "hprc-v2.0-mc-chm13.wave.vcf.gz")
CHAIN_CHM13_TO_HG38 = os.path.join(DATA, "liftover", "chm13v2-grch38.chain")
PANEL = os.path.join(DATA, "labels", "integrated_call_samples_v3.20130502.ALL.panel")
PED3202 = os.path.join(DATA, "labels", "20130606_g1k_3202_samples_ped_population.txt")
PED3202_S3KEY = "1000genomes/1000G_2504_high_coverage/additional_698_related/20130606_g1k_3202_samples_ped_population.txt"

SUPERPOPS = ["AFR", "AMR", "EAS", "EUR", "SAS"]
FAMILIES = ["Alu", "L1", "SVA"]
AUTOSOMES = {f"chr{i}" for i in range(1, 23)}


def vcf_samples(path):
    out = subprocess.run(["bcftools", "query", "-l", path], capture_output=True, text=True, check=True)
    return out.stdout.split()


def load_labels():
    """sample -> (pop, super_pop, sex). Panel (2,504) first, then 3,202 ped file for the rest."""
    lab = {}
    with open(PANEL) as f:
        r = csv.reader(f, delimiter="\t")
        next(r)
        for row in r:
            if not row or not row[0]:
                continue
            lab[row[0]] = (row[1], row[2], {"male": "M", "female": "F"}.get(row[3], ""))
    n_panel = len(lab)
    with open(PED3202) as f:
        next(f)
        for line in f:
            p = line.split()
            if len(p) < 7:
                continue
            if p[1] not in lab:
                lab[p[1]] = (p[5], p[6], {"1": "M", "2": "F"}.get(p[4], ""))
    return lab, n_panel


def gust_samples():
    """Return (100 sample ids from JASMINE VCF columns, 500 ids from metadata), GM->NA."""
    cols = vcf_samples(GUST_VCF)
    g100 = sorted({c.split("_")[0].replace("GM", "NA", 1) if c.startswith("GM") else c.split("_")[0] for c in cols})
    g500 = []
    with open(GUST_META) as f:
        next(f)
        for line in f:
            s = line.split("\t")[0].strip()
            if s:
                g500.append("NA" + s[2:] if s.startswith("GM") else s)
    return g100, sorted(set(g500))
