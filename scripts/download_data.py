#!/usr/bin/env python3
"""Download public genomics files from public S3 buckets and write a manifest.

Usage: python3 download_data.py [OUTDIR]   (default OUTDIR: /home/user/tp2/data)

Files land in <OUTDIR>/<dataset>/<basename of key>. Files already present with
the same size as the S3 object are skipped, so the script is restartable.
"""
import hashlib
import os
import sys
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import boto3
from botocore import UNSIGNED
from botocore.config import Config

DEFAULT_OUTDIR = "/home/user/tp2/data"
MANIFEST_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_manifest.tsv")
CHUNK = 8 * 1024 * 1024
WORKERS = 4

FILES = [
    ("vienna", "1kg-ont-vienna", "release/v1.0/final-vcf/final-vcf.unphased.vcf.gz"),
    ("vienna", "1kg-ont-vienna", "release/v1.0/final-vcf/final-vcf.unphased.vcf.gz.tbi"),
    ("vienna", "1kg-ont-vienna", "release/v1.0/final-vcf/final-vcf.phased.vcf.gz"),
    ("vienna", "1kg-ont-vienna", "release/v1.0/final-vcf/final-vcf.phased.vcf.gz.tbi"),
    ("vienna", "1kg-ont-vienna", "release/v1.0/final-vcf/final-vcf_README.txt"),
    ("vienna", "1kg-ont-vienna", "release/v1.0/checksums_release_v1.md5"),
    ("vienna", "1kg-ont-vienna", "release/v1.1/1KG_ONT_VIENNA_manifest_20241216.tsv"),
    ("vienna", "1kg-ont-vienna", "release/v1.1/svan-annotation/final-vcf.unphased.SVAN_1.3.vcf.gz"),
    ("vienna", "1kg-ont-vienna", "release/v1.1/svan-annotation/final-vcf.unphased.SVAN_1.3.vcf.gz.tbi"),
    ("vienna", "1kg-ont-vienna", "release/v1.0/annotation/final-vcf.unphased.INS.SV_annot.vcf.gz"),
    ("vienna", "1kg-ont-vienna", "release/v1.0/annotation/final-vcf.unphased.INS.SV_annot.vcf.gz.tbi"),
    ("vienna", "1kg-ont-vienna", "release/v1.1/svim-asm-hg38/svim.asm.hg38.bcf"),
    ("vienna", "1kg-ont-vienna", "release/v1.1/svim-asm-hg38/svim.asm.hg38.bcf.csi"),
    ("vienna", "1kg-ont-vienna", "release/v1.1/svim-asm-hg38/svim.asm.hg38.noGt.SVAN_1.3.bcf"),
    ("vienna", "1kg-ont-vienna", "release/v1.1/svim-asm-hg38/svim.asm.hg38.noGt.SVAN_1.3.bcf.csi"),
    ("vienna", "1kg-ont-vienna", "release/v1.1/giggles-genotyping-annotated/giggles-genotypes-biallelic.ac0-filtered.annotated.vcf.gz"),
    ("vienna", "1kg-ont-vienna", "release/v1.1/giggles-genotyping/giggles-genotypes-biallelic.vcf.gz"),
    ("vienna", "1kg-ont-vienna", "release/v1.1/giggles-genotyping/giggles-panel-biallelic.vcf.gz"),
    ("vienna", "1kg-ont-vienna", "release/v1.1/giggles-genotyping/giggles-genotyping_README.md"),
    ("vienna", "1kg-ont-vienna", "release/v1.1/graph-augmentation/graph-augmentation_README.txt"),
    ("vienna", "1kg-ont-vienna", "release/v1.0/sniffles-unfiltered-hg38/all.sniffles.hg38.1kGP.ont.7Aug2023.vcf.gz"),
    ("vienna", "1kg-ont-vienna", "release/v1.0/sniffles-unfiltered-hg38/all.sniffles.hg38.1kGP.ont.7Aug2023.vcf.gz.tbi"),
    ("gustafson", "1000g-ont", "Gustafson_etal_2024_preprint_SUPPLEMENTAL/20240423_jasmine_intrasample_noBND_custom_suppvec_alphanumeric_header_JASMINE.vcf.gz"),
    ("gustafson", "1000g-ont", "Gustafson_etal_2024_preprint_SUPPLEMENTAL/20240423_jasmine_intrasample_noBND_custom_suppvec_alphanumeric_header_JASMINE.vcf.gz.csi"),
    ("gustafson", "1000g-ont", "Gustafson_etal_2024_preprint_SUPPLEMENTAL/20240507_AWS_README.txt"),
    ("gustafson", "1000g-ont", "Gustafson_etal_2024_preprint_SUPPLEMENTAL/Supplemental_Tables_S1-S10.xlsx"),
    ("gustafson", "1000g-ont", "PROCESSED_DATA/1kGP_LRSC_500_ONT_Metadata.tsv"),
    ("gustafson", "1000g-ont", "PROCESSED_DATA/READ_ME.txt"),
    ("hprc", "human-pangenomics", "pangenomes/freeze/release2/minigraph-cactus/hprc-v2.0-mc-grch38.wave.vcf.gz"),
    ("hprc", "human-pangenomics", "pangenomes/freeze/release2/minigraph-cactus/hprc-v2.0-mc-grch38.wave.vcf.gz.tbi"),
    ("labels", "1000genomes", "release/20130502/integrated_call_samples_v3.20130502.ALL.panel"),
    ("labels", "1000genomes", "release/20130502/integrated_call_samples.20130502.ALL.ped"),
    ("labels", "1000genomes", "1000G_2504_high_coverage/additional_698_related/20130606_g1k_3202_samples_ped_population.txt"),
    ("hprc", "human-pangenomics", "pangenomes/freeze/release2/minigraph-cactus/hprc-v2.0-mc-chm13.wave.vcf.gz"),
    ("hprc", "human-pangenomics", "pangenomes/freeze/release2/minigraph-cactus/hprc-v2.0-mc-chm13.wave.vcf.gz.tbi"),
    ("liftover", "human-pangenomics", "T2T/CHM13/assemblies/chain/v1_nflo/chm13v2-grch38.chain"),
    # Phase 4a: stage-1 caller inputs of the graph augmentation (hg38 multi-sample consensus calls)
    ("graphinput", "1kg-ont-vienna", "release/v1.1/graph-augmentation/delins.sniffles.hg38.liftedT2T.13Nov2023.nygc.vcf.gz"),
    ("graphinput", "1kg-ont-vienna", "release/v1.1/graph-augmentation/delins.sniffles.hg38.liftedT2T.13Nov2023.nygc.vcf.gz.tbi"),
    ("graphinput", "1kg-ont-vienna", "release/v1.1/graph-augmentation/delins.delly.hg38.liftedT2T.13Nov2023.nygc.vcf.gz"),
    ("graphinput", "1kg-ont-vienna", "release/v1.1/graph-augmentation/delins.delly.hg38.liftedT2T.13Nov2023.nygc.vcf.gz.tbi"),
    ("graphinput", "1kg-ont-vienna", "release/v1.1/graph-augmentation/SVarp-hg38_biallelic_truvari_filtered.vcf.gz"),
    ("graphinput", "1kg-ont-vienna", "release/v1.1/graph-augmentation/SVarp-hg38_biallelic_truvari_filtered.vcf.gz.tbi"),
    # Phase 1b: per-sample files of the 15 samples in both Vienna 967 and Gustafson 500 (hg38 Sniffles v2.6.2, EEE insdel calls, cramino stats)
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG00171.XX.FIN.EUR_sniffles_v2.6.2.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG00171.XX.FIN.EUR_sniffles_v2.6.2.vcf.gz.csi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG00513.XX.CHS.EAS_sniffles_v2.6.2.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG00513.XX.CHS.EAS_sniffles_v2.6.2.vcf.gz.csi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG00731.XY.PUR.AMR_sniffles_v2.6.2.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG00731.XY.PUR.AMR_sniffles_v2.6.2.vcf.gz.csi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG01258.XY.CLM.AMR_sniffles_v2.6.2.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG01258.XY.CLM.AMR_sniffles_v2.6.2.vcf.gz.csi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG03009.XY.BEB.SAS_sniffles_v2.6.2.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG03009.XY.BEB.SAS_sniffles_v2.6.2.vcf.gz.csi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG03057.XY.MSL.AFR_sniffles_v2.6.2.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG03057.XY.MSL.AFR_sniffles_v2.6.2.vcf.gz.csi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG03066.XY.MSL.AFR_sniffles_v2.6.2.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG03066.XY.MSL.AFR_sniffles_v2.6.2.vcf.gz.csi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG03086.XX.MSL.AFR_sniffles_v2.6.2.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG03086.XX.MSL.AFR_sniffles_v2.6.2.vcf.gz.csi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG03212.XX.MSL.AFR_sniffles_v2.6.2.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG03212.XX.MSL.AFR_sniffles_v2.6.2.vcf.gz.csi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG03391.XY.MSL.AFR_sniffles_v2.6.2.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG03391.XY.MSL.AFR_sniffles_v2.6.2.vcf.gz.csi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG03437.XX.MSL.AFR_sniffles_v2.6.2.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG03437.XX.MSL.AFR_sniffles_v2.6.2.vcf.gz.csi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG03499.XX.ESN.AFR_sniffles_v2.6.2.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG03499.XX.ESN.AFR_sniffles_v2.6.2.vcf.gz.csi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG03548.XX.MSL.AFR_sniffles_v2.6.2.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/HG03548.XX.MSL.AFR_sniffles_v2.6.2.vcf.gz.csi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/GM19238.XX.YRI.AFR_sniffles_v2.6.2.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/GM19238.XX.YRI.AFR_sniffles_v2.6.2.vcf.gz.csi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/GM20847.XX.GIH.SAS_sniffles_v2.6.2.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/SNIFFLES_v2.6.2/GM20847.XX.GIH.SAS_sniffles_v2.6.2.vcf.gz.csi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG00171.insdel.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG00171.insdel.vcf.gz.tbi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG00513.insdel.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG00513.insdel.vcf.gz.tbi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG00731.insdel.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG00731.insdel.vcf.gz.tbi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG01258.insdel.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG01258.insdel.vcf.gz.tbi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG03009.insdel.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG03009.insdel.vcf.gz.tbi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG03057.insdel.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG03057.insdel.vcf.gz.tbi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG03066.insdel.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG03066.insdel.vcf.gz.tbi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG03086.insdel.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG03086.insdel.vcf.gz.tbi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG03212.insdel.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG03212.insdel.vcf.gz.tbi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG03391.insdel.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG03391.insdel.vcf.gz.tbi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG03437.insdel.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG03437.insdel.vcf.gz.tbi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG03499.insdel.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG03499.insdel.vcf.gz.tbi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG03548.insdel.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/HG03548.insdel.vcf.gz.tbi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/GM19238.insdel.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/GM19238.insdel.vcf.gz.tbi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/GM20847.insdel.vcf.gz"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/EEE_SV_CALLS/GM20847.insdel.vcf.gz.tbi"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/CRAMINO/HG00171_aligned_hg38_cramino.txt"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/CRAMINO/HG00513_aligned_hg38_cramino.txt"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/CRAMINO/HG00731_aligned_hg38_cramino.txt"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/CRAMINO/HG01258_aligned_hg38_cramino.txt"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/CRAMINO/HG03009_aligned_hg38_cramino.txt"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/CRAMINO/HG03057_aligned_hg38_cramino.txt"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/CRAMINO/HG03066_aligned_hg38_cramino.txt"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/CRAMINO/HG03086_aligned_hg38_cramino.txt"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/CRAMINO/HG03212_aligned_hg38_cramino.txt"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/CRAMINO/HG03391_aligned_hg38_cramino.txt"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/CRAMINO/HG03437_aligned_hg38_cramino.txt"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/CRAMINO/HG03499_aligned_hg38_cramino.txt"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/CRAMINO/HG03548_aligned_hg38_cramino.txt"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/CRAMINO/GM19238_aligned_hg38_cramino.txt"),
    ("gustafson500", "1000g-ont", "PROCESSED_DATA/ALIGNED_TO_HG38/CRAMINO/GM20847_aligned_hg38_cramino.txt"),
]


def make_client():
    return boto3.client("s3", config=Config(signature_version=UNSIGNED))


def utc_now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def hash_file(path):
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(CHUNK)
            if not block:
                break
            md5.update(block)
            sha.update(block)
    return md5.hexdigest(), sha.hexdigest()


def fetch(client, dataset, bucket, key, local_path):
    """Return (size, s3_last_modified_iso, download_date_utc, status)."""
    head = client.head_object(Bucket=bucket, Key=key)
    size = head["ContentLength"]
    lm = head["LastModified"].astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    status = "downloaded"
    if os.path.exists(local_path) and os.path.getsize(local_path) == size:
        status = "skipped_existing"
    else:
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        client.download_file(bucket, key, local_path)
        if os.path.getsize(local_path) != size:
            raise IOError(f"size mismatch after download: {local_path}")
    return size, lm, utc_now_iso(), status


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUTDIR
    seen = set()
    for dataset, _, key in FILES:
        name = (dataset, os.path.basename(key))
        if name in seen:
            raise SystemExit(f"duplicate local name: {name}")
        seen.add(name)

    client = make_client()
    results = {}
    failures = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {}
        for dataset, bucket, key in FILES:
            local = os.path.join(outdir, dataset, os.path.basename(key))
            futures[pool.submit(fetch, client, dataset, bucket, key, local)] = (dataset, bucket, key, local)
        for fut in as_completed(futures):
            dataset, bucket, key, local = futures[fut]
            try:
                results[key] = (dataset, bucket, key, local) + fut.result()
                print(f"[{results[key][-1]}] {bucket}/{key}", flush=True)
            except Exception as exc:  # record and continue; script is restartable
                failures.append((bucket, key, repr(exc)))
                print(f"[FAILED] {bucket}/{key}: {exc!r}", flush=True)

    rows = []
    for dataset, bucket, key in FILES:
        if key not in results:
            continue
        dataset, bucket, key, local, size, lm, dl_date, _status = results[key]
        md5, sha = hash_file(local)
        rel = os.path.relpath(local, outdir)
        rows.append([dataset, f"s3://{bucket}/{key}", rel, str(size), md5, sha, lm, dl_date])

    os.makedirs(os.path.dirname(MANIFEST_PATH), exist_ok=True)
    with open(MANIFEST_PATH, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["dataset", "s3_uri", "local_relpath", "size_bytes", "md5", "sha256",
                    "s3_last_modified", "download_date_utc"])
        w.writerows(rows)

    total = sum(int(r[3]) for r in rows)
    print(f"files_in_manifest={len(rows)} total_bytes={total} failures={len(failures)}", flush=True)
    for f in failures:
        print(f"FAILED {f[0]}/{f[1]} {f[2]}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
