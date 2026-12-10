# Transposable-Elements-Unseen-Alleles

Code, result tables and manuscript source for:

**Predicting new mobile-element insertion loci from additional long-read genomes when catalogue entry depends on carrier count**
Md Taksir Hasan Majumder, Department of Genetics, University of North Carolina at Chapel Hill.

The study estimates how many new Alu, L1 and SVA insertion loci one more long-read genome adds to a
cohort catalogue. It uses 908 unrelated genomes of the 1000 Genomes Oxford Nanopore cohort. It also
gives a model of catalogue entry that depends on carrier count, and design rules for cohort size,
depth and allocation across populations.

## Layout

- `unseen/` estimator package: Good-Toulmin, smoothed Good-Toulmin, linear-programming estimators, jackknife, genome bootstrap, simulation.
- `tests/` tests of the package (`python3 tests/test_unseen.py`).
- `scripts/` analysis scripts. File names keep the analysis stage (`phase1` to `phase6`).
- `results/` result tables and figures by analysis stage. Each folder has a README. A README marks tables that a later table replaces.
- `theory/` derivations (LaTeX and PDF).
- `paper/` manuscript and supplement (LaTeX, figures, PDF), `make_figures.py`, and `number_sources.tsv`, which maps each printed number to its source.
- `data_manifest.tsv` one row per input file: S3 URI, size, md5, sha256.

## Setup

    apt-get install -y bcftools tabix
    pip install -r requirements.txt
    python3 scripts/download_data.py /path/to/data

The scripts read the data folder from the environment variable `TP2_DATA` and write intermediate
files to `TP2_WORK`. Some scripts hold a default path under `/home/user/tp2`. Set the two variables,
or change those paths, before you run them. Raw data is not in this repository (about 8 GB).

## Reproduce the paper

    python3 paper/make_figures.py                 # figures from the result tables
    python3 scripts/trace_numbers.py              # rebuild paper/number_sources.tsv
    python3 scripts/verify_number_sources.py      # re-read each checked source cell
    cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main

The manuscript uses the publisher's LaTeX package for Statistical Applications in Genetics and Molecular Biology. `dgruyter.sty` is not part of this repository. Download the template archive from the journal page (https://www.degruyterbrill.com/journal/key/sagmb/html) and put `dgruyter.sty` in `paper/` before you compile. `paper/sagmb.bst` is the reference style. `paper/submission/` holds the files the journal wants as separate uploads: figures (EPS and 600 dpi TIFF), the tables, and the filled declarations form.

## Data

Open data on public S3 only: `s3://1kg-ont-vienna`, `s3://1000g-ont`, `s3://human-pangenomics`,
`s3://1000genomes`. Exact paths are in `data_manifest.tsv`.

The 1KG-ONT-Vienna data were generated at the Institute of Molecular Pathology (Vienna, Austria)
with funds provided by Boehringer-Ingelheim.

## Use of AI

Claude (Anthropic) was used for literature search, language editing and checking for errors, and to write code.

## License

MIT. See `LICENSE`.
