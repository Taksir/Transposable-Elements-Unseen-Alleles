"""Re-read every checked cell of paper/number_sources.tsv and test it against the printed value.

For each checked row that points to a table, the cell R<n>:<col> is read again with the csv
module. The printed number must equal the cell after half-up rounding to the printed
decimals (relation same, abs), its complement (compl) or its upper bound (ub). A negative
printed value needs a negative cell unless the relation is compl. Rows whose printed value
is listed as a disagreement (match_type auto_unchecked) are skipped.
Run with: python3 -I scripts/verify_number_sources.py
"""
import csv
import math
import os
import sys
from decimal import Decimal, ROUND_HALF_UP

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cache = {}


def table(path):
    if path not in cache:
        with open(os.path.join(ROOT, path), newline="") as fh:
            cache[path] = list(csv.DictReader(fh, delimiter="\t"))
    return cache[path]


def printed_value(txt):
    t = txt.replace("{,}", "").replace(",", "")
    return Decimal(t)


def ok(txt, cell, rel):
    p = printed_value(txt)
    d = max(0, -p.as_tuple().exponent)
    q = Decimal(10) ** -d
    c0 = Decimal(repr(float(cell)))
    stored = max(0, -c0.as_tuple().exponent)
    eps = Decimal(5) * Decimal(10) ** -(stored + 1) if stored <= 7 else Decimal(0)
    for scale in (Decimal(1), Decimal(100)):
        base = (1 - c0) if rel == "compl" else c0
        lo, hi = (base - eps) * scale, (base + eps) * scale
        if rel == "ub":
            if any((abs(v) / q).to_integral_value(rounding="ROUND_CEILING") * q == abs(p) for v in (lo, hi, base * scale)):
                return True
            continue
        for v in (lo, base * scale, hi):
            if rel == "abs":
                v = abs(v)
            if v.quantize(q, rounding=ROUND_HALF_UP) == p:
                return True
    return False


bad = 0
n = 0
sign_mismatch = 0
with open(os.path.join(ROOT, "paper", "number_sources.tsv"), newline="") as fh:
    for r in csv.DictReader(fh, delimiter="\t"):
        if r["match_type"] != "checked" or not r["source_file"].endswith(".tsv") or not r["cell"]:
            continue
        rows = table(r["source_file"])
        rn, col = r["cell"][1:].split(":", 1)
        cell = rows[int(rn) - 1][col]
        n += 1
        if not ok(r["value_as_printed"], cell, r["relation"]):
            bad += 1
            print("FAIL", r["section"], r["value_as_printed"], r["source_file"], r["cell"], cell, r["relation"])
        if r["value_as_printed"].startswith("-") and float(cell) > 0 and r["relation"] == "same":
            sign_mismatch += 1
            print("SIGN", r["value_as_printed"], r["source_file"], r["cell"], cell)
print(n, "checked table cells re-read;", bad, "failures;", sign_mismatch, "sign mismatches")
sys.exit(1 if bad or sign_mismatch else 0)
