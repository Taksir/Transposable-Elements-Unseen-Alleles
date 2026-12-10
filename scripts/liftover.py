"""Minimal point liftover from a UCSC chain file (target -> query). Overlapping chains: highest score wins."""
import bisect
import numpy as np


class Chain:
    def __init__(self, path):
        self.by_chrom = {}
        raw = {}
        with open(path) as f:
            hdr = None
            t = q = 0
            for line in f:
                p = line.split()
                if not p:
                    continue
                if p[0] == "chain":
                    score = int(p[1]); tname = p[2]; tstart = int(p[5]); qname = p[7]; qsize = int(p[8]); qstrand = p[9]; qstart = int(p[10])
                    hdr = (score, qname, qsize, qstrand)
                    t, q = tstart, qstart
                else:
                    size = int(p[0])
                    raw.setdefault(tname, []).append((t, t + size, q, hdr))
                    if len(p) == 3:
                        t += size + int(p[1]); q += size + int(p[2])
        for c, bl in raw.items():
            bl.sort(key=lambda x: x[0])
            self.by_chrom[c] = ([b[0] for b in bl], bl)

    def lift(self, chrom, pos1):
        """1-based position -> (chrom, 1-based pos) or None."""
        if chrom not in self.by_chrom:
            return None
        starts, bl = self.by_chrom[chrom]
        t = pos1 - 1
        i = bisect.bisect_right(starts, t) - 1
        best = None
        for j in range(i, max(i - 300, -1), -1):
            ts, te, qs, (score, qname, qsize, qstrand) = bl[j]
            if ts <= t < te and (best is None or score > best[0]):
                off = qs + (t - ts)
                if qstrand == "-":
                    off = qsize - 1 - off
                best = (score, qname, off + 1)
        return None if best is None else (best[1], best[2])
