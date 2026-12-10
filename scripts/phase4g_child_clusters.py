#!/usr/bin/env python3
"""Phase 4g task 4 (step 1): re-run the phase 4c HPRC r2 clustering (identical rule: |pos - rep pos| <= 50, min/max d >= 0.9) and keep, for every cluster, the haplotype states (1/0/9/8) of the
panel children whose parents are in the 908 (and in HPRC r2). Cluster order is checked against work/phase4c/hprc_clusters.tsv.gz (chrom, pos, d, ac231 must agree row by row) so that its family label can be attached.
Output work/phase4g/child_clusters.pkl."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4g_lib import *
W4C = os.path.join(WORK, "phase4c")
hs = open(os.path.join(W4C, "hprc_samples_231.txt")).read().split()
pp = panel_parents(); pp = pp[pp.in_908 & pp.child.isin(hs)]
children = sorted(pp.child.unique()); cidx = [hs.index(c) for c in children]
cols = np.array([[2 * i, 2 * i + 1] for i in cidx]).ravel()
print("children", len(children), flush=True)
rows = []
for chrom in [f"chr{i}" for i in range(1, 23)] + ["chrX"]:
    recs = []
    for line in open(os.path.join(W4C, "hprc", chrom + ".tsv")):
        t = line.rstrip("\n").split("\t"); h = np.frombuffer(t[9].encode(), dtype=np.uint8)
        if not (h == 49).any(): continue
        recs.append((int(t[1]), int(t[3]), h))
    recs.sort(key=lambda r: (r[0], r[1]))
    open_cl = []; done = []
    for pos, d, h in recs:
        nc = int((h == 49).sum()); hit = None
        for c in open_cl:
            if abs(pos - c["pos"]) <= 50 and min(d, c["d"]) / max(d, c["d"]) >= 0.9: hit = c; break
        if hit is None:
            open_cl = [c for c in open_cl if pos - c["pos"] <= 50]
            open_cl.append(dict(pos=pos, d=d, one=(h == 49), miss=(h == 57), zero=(h == 48), best=nc)); done.append(open_cl[-1])
        else:
            hit["one"] |= (h == 49); hit["miss"] |= (h == 57); hit["zero"] |= (h == 48)
            if (nc, d) > (hit["best"], hit["d"]): hit.update(best=nc, d=d)
    for c in done:
        st = np.where(c["one"], 1, np.where(c["miss"], 9, np.where(c["zero"], 0, 8))).astype(np.int8)
        rows.append((chrom, c["pos"], c["d"], int((st == 1).sum()), "".join(map(str, st[cols]))))
    print(chrom, len(done), flush=True)
C = pd.DataFrame(rows, columns=["chrom", "pos", "d", "ac231", "child_states"])
H = pd.read_csv(os.path.join(W4C, "hprc_clusters.tsv.gz"), sep="\t", dtype={"chrom": str}, usecols=["chrom", "pos", "d", "ac231", "family", "p_Alu", "p_L1", "p_SVA", "lv_max", "n_members", "seq_len", "seq_polyA_end"])
assert len(H) == len(C) and (H.chrom.values == C.chrom.values).all() and (H.pos.values == C.pos.values).all() and (H.d.values == C.d.values).all() and (H.ac231.values == C.ac231.values).all()
C = pd.concat([C, H[["family", "lv_max", "n_members"]]], axis=1)
C.attrs["children"] = children
C.to_pickle(os.path.join(W4G, "child_clusters.pkl")); pd.Series(children).to_csv(os.path.join(W4G, "children.txt"), index=False, header=False)
print("done", len(C), "clusters; identical to hprc_clusters order")
