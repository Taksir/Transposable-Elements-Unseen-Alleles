"""Shared code for phase 4g."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4f_lib import *
W4G = os.path.join(WORK, "phase4g"); OUT4G = os.path.join(REPO, "results", "phase4g")
os.makedirs(W4G, exist_ok=True); os.makedirs(OUT4G, exist_ok=True)
GR = os.path.join(DATA, "graphinput")
DELLY = os.path.join(GR, "delins.delly.hg38.liftedT2T.13Nov2023.nygc.vcf.gz")
PANEL_BI = os.path.join(VIENNA, "giggles-panel-biallelic.vcf.gz")
_m = pd.read_csv(os.path.join(REPO, "results", "phase4f", "m_range_and_u.tsv"), sep="\t")
_m = _m[(_m.kind == "plateau_cells") & (_m.plateau_ge == 15) & (~_m.excl_ambiguous.astype(bool))].set_index("family")
M_COMMON = _m.m_common.to_dict(); M_RARE = _m.m_rare.to_dict()   # read from results/phase4f/m_range_and_u.tsv


def kclass(k):
    return np.minimum(np.asarray(k), 2)
