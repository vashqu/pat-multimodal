"""Extract NHANES 2013-14 minute-level MIMS as (n, 7*1440) arrays, days 2..8 (full days).

Day 1 and day 9 are partial (device handed out / returned mid-day), so we use days 2-8.
NaN = missing OR non-wear (PAXPREDM == 3; verified empirically: mean MIMS ~0.09, ~91% zeros)
or sentinel MIMS < 0.

Writes data_proc/mims_2013.npz : seqn (n,), x (n, 10080) float32 with NaN, wear (n, 10080) uint8 code
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "data_raw" / "physionet_minute"
OUT = ROOT / "data_proc"
FIRST_SEQN_1314 = 73557
DAYS = list(range(2, 9))  # PAXDAYM 2..8

cols = None
def read_days(fname):
    out = {}
    for ch in pd.read_csv(P / fname, chunksize=20000):
        ch = ch[(ch.SEQN >= FIRST_SEQN_1314) & ch.PAXDAYM.isin(DAYS)]
        mins = ch.filter(like="min_").to_numpy(dtype=np.float32)
        for s, d, row in zip(ch.SEQN.to_numpy(), ch.PAXDAYM.to_numpy(), mins):
            out[(int(s), int(d))] = row
    return out

mims = read_days("nhanes_1440_PAXMTSM.csv.xz")
wear = read_days("nhanes_1440_PAXPREDM.csv.xz")
seqns = sorted({s for s, _ in mims})

X, W, keep = [], [], []
for s in seqns:
    if not all((s, d) in mims and (s, d) in wear for d in DAYS):
        continue  # require all 7 full days to be present in the file
    x = np.concatenate([mims[(s, d)] for d in DAYS])
    w = np.concatenate([wear[(s, d)] for d in DAYS])
    keep.append(s); X.append(x); W.append(w)

X = np.stack(X).astype(np.float32)
W = np.nan_to_num(np.stack(W), nan=0).astype(np.uint8)
X[(X < 0) | (W == 3)] = np.nan
print("participants seen in 2013-14 minute data:", len(seqns), "| with all 7 full days present:", len(keep))
print("overall NaN fraction:", float(np.isnan(X).mean()))
np.savez_compressed(OUT / "mims_2013.npz", seqn=np.array(keep), x=X, wear=W)
