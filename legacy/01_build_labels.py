"""Build NHANES 2013-14 participant table + depression label (PHQ-9) + a few other labels.

Usage: python -I src/01_build_labels.py
Reads  data_raw/nhanes_2013/*.xpt, data_raw/physionet_minute/subject-info.csv
Writes data_proc/participants_2013.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data_raw" / "nhanes_2013"
OUT = ROOT / "data_proc"
OUT.mkdir(exist_ok=True)


def sas(name):
    d = pd.read_sas(RAW / f"{name}.xpt", format="xport", encoding="utf-8")
    # XPORT quirk: a true 0 is stored as ~5.4e-79 (IBM float "zero"); snap to exactly 0
    num = d.select_dtypes("number").columns
    d[num] = d[num].where(d[num].abs() > 1e-60, 0.0).where(d[num].notna())
    return d


demo = sas("DEMO_H")[["SEQN", "RIAGENDR", "RIDAGEYR", "RIDRETH3", "INDFMPIR", "DMDEDUC2", "WTMEC2YR"]]
dpq = sas("DPQ_H")
slq = sas("SLQ_H")

# ---- PHQ-9: DPQ010..DPQ090 coded 0-3; 7 = refused, 9 = don't know -> missing
items = [f"DPQ0{i}0" for i in range(1, 10)]
for c in items:
    dpq[c] = dpq[c].where(dpq[c].isin([0, 1, 2, 3]))
dpq["phq9_n_answered"] = dpq[items].notna().sum(axis=1)
dpq["phq9"] = dpq[items].sum(axis=1, min_count=9)  # complete cases only (no prorating)
dpq["dep_phq10"] = (dpq["phq9"] >= 10).astype(float).where(dpq["phq9"].notna())
# item 9 = suicidal ideation, item 3 = sleep, item 5 = psychomotor, item 4 = fatigue
dpq["phq9_sleep_item"] = dpq["DPQ030"]
dpq["phq9_psychomotor_item"] = dpq["DPQ080"]
dpq["phq9_fatigue_item"] = dpq["DPQ040"]
dpq["phq9_no_somatic"] = dpq[[f"DPQ0{i}0" for i in (1, 2, 6, 7, 9)]].sum(axis=1, min_count=5)

# ---- SLQ: SLQ050 ever told doctor you have trouble sleeping (1 yes, 2 no), SLQ060 ever told sleep disorder
slq["told_trouble_sleeping"] = slq["SLQ050"].map({1: 1.0, 2: 0.0})
slq["told_sleep_disorder"] = slq["SLQ060"].map({1: 1.0, 2: 0.0})

df = (demo.merge(dpq[["SEQN", "phq9", "phq9_n_answered", "dep_phq10", "phq9_sleep_item",
                       "phq9_psychomotor_item", "phq9_fatigue_item", "phq9_no_somatic"]], on="SEQN", how="left")
          .merge(slq[["SEQN", "told_trouble_sleeping", "told_sleep_disorder"]], on="SEQN", how="left"))
df["SEQN"] = df["SEQN"].astype(int)
df.to_csv(OUT / "participants_2013.csv", index=False)

print("participants in DEMO_H:", len(df))
print("age range with PHQ-9:", df.loc[df.phq9_n_answered.notna(), "RIDAGEYR"].agg(["min", "max"]).tolist())
print("PHQ-9 complete:", int(df.phq9.notna().sum()), "| depressed (>=10):", int((df.dep_phq10 == 1).sum()),
      f"({df.dep_phq10.mean():.3%} of complete)")
