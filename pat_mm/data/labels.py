"""Outcome labels (schema `labels-v2-ascertained-medication`).

depression       PHQ-9 total >= 10, all 9 items answered in {0..3} (no prorating)           [adults]
phq9_total       continuous PHQ-9 (secondary OUTCOME, never a depression predictor)
phq9_nonsomatic  items 1,2,6,7,9 summed (secondary continuous outcome; no data-driven threshold)
ssri_use         >= 1 identified drug among the six SSRI generics (ingredient-token match, combinations included)
benzo_use        >= 1 identified drug whose Multum class text contains "benzodiazepine" (Z-drugs are NOT included)
antidep_use      >= 1 identified drug with an antidepressant Multum class (descriptive / sensitivity only)
sleep_disorder   SLQ060 == 1 (lifetime "ever told by a doctor you have a sleep disorder"); 2 -> 0; else unknown
sleep_abnormal   three-valued OR: disorder OR usual weekday/workday sleep (SLD010H, 12 = top-code) <= 5 or >= 12 h;
                 positive if any known component is positive, negative only if both are known negative.

Medication ascertainment (conservative, per class): known positive drug -> 1 even if another drug is unidentified;
valid explicit no-medication interview (RXDUSE == 2) -> 0; RXDUSE == 1 with ALL reported drugs identified and none in
the class -> 0; everything else (RXDUSE 7/9/missing, or an unidentified drug and no class positive) -> unknown (NaN).
`unknown_policy="negative"` reproduces the legacy / paper-style rule (unknown identity treated as absence) as a
named sensitivity. These are NOT verified to equal the PAT paper's exact cohort/drug list.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ..provenance import digest

# Vilazodone/vortioxetine are multimodal serotonergic agents, not classical SSRIs -> excluded on purpose.
SSRI_GENERICS = ("CITALOPRAM", "ESCITALOPRAM", "FLUOXETINE", "FLUVOXAMINE", "PAROXETINE", "SERTRALINE")
SOMATIC_ITEMS = ("DPQ030", "DPQ040", "DPQ050", "DPQ080")  # sleep, energy, appetite, psychomotor
NONSOMATIC_ITEMS = ("DPQ010", "DPQ020", "DPQ060", "DPQ070", "DPQ090")
UNIDENTIFIED_DRUG_CODES = ("99999", "77777", "55555")      # don't know / refused / unknown (RXQ_RX_H RXDDRUG)
CLASS_MAP_VERSION = "drugclass-v1"
CLASS_RULES = {"ssri": f"ingredient token in {list(SSRI_GENERICS)}",
               "benzo": "Multum category text (RXDDCN*) contains 'benzodiazepine'",
               "antidep": "Multum category text (RXDDCN*) contains 'antidepress'"}


def phq9_labels(dpq: pd.DataFrame) -> pd.DataFrame:
    d = dpq.drop_duplicates("SEQN").set_index("SEQN")
    items = [f"DPQ0{i}0" for i in range(1, 10)]
    x = d[items].where(d[items].isin([0, 1, 2, 3]))
    total = x.sum(axis=1, min_count=9)
    ns = x[list(NONSOMATIC_ITEMS)].sum(axis=1, min_count=len(NONSOMATIC_ITEMS))
    no_sleep = x.drop(columns="DPQ030").sum(axis=1, min_count=8)
    out = pd.DataFrame({"phq9_total": total, "phq9_nonsomatic": ns, "phq8_no_sleep_item": no_sleep})
    out["depression"] = (total >= 10).astype(float).where(total.notna())
    return out


def _tokens(name: str) -> set[str]:
    return set(t for t in re.split(r"[^A-Z]+", str(name).upper()) if t)


def drug_class_map(rx_drug: pd.DataFrame) -> pd.DataFrame:
    """Versioned per-drug class flags from RXQ_DRUG (one row per RXDDRGID)."""
    d = rx_drug.copy()
    cat_cols = [c for c in d.columns if c.startswith("RXDDCN")]
    text = d[cat_cols].fillna("").astype(str).agg(" ".join, axis=1).str.lower() if cat_cols else pd.Series("", index=d.index)
    d["is_benzo"] = text.str.contains("benzodiazepine")
    d["is_antidep"] = text.str.contains("antidepress")
    d["is_ssri"] = d["RXDDRUG"].map(lambda s: bool(_tokens(s) & set(SSRI_GENERICS)))
    d["RXDDRGID"] = d["RXDDRGID"].astype(str).str.strip()
    out = d[["RXDDRGID", "RXDDRUG", "is_benzo", "is_antidep", "is_ssri"]].drop_duplicates("RXDDRGID")
    out.attrs["version"] = CLASS_MAP_VERSION
    out.attrs["digest"] = digest(out[["RXDDRGID", "is_benzo", "is_antidep", "is_ssri"]].to_dict("list"))
    return out


def medication_labels(rx: pd.DataFrame, rx_drug: pd.DataFrame, *, unknown_policy: str = "missing") -> pd.DataFrame:
    """Per-participant medication class labels with ascertainment fields (index SEQN).

    Columns: rx_interview_valid, rx_all_identified, n_reported, n_unidentified, ssri_use, benzo_use, antidep_use.
    `unknown_policy`: "missing" (primary, conservative) or "negative" (legacy/paper-style sensitivity)."""
    if unknown_policy not in ("missing", "negative"):
        raise ValueError(unknown_policy)
    cmap = drug_class_map(rx_drug)
    r = rx.copy()
    r["RXDDRGID"] = r["RXDDRGID"].fillna("").astype(str).str.strip()
    r = r.merge(cmap.drop(columns="RXDDRUG"), on="RXDDRGID", how="left")
    use = r.groupby("SEQN")["RXDUSE"].agg(lambda s: tuple(sorted(set(s.dropna()))))
    contradictory = use.map(len) > 1
    if contradictory.any():
        raise ValueError(f"contradictory RXDUSE within participant: {use[contradictory].head().to_dict()}")
    rxduse = use.map(lambda t: t[0] if t else np.nan)
    drug_rows = r[r["RXDUSE"] == 1]
    identified = drug_rows["RXDDRGID"].isin(set(cmap["RXDDRGID"])) & (drug_rows["RXDDRGID"] != "")
    g = drug_rows.assign(identified=identified).groupby("SEQN")
    out = pd.DataFrame(index=rxduse.index)
    out["rxduse"] = rxduse
    out["rx_interview_valid"] = rxduse.isin([1, 2]).astype(float)
    out["n_reported"] = g.size().reindex(out.index).fillna(0).astype(int)
    out["n_unidentified"] = (g["identified"].apply(lambda s: int((~s).sum()))).reindex(out.index).fillna(0).astype(int)
    out["rx_all_identified"] = ((out.n_unidentified == 0) & out.rxduse.isin([1, 2])).astype(float)
    bad = out[(out.rxduse == 2) & (out.n_reported > 0)]
    if len(bad):
        raise ValueError(f"RXDUSE==2 participants with reported drug rows: {bad.index[:5].tolist()}")
    for cls in ("ssri", "benzo", "antidep"):
        pos = drug_rows.groupby("SEQN")[f"is_{cls}"].apply(lambda s: bool(s.fillna(False).any())).reindex(out.index).fillna(False)
        lab = pd.Series(np.nan, index=out.index)
        lab[out.rxduse == 2] = 0.0
        all_known = (out.rxduse == 1) & (out.n_unidentified == 0)
        lab[all_known & ~pos] = 0.0
        if unknown_policy == "negative":
            lab[(out.rxduse == 1) & ~pos] = 0.0
        lab[(out.rxduse == 1) & pos] = 1.0
        out[f"{cls}_use"] = lab
    out.attrs.update(class_map_version=CLASS_MAP_VERSION, class_map_digest=cmap.attrs["digest"], unknown_policy=unknown_policy)
    return out.drop(columns="rxduse")


def sleep_labels(slq: pd.DataFrame) -> pd.DataFrame:
    d = slq.drop_duplicates("SEQN").set_index("SEQN")
    dis = d["SLQ060"].map({1.0: 1.0, 2.0: 0.0})
    hrs = d["SLD010H"].where(~d["SLD010H"].isin([77, 99]))
    extreme = ((hrs >= 12) | (hrs <= 5)).astype(float).where(hrs.notna())
    pos = (dis == 1) | (extreme == 1)
    known = dis.notna() & extreme.notna()
    ab = pos.astype(float).where(pos | known)
    return pd.DataFrame({"sleep_disorder": dis, "sleep_abnormal": ab})


def build_labels(files: dict[str, pd.DataFrame], index: pd.Index | None = None) -> pd.DataFrame:
    med = medication_labels(files["RXQ_RX_H"], files["RXQ_DRUG"])
    legacy = medication_labels(files["RXQ_RX_H"], files["RXQ_DRUG"], unknown_policy="negative")
    legacy = legacy[["ssri_use", "benzo_use", "antidep_use"]].add_suffix("_unknown_as_negative")
    parts = [phq9_labels(files["DPQ_H"]), med, legacy, sleep_labels(files["SLQ_H"])]
    out = pd.concat(parts, axis=1)
    if index is not None:
        out = out.reindex(index)
    out.index.name = "SEQN"
    out.attrs.update(class_map_version=med.attrs["class_map_version"], class_map_digest=med.attrs["class_map_digest"])
    return out
