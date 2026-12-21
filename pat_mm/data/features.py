"""Build the tabular feature table, its machine-readable dictionary, availability reasons and survey frames from
configs/features.yaml (schema `features-v2-dictionary-categorical`).

Each variable is a raw column (file + col, optional per-column NA-code set, op, domain) or a derived variable whose
function lives in DERIVED below. Derived functions receive (files, built, **args):
  files - dict of NHANES DataFrames (SEQN column), built - dict of already-built variables (Series by SEQN).
Every variable records its SOURCE FILES (including derived dependencies) so leakage guards can work on sources,
not only on block names.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# files each derived function reads directly
DERIVED_FILES: dict[str, list[str]] = {
    "bp_sys_mean": ["BPX_H"], "bp_dia_mean": ["BPX_H"], "smoking_status": ["SMQ_H"],
    "comorbidity_count": ["MCQ_H", "DIQ_H", "BPQ_H"], "comorbidity_n_answered": ["MCQ_H", "DIQ_H", "BPQ_H"],
    "dxa_alm_kg": ["DXX_H"], "n_teeth_missing": ["OHXDEN_H"], "homa_ir": ["GLU_H", "INS_H"], "nlr": ["CBC_H"],
    "plr": ["CBC_H"], "pfq_n_difficulty": ["PFQ_H", "DEMO_H"], "phq9_total": ["DPQ_H"],
    "phq8_no_sleep_item": ["DPQ_H"], "dr1_valid": ["DR1TOT_H"], "grip_per_bmi": [], "dxa_alm_per_bmi": [],
}
CODEBOOK = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/{file}.htm"


def _col(files: dict, file: str, col: str) -> pd.Series:
    df = files[file].drop_duplicates("SEQN").set_index("SEQN")
    return df[col].astype(float)


def _cols(files: dict, file: str, cols: list[str]) -> pd.DataFrame:
    df = files[file].drop_duplicates("SEQN").set_index("SEQN")
    return df[[c for c in cols if c in df.columns]].astype(float)


# ------------------------------------------------------------------ derived variables
def bp_sys_mean(files, built, min_valid: float = 1):
    """Mean of available systolic readings; a reading of 0 is not a measurement (excluded)."""
    d = _cols(files, "BPX_H", [f"BPXSY{i}" for i in range(1, 5)])
    return d.where(d >= min_valid).mean(axis=1)


def bp_dia_mean(files, built, min_valid: float = 1):
    """Mean of available diastolic readings >= `min_valid`. Primary protocol min_valid=1 excludes only 0 (Korotkoff
    sounds to zero); min_valid=30 is the legacy reliability cutoff, kept as a named sensitivity."""
    d = _cols(files, "BPX_H", [f"BPXDI{i}" for i in range(1, 5)])
    return d.where(d >= min_valid).mean(axis=1)


def grip_per_bmi(files, built):
    return built["grip_kg"] / built["bmi"]


def dxa_alm_kg(files, built):
    d = _cols(files, "DXX_H", ["DXDLALE", "DXDRALE", "DXDLLLE", "DXDRLLE"])
    return d.sum(axis=1, min_count=4) / 1000.0  # g -> kg, appendicular lean mass (excl. BMC)


def dxa_alm_per_bmi(files, built):
    return built["dxa_alm_kg"] / built["bmi"]


TEETH = [f"OHX{n:02d}TC" for n in list(range(2, 16)) + list(range(18, 32))]


def n_teeth_missing(files, built):
    """Absent teeth (code 4) among the 28 non-third-molars (#2-15, #18-31). Codes 1 primary, 2 permanent, 3 implant,
    5 root fragment (present) are assessed-not-absent. Requires a complete dentition exam (OHDDESTS == 1) and EVERY
    tooth assessed in {1..5}; code 9 (could not assess) or a missing tooth code makes the count missing."""
    df = files["OHXDEN_H"].drop_duplicates("SEQN").set_index("SEQN")
    t = df[[c for c in TEETH if c in df.columns]]
    assessed = t.isin([1, 2, 3, 4, 5]).all(axis=1) & (t.shape[1] == len(TEETH))
    out = (t == 4).sum(axis=1).astype(float)
    return out.where((df["OHDDESTS"] == 1) & assessed)


def homa_ir(files, built):
    return _col(files, "GLU_H", "LBXGLU") * _col(files, "INS_H", "LBXIN") / 405.0


def nlr(files, built):
    return _col(files, "CBC_H", "LBDNENO") / _col(files, "CBC_H", "LBDLYMNO")


def plr(files, built):
    return _col(files, "CBC_H", "LBXPLTSI") / _col(files, "CBC_H", "LBDLYMNO")


def smoking_status(files, built):
    """1 never, 2 former, 3 current (nominal categories). NaN if undetermined (refused/don't know/not asked)."""
    d = files["SMQ_H"].drop_duplicates("SEQN").set_index("SEQN")
    s = pd.Series(np.nan, index=d.index)
    s[d["SMQ020"] == 2] = 1
    s[(d["SMQ020"] == 1) & (d["SMQ040"] == 3)] = 2
    s[(d["SMQ020"] == 1) & d["SMQ040"].isin([1, 2])] = 3
    return s


_COMORB = [("MCQ_H", "MCQ010"), ("MCQ_H", "MCQ160A"), ("MCQ_H", "MCQ160B"), ("MCQ_H", "MCQ160C"), ("MCQ_H", "MCQ160D"),
           ("MCQ_H", "MCQ160E"), ("MCQ_H", "MCQ160F"), ("MCQ_H", "MCQ160G"), ("MCQ_H", "MCQ160K"), ("MCQ_H", "MCQ160L"),
           ("MCQ_H", "MCQ160O"), ("MCQ_H", "MCQ220"), ("DIQ_H", "DIQ010"), ("BPQ_H", "BPQ020")]


def _comorb_matrix(files) -> pd.DataFrame:
    """1 yes / 0 no / NaN unanswered (refused, don't know, not asked) for each of the 14 conditions.
    DIQ010 borderline (3) is NOT a yes and not a no: it is unanswered for this count (kept as its own category in
    `diabetes_told`)."""
    cols = []
    for f, c in _COMORB:
        s = _col(files, f, c)
        cols.append((s == 1).astype(float).where(s.isin([1, 2])))
    return pd.concat(cols, axis=1)


def comorbidity_count(files, built):
    """Number of YES answers among answered items; all-unanswered -> missing. Interpret together with
    `comorbidity_n_answered`, since partial coverage changes the count's meaning."""
    return _comorb_matrix(files).sum(axis=1, min_count=1)


def comorbidity_n_answered(files, built):
    n = _comorb_matrix(files).notna().sum(axis=1).astype(float)
    return n.where(n > 0)


PFQ_SCREENS = ["PFQ049", "PFQ051", "PFQ054", "PFQ057", "PFQ059"]


def pfq_n_difficulty(files, built):
    """Number of the 20 PFQ061 activities answered 2-4 (some/much difficulty, unable).

    Skip logic (verified on the raw file): adults 20-59 who answer "no" to every screening item (PFQ049-PFQ059) skip
    PFQ061 -> documented "no limitation" -> 0. Code 5 (does not do activity), 7, 9 are not difficulty answers.
    Otherwise, with no PFQ061 item answered in 1-4, the value is missing (ineligible, refused, not asked)."""
    letters = "ABCDEFGHIJKLMNOPQRST"
    d = _cols(files, "PFQ_H", [f"PFQ061{l}" for l in letters])
    answered = d.isin([1, 2, 3, 4]).sum(axis=1)
    count = d.isin([2, 3, 4]).sum(axis=1).astype(float).where(answered > 0)
    scr = _cols(files, "PFQ_H", PFQ_SCREENS)
    age = _col(files, "DEMO_H", "RIDAGEYR").reindex(scr.index)
    screened_no = (scr.reindex(columns=PFQ_SCREENS) == 2).all(axis=1)
    skip_zero = screened_no & (age >= 20) & (age < 60) & (answered.reindex(scr.index).fillna(0) == 0)
    count = count.reindex(scr.index)
    count[skip_zero] = 0.0
    return count


def phq9_total(files, built):
    items = [f"DPQ0{i}0" for i in range(1, 10)]
    d = _cols(files, "DPQ_H", items).where(lambda x: x.isin([0, 1, 2, 3]))
    return d.sum(axis=1, min_count=9)  # complete responses only; no prorating


def phq8_no_sleep_item(files, built):
    items = [f"DPQ0{i}0" for i in range(1, 10) if i != 3]
    d = _cols(files, "DPQ_H", items).where(lambda x: x.isin([0, 1, 2, 3]))
    return d.sum(axis=1, min_count=8)


def dr1_valid(files, built, col):
    d = files["DR1TOT_H"].drop_duplicates("SEQN").set_index("SEQN")
    return d[col].astype(float).where(d["DR1DRSTZ"] == 1)  # reliable, complete recall only


DERIVED = {f.__name__: f for f in (
    bp_sys_mean, bp_dia_mean, grip_per_bmi, dxa_alm_kg, dxa_alm_per_bmi, n_teeth_missing, homa_ir, nlr, plr,
    smoking_status, comorbidity_count, comorbidity_n_answered, pfq_n_difficulty, phq9_total, phq8_no_sleep_item,
    dr1_valid)}


# ------------------------------------------------------------------ ops on raw columns
def _apply_op(s: pd.Series, op: str) -> pd.Series:
    if op in (None, "identity"):
        return s
    if op == "yesno":
        return s.map({1.0: 1.0, 2.0: 0.0})
    if op == "male":
        return s.map({1.0: 1.0, 2.0: 0.0})
    if op == "log1p":
        return np.log1p(s.where(s >= 0))
    if op == "log":
        return np.log(s.where(s > 0))
    raise ValueError(f"unknown op {op!r}")


def check_domain(s: pd.Series, v: dict) -> None:
    """Raise if any non-missing value (after NA-code masking, before op) violates the declared domain."""
    dom = v.get("domain")
    if not dom:
        return
    x = s.dropna()
    if "categories" in dom:
        bad = x[~x.isin([float(c) for c in dom["categories"]])]
    else:
        lo, hi = dom["range"]
        bad = x[(x < lo) | (x > hi)]
    if len(bad):
        raise ValueError(f"{v['name']} ({v.get('file')}.{v.get('col')}): {len(bad)} values outside declared domain "
                         f"{dom}: {sorted(bad.unique().tolist())[:8]}")


def variable_sources(feat_cfg: dict) -> dict[str, list[str]]:
    """Source NHANES files of each variable, following derived dependencies."""
    spec = {v["name"]: v for b in feat_cfg["blocks"].values() for v in b["vars"]}
    out: dict[str, list[str]] = {}

    def rec(name, seen=()):
        if name in out:
            return out[name]
        v = spec[name]
        if "file" in v:
            src = {v["file"]}
        else:
            src = set(DERIVED_FILES.get(v["fn"], []))
            for dep in v.get("deps", []):
                if dep in seen:
                    raise ValueError(f"cyclic dependency {name}")
                src |= set(rec(dep, seen + (name,)))
        out[name] = sorted(src)
        return out[name]

    for n in spec:
        rec(n)
    return out


def build_tabular(files: dict[str, pd.DataFrame], feat_cfg: dict, index: pd.Index | None = None):
    """Return (table, blocks); table.attrs carries kinds, tiers, sources and the dictionary DataFrame."""
    if index is None:
        index = pd.Index(files["DEMO_H"]["SEQN"].astype(int).unique(), name="SEQN")
    na_sets = feat_cfg.get("na_sets", {})
    built: dict[str, pd.Series] = {}
    blocks: dict[str, list[str]] = {}
    kinds: dict[str, str] = {}
    tiers: dict[str, str] = {}
    sources = variable_sources(feat_cfg) if feat_cfg.get("blocks") else {}
    rows = []
    for bname, b in feat_cfg["blocks"].items():
        blocks[bname] = []
        tiers[bname] = str(b.get("tier", ""))
        for v in b["vars"]:
            name = v["name"]
            if "fn" in v:
                s = DERIVED[v["fn"]](files, built, **(v.get("args") or {}))
                check_domain(s, v)
            else:
                s = _col(files, v["file"], v["col"])
                if v.get("na"):
                    s = s.where(~s.isin(na_sets[v["na"]]))
                check_domain(s, v)
                s = _apply_op(s, v.get("op"))
            built[name] = s.reindex(index).astype(float)
            blocks[bname].append(name)
            kinds[name] = v.get("kind", "numeric")
            el = v.get("eligible") or {}
            rows.append({"variable": name, "block": bname, "tier": tiers[bname], "kind": kinds[name],
                         "file": v.get("file"), "column": v.get("col"), "derived_fn": v.get("fn"),
                         "args": str(v.get("args") or ""), "deps": ",".join(v.get("deps", [])),
                         "sources": ",".join(sources.get(name, [])), "units": v.get("units"),
                         "na_codes": str(na_sets.get(v.get("na"), [])) if v.get("na") else "",
                         "op": v.get("op") or "identity", "domain": str(v.get("domain") or ""),
                         "eligible_min_age": el.get("min_age"), "eligible_max_age": el.get("max_age"),
                         "subsample": bool(b.get("subsample", False)), "weight": b.get("weight"),
                         "citation": ";".join(CODEBOOK.format(file=f) for f in sources.get(name, []))})
    table = pd.DataFrame(built, index=index)
    table.attrs["kinds"] = kinds
    table.attrs["tiers"] = tiers
    table.attrs["sources"] = sources
    table.attrs["dictionary"] = pd.DataFrame(rows)
    return table, blocks


def block_availability(table: pd.DataFrame, blocks: dict[str, list[str]]) -> pd.DataFrame:
    """Boolean per block: participant has at least one non-missing value in that block (`any` availability)."""
    return pd.DataFrame({b: table[cols].notna().any(axis=1) for b, cols in blocks.items()}, index=table.index)


def block_all_available(table: pd.DataFrame, blocks: dict[str, list[str]]) -> pd.DataFrame:
    return pd.DataFrame({b: table[cols].notna().all(axis=1) for b, cols in blocks.items()}, index=table.index)


REASONS = ("not_eligible_by_design", "not_in_source_file_unresolved", "in_file_no_valid_value", "partially_observed",
           "observed")


def availability_reasons(table: pd.DataFrame, blocks: dict[str, list[str]], feat_cfg: dict,
                         files: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Per participant x block reason code (audit/explicit control arms only, NEVER an ordinary predictor).

    not_eligible_by_design      age outside every variable's documented eligibility
    not_in_source_file_unresolved  eligible but absent from all source files: not selected for a subsample, did not
                                attend that component, or nonresponse - public files cannot separate these
    in_file_no_valid_value      present in a source file but no valid value (refused, don't know, not measured)
    partially_observed          some but not all variables observed
    observed                    all variables observed
    """
    spec = {v["name"]: v for b in feat_cfg["blocks"].values() for v in b["vars"]}
    sources = table.attrs.get("sources") or variable_sources(feat_cfg)
    age = table["age"] if "age" in table else pd.Series(np.nan, index=table.index)
    out = {}
    for b, cols in blocks.items():
        obs = table[cols].notna()
        elig = pd.Series(False, index=table.index)
        for c in cols:
            el = spec.get(c, {}).get("eligible") or {}
            lo, hi = el.get("min_age", -np.inf), el.get("max_age", np.inf)
            elig |= age.between(lo, hi)
        in_file = pd.Series(False, index=table.index)
        for f in sorted({f for c in cols for f in sources.get(c, [])} - {"DEMO_H"}):
            if f in files:
                in_file |= table.index.isin(files[f]["SEQN"].astype(int).unique())
        if not {f for c in cols for f in sources.get(c, [])} - {"DEMO_H"}:
            in_file[:] = True
        r = pd.Series("observed", index=table.index, dtype=object)
        r[obs.any(axis=1) & ~obs.all(axis=1)] = "partially_observed"
        none = ~obs.any(axis=1)
        r[none & in_file] = "in_file_no_valid_value"
        r[none & ~in_file] = "not_in_source_file_unresolved"
        r[none & ~elig] = "not_eligible_by_design"
        out[b] = pd.Categorical(r, categories=list(REASONS))
    return pd.DataFrame(out, index=table.index)


def eligibility_violations(table: pd.DataFrame, feat_cfg: dict) -> dict[str, int]:
    """Count observed values outside each variable's declared eligibility (must all be zero)."""
    out = {}
    for b in feat_cfg["blocks"].values():
        for v in b["vars"]:
            el = v.get("eligible") or {}
            if not el or v["name"] not in table:
                continue
            a = table["age"]
            bad = table[v["name"]].notna() & ~a.between(el.get("min_age", -np.inf), el.get("max_age", np.inf))
            out[v["name"]] = int(bad.sum())
    return out


def build_survey(files: dict[str, pd.DataFrame], feat_cfg: dict, index: pd.Index) -> pd.DataFrame:
    """Design variables + source-qualified weights (index SEQN). Weights with the same name in several files are
    verified identical first. Missing weight = participant not in that subsample (NOT zero-filled here)."""
    sv = feat_cfg.get("survey") or {}
    design_file = sv.get("design_file", "DEMO_H")
    d = files[design_file].drop_duplicates("SEQN").set_index("SEQN")
    out = pd.DataFrame(index=index)
    for c in sv.get("design", []):
        out[c] = d[c].reindex(index) if c in d else np.nan
    for w in sv.get("weights", []):
        f, col = w["file"], w.get("col", w["name"])
        if f not in files or col not in files[f]:
            out[w["name"]] = np.nan
            continue
        s = files[f].drop_duplicates("SEQN").set_index("SEQN")[col].astype(float)
        for other in w.get("also_in", []):
            if other in files and col in files[other]:
                o = files[other].drop_duplicates("SEQN").set_index("SEQN")[col].astype(float)
                common = s.index.intersection(o.index)
                if not np.allclose(s.loc[common], o.loc[common], equal_nan=True):
                    raise ValueError(f"weight {col} differs between {f} and {other}")
        out[w["name"]] = s.reindex(index)
    out.index.name = "SEQN"
    return out
