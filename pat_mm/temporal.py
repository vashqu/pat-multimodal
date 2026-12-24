"""NHANES 2011-12 (cycle G) temporal validation support.

Design: the frozen 2013-14 pipeline addresses files by their cycle-H names (DEMO_H, ...). Instead of editing that
code, 2011-12 files are downloaded to `data_raw/nhanes_2011/` under their real names (DEMO_G, ...) and loaded into a
dict keyed by the H name, so `build_tabular`, `build_labels`, etc. run unchanged. Every substitution is explicit
(`G_NAME`), and a column-level harmonisation report is produced before anything is modelled.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

from .paths import DATA_RAW
from .data.nhanes_io import XPT_MAGIC, read_xpt

NHANES_2011_RAW = DATA_RAW / "nhanes_2011"
BASE_2011 = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles"
SEQN_2011 = (62161, 71916)          # SEQN range of NHANES 2011-12 (73557 is the first 2013-14 SEQN)

# H name -> 2011-12 file name (default: replace the _H suffix by _G). None = no 2011-12 counterpart (checked by
# download attempt; recorded, never silently substituted with a different construct).
G_NAME_OVERRIDES: dict[str, str | None] = {
    "RXQ_DRUG": "RXQ_DRUG",       # cycle-independent Multum drug file (lives in the 1988 folder; reused as-is)
    "COT_H": "COTNAL_G",          # 2011-12 serum cotinine is in COTNAL_G (LBXCOT, LBDCOTLC identical names)
    "INS_H": "GLU_G",             # 2011-12 fasting insulin (LBXIN, LBDINSI, WTSAF2YR) lives in the glucose file
    "DLQ_H": None,                # disability questionnaire DLQ starts in 2013-14 (overlap block only)
    "SSSNFL_H": None,             # serum NfL: 2013-14 surplus only (Tier C)
    "PFAS_H": None,               # 2011-12 PFAS is PFC_G with different analytes (Tier C; not used here)
}


def g_name(h_name: str) -> str | None:
    if h_name in G_NAME_OVERRIDES:
        return G_NAME_OVERRIDES[h_name]
    if not h_name.endswith("_H"):
        raise ValueError(f"unexpected file name {h_name}")
    return h_name[:-2] + "_G"


def download_g(name: str, root: Path = NHANES_2011_RAW, timeout: int = 180) -> tuple[Path | None, str]:
    """Download one 2011-12 file; returns (path or None, status). Validates the XPORT header."""
    dest = root / f"{name}.xpt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and XPT_MAGIC in dest.read_bytes()[:40]:
        return dest, "cached"
    if name == "RXQ_DRUG":
        from .paths import NHANES_RAW
        src = NHANES_RAW / "RXQ_DRUG.xpt"
        dest.write_bytes(src.read_bytes())
        return dest, "copied from 2013 raw (cycle-independent)"
    url = f"{BASE_2011}/{name}.xpt"
    r = requests.get(url, timeout=timeout)
    if r.status_code != 200 or XPT_MAGIC not in r.content[:40]:
        return None, f"absent (status {r.status_code}, {len(r.content)} bytes)"
    dest.write_bytes(r.content)
    return dest, "downloaded"


# Variables whose definition must be harmonised in BOTH cycles (applied identically to development and validation).
COMMON_ITEM_MASKS = {("MCQ_H", "MCQ160O"): "COPD item not asked in 2011-12: removed from the comorbidity count in both cycles"}


def mask_common_items(files: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Set the non-harmonisable items to missing (both cycles), so derived counts use the common item set."""
    out = dict(files)
    for (f, c) in COMMON_ITEM_MASKS:
        if f in out:
            out[f] = out[f].assign(**{c: float("nan")})
    return out


def mask_out_of_domain(files: dict[str, pd.DataFrame], feat_cfg: dict) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    """Validation-cycle rule: a raw value outside the domain frozen on 2013-14 (after its NA codes are excluded) is
    set to missing. Returns (files, report rows). NA codes themselves are left for the frozen builder to handle."""
    out = {k: v.copy() for k, v in files.items()}
    na_sets = feat_cfg.get("na_sets", {})
    rows = []
    for bname, b in feat_cfg["blocks"].items():
        for v in b["vars"]:
            if "file" not in v or not v.get("domain") or v["file"] not in out:
                continue
            df, col, dom = out[v["file"]], v["col"], v["domain"]
            s = df[col].astype(float)
            na = set(na_sets.get(v.get("na"), [])) if v.get("na") else set()
            obs = s.notna() & ~s.isin(na)
            if "categories" in dom:
                bad = obs & ~s.isin([float(c) for c in dom["categories"]])
            else:
                lo, hi = dom["range"]
                bad = obs & ((s < lo) | (s > hi))
            if bad.any():
                rows.append({"block": bname, "variable": v["name"], "file": v["file"], "column": col,
                             "n_masked": int(bad.sum()), "values": sorted(s[bad].unique().tolist())[:10],
                             "domain": str(dom)})
                df.loc[bad, col] = float("nan")
    return out, rows


# ------------------------------------------------------------------ minute arrays for 2011-12
def week_arrays_2011(cache: Path | None = None, log=print) -> dict:
    """Minute arrays (same schema as the 2013-14 cache) for 2011-12 SEQNs, built by the frozen
    `actigraphy.build_week_arrays` with its cycle filter temporarily lowered to the first 2011-12 SEQN.

    The combined 2011-14 arrays are built once in memory; the 2011-12 rows are cached at `cache`. The 2013-14 rows are
    returned under key "_check_1314_full" ONLY when the arrays are freshly built (gate V0 compares them byte-for-byte with
    the frozen `data_proc/mims_2013.npz`)."""
    import numpy as np
    from .data import actigraphy as act
    from .paths import DATA_PROC
    from .provenance import atomic_save_npz
    cache = Path(cache or (DATA_PROC / "temporal_2011" / "mims_2011.npz"))
    if cache.exists():
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    tmp = cache.parent / "_combined_2011_2014.npz"
    cache.parent.mkdir(parents=True, exist_ok=True)
    old = act.FIRST_SEQN_1314
    try:
        act.FIRST_SEQN_1314 = SEQN_2011[0]
        wk = act.build_week_arrays(cache=tmp, force=True, log=log)
    finally:
        act.FIRST_SEQN_1314 = old
    seqn = np.asarray(wk["seqn"])
    g = (seqn >= SEQN_2011[0]) & (seqn <= SEQN_2011[1])
    h = seqn >= old
    lv = act.legacy_valid_mask(wk)
    extra_mask = lv & ~np.isfinite(wk["x"])          # positions whose raw values are stored in legacy_extra (row-major)
    per_row = extra_mask.sum(axis=1)
    if per_row.sum() != len(wk["legacy_extra"]):
        raise ValueError("legacy_extra length does not match the legacy-only minute count")
    offsets = np.concatenate([[0], np.cumsum(per_row)])

    def subset(m):
        out = {k: wk[k][m] for k in ("seqn", "x", "wear", "qc", "dow")}
        out["legacy_valid"] = np.packbits(lv[m], axis=1)
        idx = np.flatnonzero(m)
        out["legacy_extra"] = (np.concatenate([wk["legacy_extra"][offsets[i]:offsets[i + 1]] for i in idx])
                               if len(idx) else np.zeros(0, np.float32)).astype(np.float32)
        out["schema"], out["source_sha256"] = wk["schema"], wk["source_sha256"]
        return out

    out_g = subset(g)
    atomic_save_npz(cache, **out_g)
    out_g["_check_1314_full"] = subset(h)
    tmp.unlink(missing_ok=True)
    return out_g


# ------------------------------------------------------------------ dataset assembly (mirrors dataset.build_dataset)
def assemble(files: dict[str, pd.DataFrame], wk: dict, feat_cfg: dict, cfg: dict, *, log=print):
    """Build a `Dataset` from an H-keyed file dict and minute arrays, following `dataset.build_dataset` step by step
    (no caching). Gate V0 checks this reproduces the frozen 2013-14 dataset exactly. Returns (Dataset, flow, align)."""
    import numpy as np
    from .data import actigraphy as act
    from .data.dataset import Dataset, cohort_flow
    from .data.features import (availability_reasons, block_availability, build_survey, build_tabular,
                                eligibility_violations)
    from .data.labels import build_labels
    cohort_cfg = cfg.get("cohort", {})
    tab_all, blocks = build_tabular(files, feat_cfg, index=pd.Index(files["DEMO_H"]["SEQN"].astype(int).unique(), name="SEQN"))
    kinds, tiers = tab_all.attrs["kinds"], tab_all.attrs["tiers"]
    sources = dict(tab_all.attrs.get("sources") or {})
    labels_all = build_labels(files, index=tab_all.index)
    rules = act.cohort_rule_table(wk, cohort_cfg.get("min_valid_minutes", 600), cohort_cfg.get("min_valid_days", 4))
    include = cohort_cfg.get("include_rules", list(act.RULES))
    passes_any = rules[[f"pass_{r}" for r in include]].any(axis=1)
    in_demo = rules.index.isin(tab_all.index)
    keep_mask = (passes_any & in_demo).to_numpy()
    seqn = rules.index.to_numpy()[keep_mask]
    xs, ws, qs = wk["x"][keep_mask], wk["wear"][keep_mask], wk["qc"][keep_mask]
    tab = tab_all.loc[seqn]
    labels = labels_all.loc[seqn]
    feats = act.handcrafted_features(xs, ws, seqn, qs)
    feats.index = pd.Index(seqn, name="SEQN")
    survey_full = build_survey(files, feat_cfg, tab_all.index)
    survey = survey_full.loc[seqn]
    reasons = availability_reasons(tab, blocks, feat_cfg, files) if blocks else pd.DataFrame(index=tab.index)
    cohort = rules.loc[seqn]
    elig = eligibility_violations(tab_all, feat_cfg) if feat_cfg.get("blocks") else {}
    if any(elig.values()):
        raise ValueError(f"eligibility violations: { {k: v for k, v in elig.items() if v} }")
    align = alignment_check_d17(wk, files["PAXDAY_H"]) if "PAXDAY_H" in files else {"skipped": "PAXDAY_H not loaded"}
    if "skipped" not in align and not align["d17_pass"]:
        raise ValueError(f"minute/day alignment check failed (D17 rule): {align}")
    flow = cohort_flow(cfg, tab_all, labels_all, rules)
    rule = cohort_cfg.get("rule", "primary_qc")
    ds = Dataset(tab, labels, xs, ws, feats, blocks, kinds, tiers, block_availability(tab, blocks),
                 cohort[f"valid_days_{rule}"].to_numpy() if len(cohort) else None,
                 survey, reasons, qs, cohort, sources, rule)
    ds.provenance = {"assembled_by": "pat_mm.temporal.assemble", "n_rows": int(len(ds)), "alignment_check": align}
    return ds, flow, align


D17_MAX_UNEXPLAINED_RATE = 0.001


def unexplained_days(arrays: dict, paxday: pd.DataFrame) -> list[dict]:
    """Every participant-day the frozen `act.verify_alignment` rule calls "unexplained" (all participants), with
    the D17 mechanism flag: CDC-flagged minutes that the PhysioNet copy does not flag, landing in non-wear
    (every state diff >= 0, non-wear diff > 0, total excess <= CDC flag count PAXQFD). Same classification
    arithmetic as the frozen function; the caller cross-checks the count against it."""
    import numpy as np
    from .data import actigraphy as act
    pdd = paxday.assign(SEQN=paxday["SEQN"].astype(int), PAXDAYD=paxday["PAXDAYD"].astype(int)).set_index(["SEQN", "PAXDAYD"])
    out = []
    for i, s in enumerate(arrays["seqn"]):
        wd = arrays["wear"][i].reshape(7, act.MIN_PER_DAY)
        qd = arrays["qc"][i].reshape(7, act.MIN_PER_DAY)
        for j, d in enumerate(act.DAYS):
            key = (int(s), d)
            if key not in pdd.index:
                continue
            r = pdd.loc[key]
            ours = np.array([((wd[j] == c) & (qd[j] != 1)).sum() for c in (1, 2, 3, 4)], float)
            cdc = np.array([r["PAXWWMD"], r["PAXSWMD"], r["PAXNWMD"], r["PAXUMD"]], float)
            diff = ours - cdc
            unreported = float(r["PAXTMD"]) - float(r["PAXVMD"]) - float((qd[j] == 1).sum())
            if np.allclose(diff, 0) or ((diff >= 0).all() and diff[2] == 0 and np.isclose(diff.sum(), unreported)):
                continue
            mech = bool((diff >= 0).all() and diff[2] > 0 and diff.sum() <= float(r["PAXQFD"]))
            out.append({"seqn": key[0], "day": d, "diff_wake": diff[0], "diff_sleep": diff[1], "diff_nonwear": diff[2],
                        "diff_unknown": diff[3], "paxqfd": float(r["PAXQFD"]), "d17_mechanism": mech})
    return out


def alignment_check_d17(arrays: dict, paxday: pd.DataFrame) -> dict:
    """Deviation D17 (docs/SPEC_DEVIATIONS.md). The frozen check samples 300 participants and stops on any
    unexplained day; a full check finds ~0.01% such days in BOTH cycles, all non-wear under-flagging. Here the
    frozen function runs on ALL participants; every criterion stays strict except unexplained days, which pass
    only if rate <= 0.1% of checked days AND every one shows the D17 mechanism. Applied identically to any cycle."""
    from .data import actigraphy as act
    full = act.verify_alignment(arrays, paxday, n_sample=len(arrays["seqn"]))
    days = unexplained_days(arrays, paxday)
    n_checked = full["days_exact"] + full["days_reconciled_unreported_flags"] + full["days_unexplained"]
    rate = full["days_unexplained"] / max(n_checked, 1)
    strict_ok = not (full["days_not_starting_midnight"] or full["days_missing_in_paxday"] or
                     full["days_exact"] < 0.5 * 7 * full["participants_sampled"])
    res = {k: v for k, v in full.items() if k != "examples"}
    res.update({"scope": "all participants", "days_checked": int(n_checked), "unexplained_rate": rate,
                "unexplained_count_crosscheck_ok": len(days) == full["days_unexplained"],
                "all_unexplained_d17_mechanism": all(d["d17_mechanism"] for d in days),
                "max_rate": D17_MAX_UNEXPLAINED_RATE, "unexplained_days": days})
    res["d17_pass"] = bool(strict_ok and res["unexplained_count_crosscheck_ok"] and rate <= D17_MAX_UNEXPLAINED_RATE
                           and res["all_unexplained_d17_mechanism"])
    return res


def restrict_features(feat_cfg: dict, blocks: list[str]) -> dict:
    """Feature config restricted to `blocks` (survey section kept; weights of absent files become NaN)."""
    import copy
    fc = copy.deepcopy(feat_cfg)
    missing = [b for b in blocks if b not in fc["blocks"]]
    if missing:
        raise ValueError(f"unknown blocks {missing}")
    fc["blocks"] = {k: v for k, v in fc["blocks"].items() if k in blocks}
    return fc


def required_h_files(feat_cfg: dict) -> list[str]:
    from .data.download import required_nhanes_files
    return sorted(set(required_nhanes_files(feat_cfg)) | set(feat_cfg.get("files_extra", [])))


def combine(dev, val, *, mask_val_labels: bool = True):
    """Concatenate development and validation datasets (development rows first, in their original order).

    With `mask_val_labels`, every ascertained validation label is replaced by 0 (NaN kept), so no fitting step can use
    validation outcomes (gate V2). Returns (combined Dataset, true validation labels)."""
    import numpy as np
    from .data.dataset import Dataset
    if set(dev.blocks) != set(val.blocks) or any(dev.blocks[b] != val.blocks[b] for b in dev.blocks):
        raise ValueError("development and validation blocks differ")
    if len(np.intersect1d(dev.seqn, val.seqn)):
        raise ValueError("SEQN overlap between development and validation")
    if list(dev.act_feats.columns) != list(val.act_feats.columns) or list(dev.tab.columns) != list(val.tab.columns):
        raise ValueError("column mismatch between development and validation")
    true_val = val.labels.copy()
    vlab = val.labels.copy()
    if mask_val_labels:
        vlab = vlab.where(vlab.isna(), 0.0)
    cat = lambda a, b: pd.concat([a, b]) if isinstance(a, pd.DataFrame) else np.concatenate([a, b])
    ds = Dataset(cat(dev.tab, val.tab), cat(dev.labels, vlab), cat(dev.act_x, val.act_x), cat(dev.act_wear, val.act_wear),
                 cat(dev.act_feats, val.act_feats), dev.blocks, dev.kinds, dev.tiers, cat(dev.avail, val.avail),
                 cat(dev.n_valid_days, val.n_valid_days), cat(dev.survey, val.survey),
                 cat(dev.availability_reasons, val.availability_reasons), cat(dev.act_qc, val.act_qc),
                 cat(dev.cohort, val.cohort), dev.sources, dev.cohort_rule,
                 {"combined": True, "n_dev": len(dev), "n_val": len(val), "val_labels_masked": mask_val_labels})
    return ds, true_val


def load_files_as_h(h_names: list[str], root: Path = NHANES_2011_RAW) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Load 2011-12 files keyed by their H names. Returns (files, missing{H name: reason})."""
    files, missing = {}, {}
    for h in sorted(set(h_names)):
        g = g_name(h)
        p = None if g is None else root / f"{g}.xpt"
        if p is None or not p.exists():
            missing[h] = "no 2011-12 file"
            continue
        files[h] = read_xpt(g, root)
    return files, missing


# ------------------------------------------------------------------ persistence of assembled datasets
TABLES = ("tab", "labels", "act_feats", "survey", "availability_reasons", "cohort", "avail")


def save_dataset(ds, dest: Path, *, labels: pd.DataFrame | None = None) -> dict:
    """Persist the tables of an assembled Dataset (minute arrays are NOT copied: they are re-read from the minute
    caches by SEQN). `labels` overrides ds.labels (used to store masked validation labels). Returns sha256 per file."""
    import json
    from . import provenance as pv
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    sums = {}
    for name in TABLES:
        df = labels if (name == "labels" and labels is not None) else getattr(ds, name)
        df = df.copy()
        if name == "availability_reasons":
            df = df.astype(str)
        df.attrs = {}
        sums[f"{name}.parquet"] = pv.sha256_file(pv.atomic_write_parquet(dest / f"{name}.parquet", df))
    meta = {"blocks": ds.blocks, "kinds": ds.kinds, "tiers": ds.tiers, "sources": ds.sources,
            "cohort_rule": ds.cohort_rule, "n": len(ds), "ids_digest": pv.ids_digest(ds.seqn)}
    sums["meta.json"] = pv.sha256_file(pv.atomic_write_json(dest / "meta.json", meta))
    pv.atomic_write_json(dest / "manifest.json", sums)
    return sums


def load_dataset(src: Path, wk: dict):
    """Inverse of `save_dataset`: verifies checksums, re-attaches minute arrays from `wk` by SEQN."""
    import numpy as np
    from . import provenance as pv
    from .data.dataset import Dataset
    src = Path(src)
    man = pv.read_json(src / "manifest.json")
    for f, h in man.items():
        if pv.sha256_file(src / f) != h:
            raise ValueError(f"{src / f}: checksum mismatch")
    meta = pv.read_json(src / "meta.json")
    t = {n: pd.read_parquet(src / f"{n}.parquet") for n in TABLES}
    idx = t["tab"].index
    for n in TABLES:
        if not t[n].index.equals(idx):
            raise ValueError(f"{n} not aligned")
    order = pd.Index(wk["seqn"]).get_indexer(idx)
    if (order < 0).any():
        raise ValueError("participants missing from minute arrays")
    t["tab"].attrs["kinds"], t["tab"].attrs["tiers"] = meta["kinds"], meta["tiers"]
    rule = meta["cohort_rule"]
    ds = Dataset(t["tab"], t["labels"], wk["x"][order], wk["wear"][order], t["act_feats"], meta["blocks"],
                 meta["kinds"], meta["tiers"], t["avail"], t["cohort"][f"valid_days_{rule}"].to_numpy(), t["survey"],
                 t["availability_reasons"], wk["qc"][order], t["cohort"], meta["sources"], rule,
                 {"loaded_from": str(src), "ids_digest": meta["ids_digest"]})
    if pv.ids_digest(ds.seqn) != meta["ids_digest"]:
        raise ValueError("ids digest mismatch")
    return ds
