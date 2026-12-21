"""Assemble the analysis dataset and per-task views (WP1/WP2).

Persistence (`data_proc/dataset/`): every component is written atomically, then `manifest.json` LAST with the SHA256
of each component and the cache key. A reload verifies every checksum, unique aligned ids and the minute-array join
before returning; any mismatch rebuilds (or raises when `cache=False` is impossible to honour).

Cache key = digest(features config, cohort config, task config, schema versions, data-code digest, raw file digests,
minute-array digest). `cache` controls persistence; `force_rebuild` bypasses reads; `rebuild_actigraphy` also rebuilds
the minute arrays from the PhysioNet files.

Rows: complete-week participants present in DEMO_H that pass AT LEAST ONE configured minute-validity rule, so the
legacy and wake-only cohorts remain available as sensitivities; each TaskView selects its rule (primary by default).
"""
from __future__ import annotations

import os

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .. import provenance as pv
from ..config import load_config, load_features
from ..paths import DATA_PROC, NHANES_RAW, ROOT
from . import actigraphy as act
from .download import required_nhanes_files
from .features import (availability_reasons as _availability_reasons, block_availability, build_survey, build_tabular,
                       eligibility_violations)
from .labels import build_labels
from .nhanes_io import load_files

ACT_SOURCES = ["PAXMIN_PHYSIONET"]


@dataclass
class Dataset:
    tab: pd.DataFrame            # index SEQN, all dictionary variables (predictors only; never weights/design)
    labels: pd.DataFrame         # index SEQN
    act_x: np.ndarray            # (n, 10080) float32 MIMS on known-wear minutes, NaN otherwise
    act_wear: np.ndarray         # (n, 10080) uint8 PAXPREDM codes (0 = no record)
    act_feats: pd.DataFrame      # hand-crafted actigraphy features + coverage metadata
    blocks: dict[str, list[str]]
    kinds: dict[str, str]
    tiers: dict[str, str]
    avail: pd.DataFrame          # bool per block: any observed value
    n_valid_days: np.ndarray = field(default=None)
    survey: pd.DataFrame = field(default=None)               # index SEQN; design + weights, never predictors
    availability_reasons: pd.DataFrame = field(default=None) # index SEQN; per-block reason codes (audit / controls)
    act_qc: np.ndarray = field(default=None)                 # (n, 10080) uint8 0 clean / 1 flagged / 255 unavailable
    cohort: pd.DataFrame = field(default=None)               # index SEQN; valid days + pass flags per wear rule
    sources: dict = field(default=None)                      # variable -> NHANES source files
    cohort_rule: str = "primary_qc"
    provenance: dict = field(default=None)
    legacy_x: np.ndarray = field(default=None)               # optional reconstructed legacy minute array

    @property
    def seqn(self) -> np.ndarray:
        return self.tab.index.to_numpy()

    def __len__(self) -> int:
        return len(self.tab)

    def take(self, idx: np.ndarray) -> "Dataset":
        idx = np.asarray(idx)
        opt = lambda a: None if a is None else (a.iloc[idx] if isinstance(a, pd.DataFrame) else a[idx])
        return Dataset(self.tab.iloc[idx], self.labels.iloc[idx], self.act_x[idx], self.act_wear[idx],
                       self.act_feats.iloc[idx], self.blocks, self.kinds, self.tiers, self.avail.iloc[idx],
                       opt(self.n_valid_days), opt(self.survey), opt(self.availability_reasons), opt(self.act_qc),
                       opt(self.cohort), self.sources, self.cohort_rule,
                       {**(self.provenance or {}), "subset_ids_digest": pv.ids_digest(self.seqn[idx])}, opt(self.legacy_x))

    def subsample(self, n: int, seed: int = 0) -> "Dataset":
        """Random subset of participants (smoke tests); recorded in provenance."""
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(self), size=min(n, len(self)), replace=False))
        return self.take(idx)

    def content_digest(self) -> str:
        """Digest of everything a model can see or be evaluated on (ids, tables, minute arrays)."""
        parts = [pv.frame_digest(self.tab), pv.frame_digest(self.labels), pv.frame_digest(self.act_feats),
                 pv.sha256_array(self.act_x), pv.sha256_array(self.act_wear),
                 "" if self.act_qc is None else pv.sha256_array(self.act_qc),
                 "" if self.cohort is None else pv.frame_digest(self.cohort.astype(float)), self.cohort_rule]
        return pv.digest(parts)

    def act_row_digests(self) -> np.ndarray:
        """Per-participant digest of minute data (x, wear, qc[, legacy x]) for content-keyed caches.

        Recomputed on every call (never memoized here: a copied-then-mutated Dataset must not inherit stale digests);
        callers such as arms.Context cache the result for an immutable dataset."""
        out = []
        for i in range(len(self)):
            h = hashlib.sha256(np.ascontiguousarray(self.act_x[i]).tobytes())
            h.update(np.ascontiguousarray(self.act_wear[i]).tobytes())
            if self.act_qc is not None:
                h.update(np.ascontiguousarray(self.act_qc[i]).tobytes())
            if self.legacy_x is not None:
                h.update(np.ascontiguousarray(self.legacy_x[i]).tobytes())
            out.append(h.hexdigest())
        return np.array(out)


# ------------------------------------------------------------------ build / cache
COMPONENTS = ("tab", "labels", "act_feats", "survey", "availability_reasons", "cohort", "dictionary",
              "survey_design_full")


def _data_code_digest() -> str:
    files = sorted((ROOT / "pat_mm" / "data").glob("*.py")) + [ROOT / "pat_mm" / "provenance.py"]
    return pv.digest({p.name: pv.sha256_file(p) for p in files if p.exists()})


def _raw_digests(names: list[str]) -> dict:
    out = {}
    for n in sorted(set(names)):
        p = NHANES_RAW / f"{n}.xpt"
        out[n] = pv.sha256_file(p) if p.exists() else None
    return out


def _cache_key(feat_cfg: dict, cfg: dict, raw: dict, minute_digest: str) -> str:
    return pv.digest({"features": feat_cfg, "cohort": cfg.get("cohort"), "tasks": cfg.get("tasks"),
                      "schemas": pv.SCHEMA_VERSIONS, "data_code": _data_code_digest(), "raw": raw,
                      "minutes": minute_digest})[:16]


def _week_arrays(rebuild: bool, log) -> dict:
    wk = act.build_week_arrays(force=True, log=log) if rebuild else act.build_week_arrays()
    if "qc" not in wk:
        raise ValueError("minute arrays lack QC flags; rebuild with --rebuild-actigraphy after --only-qc download")
    if "legacy_valid" not in wk:   # derive (exact only for arrays without unknown-wear masking)
        lv = np.isfinite(wk["x"]) & (np.nan_to_num(wk["x"], nan=-1) >= 0) & (wk["wear"] != 3)
        wk["legacy_valid"] = np.packbits(lv, axis=1)
        wk["legacy_extra"] = np.zeros(0, np.float32)
    seqn = np.asarray(wk["seqn"])
    if len(np.unique(seqn)) != len(seqn):
        raise ValueError("duplicate SEQN in minute arrays")
    return wk


def _minute_digest(wk: dict) -> str:
    return pv.digest({k: pv.sha256_array(np.asarray(wk[k])) for k in ("seqn", "x", "wear", "qc", "legacy_valid")})


def build_dataset(cfg: dict | None = None, *, cache: bool = True, force_rebuild: bool = False,
                  rebuild_actigraphy: bool = False, log=print) -> Dataset:
    cfg = cfg or load_config()
    feat_cfg = load_features()
    cohort_cfg = cfg.get("cohort", {})
    cdir = DATA_PROC / "dataset"
    wk = _week_arrays(rebuild_actigraphy, log)
    names = sorted(set(required_nhanes_files(feat_cfg)) | set(feat_cfg.get("files_extra", [])))
    raw = _raw_digests(names)
    key = _cache_key(feat_cfg, cfg, raw, _minute_digest(wk))
    man_p = cdir / "manifest.json"
    if cache and not force_rebuild and man_p.exists():
        try:
            ds = _load_cached(cdir, key, wk, cfg)
            if ds is not None:
                return ds
            log("dataset cache key changed: rebuilding")
        except ValueError as e:
            log(f"dataset cache failed verification ({e}): rebuilding")
    log("building dataset (reading NHANES files)...")
    files = load_files(names)
    tab_all, blocks = build_tabular(files, feat_cfg, index=pd.Index(files["DEMO_H"]["SEQN"].astype(int).unique(), name="SEQN"))
    kinds, tiers = tab_all.attrs["kinds"], tab_all.attrs["tiers"]
    sources = dict(tab_all.attrs.get("sources") or {})
    dictionary = tab_all.attrs.get("dictionary", pd.DataFrame())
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
    reasons = _availability_reasons(tab, blocks, feat_cfg, files) if blocks else pd.DataFrame(index=tab.index)
    cohort = rules.loc[seqn]
    elig = eligibility_violations(tab_all, feat_cfg) if feat_cfg.get("blocks") else {}
    if any(elig.values()):
        raise ValueError(f"eligibility violations: { {k: v for k, v in elig.items() if v} }")
    align = act.verify_alignment(wk, files["PAXDAY_H"]) if "PAXDAY_H" in files else {"skipped": "PAXDAY_H not loaded"}
    if "skipped" not in align and (align["days_unexplained"] or align["days_not_starting_midnight"] or
                                   align["days_missing_in_paxday"] or align["days_exact"] < 0.5 * 7 * align["participants_sampled"]):
        raise ValueError(f"minute/day alignment check failed: {align}")
    flow = cohort_flow(cfg, tab_all, labels_all, rules)
    ds = Dataset(tab, labels, xs, ws, feats, blocks, kinds, tiers, block_availability(tab, blocks),
                 cohort[f"valid_days_{cohort_cfg.get('rule', 'primary_qc')}"].to_numpy() if len(cohort) else None,
                 survey, reasons, qs, cohort, sources, cohort_cfg.get("rule", "primary_qc"))
    prov = {"key": key, "schemas": pv.SCHEMA_VERSIONS, "raw_sha256": raw, "minute_digest": _minute_digest(wk),
            "minute_schema": str(wk.get("schema", "")), "minute_source_sha256": [str(s) for s in wk.get("source_sha256", [])],
            "label_class_map": {"version": labels_all.attrs.get("class_map_version"),
                                "digest": labels_all.attrs.get("class_map_digest")},
            "alignment_check": align, "eligibility_violations": elig, "n_rows": int(len(ds)),
            "act_feature_version": act.ACT_FEATURE_VERSION, "cohort_rules": include}
    ds.provenance = prov
    if cache:
        _persist(cdir, ds, dictionary, survey_full, flow, prov)
    return ds


def _archive_previous_build(cdir: Path, new_key: str | None) -> Path | None:
    """Before a rebuild overwrites the persisted dataset, copy the previous build (all components + manifest) to
    `<cdir>_history/<old key>/` unless that key is already archived. History is never overwritten."""
    import shutil
    man = cdir / "manifest.json"
    if not man.exists():
        return None
    try:
        old_key = pv.read_json(man).get("key")
    except Exception:
        old_key = None
    if not old_key or old_key == new_key:
        return None
    dest = cdir.parent / f"{cdir.name}_history" / str(old_key)
    if dest.exists():
        return dest
    tmp = dest.with_name(dest.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(cdir, tmp)
    os.replace(tmp, dest)
    return dest


def _persist(cdir: Path, ds: Dataset, dictionary: pd.DataFrame, survey_full: pd.DataFrame, flow: pd.DataFrame,
             prov: dict) -> None:
    _archive_previous_build(cdir, prov.get("key"))
    cdir.mkdir(parents=True, exist_ok=True)
    comp = {"tab": ds.tab, "labels": ds.labels, "act_feats": ds.act_feats, "survey": ds.survey,
            "availability_reasons": ds.availability_reasons.astype(str), "cohort": ds.cohort,
            "dictionary": dictionary.astype(str) if len(dictionary) else pd.DataFrame({"variable": []}),
            "survey_design_full": survey_full}
    sums = {}
    for name, df in comp.items():
        df = df.copy()
        df.attrs = {}          # metadata lives in meta.json / dictionary.parquet, not in parquet attrs
        p = pv.atomic_write_parquet(cdir / f"{name}.parquet", df)
        sums[f"{name}.parquet"] = pv.sha256_file(p)
    p = pv.atomic_write_text(cdir / "cohort_flow.csv", flow.to_csv(index=False))
    sums["cohort_flow.csv"] = pv.sha256_file(p)
    meta = {"blocks": ds.blocks, "kinds": ds.kinds, "tiers": ds.tiers, "sources": ds.sources, "cohort_rule": ds.cohort_rule}
    p = pv.atomic_write_json(cdir / "meta.json", meta)
    sums["meta.json"] = pv.sha256_file(p)
    pv.atomic_write_json(cdir / "manifest.json", {**prov, "components_sha256": sums,
                                                   "ids_digest": pv.ids_digest(ds.seqn), "content_digest": ds.content_digest()})


def _load_cached(cdir: Path, key: str, wk: dict, cfg: dict) -> Dataset | None:
    man = pv.read_json(cdir / "manifest.json")
    if man.get("key") != key:
        return None
    for name, h in man["components_sha256"].items():
        p = cdir / name
        if not p.exists() or pv.sha256_file(p) != h:
            raise ValueError(f"component {name} checksum mismatch")
    meta = pv.read_json(cdir / "meta.json")
    tab = pd.read_parquet(cdir / "tab.parquet")
    labels = pd.read_parquet(cdir / "labels.parquet")
    feats = pd.read_parquet(cdir / "act_feats.parquet")
    survey = pd.read_parquet(cdir / "survey.parquet")
    reasons = pd.read_parquet(cdir / "availability_reasons.parquet")
    cohort = pd.read_parquet(cdir / "cohort.parquet")
    for name, df in (("labels", labels), ("act_feats", feats), ("survey", survey), ("reasons", reasons), ("cohort", cohort)):
        if not df.index.equals(tab.index):
            raise ValueError(f"{name} index not aligned with tab")
    if not tab.index.is_unique:
        raise ValueError("duplicate SEQN in cached tab")
    order = pd.Index(wk["seqn"]).get_indexer(tab.index)
    if (order < 0).any():
        raise ValueError("cached participants absent from minute arrays")
    tab.attrs["kinds"], tab.attrs["tiers"] = meta["kinds"], meta["tiers"]
    rule = meta.get("cohort_rule", "primary_qc")
    ds = Dataset(tab, labels, wk["x"][order], wk["wear"][order], feats, meta["blocks"], meta["kinds"], meta["tiers"],
                 block_availability(tab, meta["blocks"]), cohort[f"valid_days_{rule}"].to_numpy(), survey,
                 reasons, wk["qc"][order], cohort, meta.get("sources"), rule, man)
    if ds.content_digest() != man.get("content_digest"):
        raise ValueError("reloaded content digest differs from manifest")
    return ds


def load_legacy_x(ds: Dataset, wk: dict | None = None) -> np.ndarray:
    """Attach the reconstructed legacy minute array (unknown wear retained) for legacy-input sensitivities."""
    wk = wk or act.build_week_arrays()
    order = pd.Index(wk["seqn"]).get_indexer(ds.tab.index)
    ds.legacy_x = act.legacy_x(wk, order)
    return ds.legacy_x


def cohort_flow(cfg: dict, tab_all: pd.DataFrame, labels_all: pd.DataFrame, rules: pd.DataFrame) -> pd.DataFrame:
    """Per task and wear rule: counts at each sequential step from the raw DEMO file to the analysed cohort."""
    rows = []
    in_demo = rules.index.isin(tab_all.index)
    for tname, t in (cfg.get("tasks") or {}).items():
        lab = labels_all[t["label"]]
        for rule in sorted({cfg.get("cohort", {}).get("rule", "primary_qc"), *act.RULES}):
            if f"pass_{rule}" not in rules:
                continue
            ids = rules.index[in_demo]
            steps = [("raw_demo", len(tab_all)), ("complete_week_arrays_in_demo", len(ids))]
            if rule in ("primary_qc", "wake_qc"):
                qc_ok = rules.loc[ids, "qc_unavailable_minutes"] < 10080
                ids = ids[qc_ok.to_numpy()]
                steps.append(("qc_flags_available", len(ids)))
            ids = ids[rules.loc[ids, f"pass_{rule}"].to_numpy()]
            steps.append((f"wear_rule_{rule}", len(ids)))
            age = tab_all.loc[ids, "age"]
            ids = ids[(age >= t.get("min_age", 18)).to_numpy() & (age <= t.get("max_age", 200)).to_numpy()]
            steps.append(("age_bounds", len(ids)))
            ids = ids[lab.reindex(ids).notna().to_numpy()]
            steps.append(("label_ascertained", len(ids)))
            events = int(lab.reindex(ids).sum())
            for k, (step, n) in enumerate(steps):
                rows.append({"task": tname, "rule": rule, "step_order": k, "step": step, "n": n,
                             "events": events if step == "label_ascertained" else None})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ task views and leakage guards
class TaskView:
    """Rows eligible for one task (wear rule + age gate + ascertained label), feature accessors and leakage guards."""

    OVERLAP_TIERS = ("overlap", "flagged", "sensitivity")

    def __init__(self, ds: Dataset, name: str, task_cfg: dict):
        self.ds, self.name, self.cfg = ds, name, task_cfg
        label = ds.labels[task_cfg["label"]]
        age = ds.tab["age"]
        ok = label.notna() & (age >= task_cfg.get("min_age", 18)) & (age <= task_cfg.get("max_age", 200))
        self.rule = task_cfg.get("cohort_rule", ds.cohort_rule)
        if ds.cohort is not None and f"pass_{self.rule}" in ds.cohort:
            ok &= ds.cohort[f"pass_{self.rule}"].astype(bool)
        self.rows = np.flatnonzero(ok.to_numpy())
        self.y = label.to_numpy()[self.rows].astype(int)
        self.seqn = ds.seqn[self.rows]
        self.forbidden = set(task_cfg.get("forbidden_blocks", []))
        self.forbidden_sources = set(task_cfg.get("forbidden_sources", []))
        self.overlap = set(task_cfg.get("overlap_blocks", []))

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def prevalence(self) -> float:
        return float(self.y.mean())

    def allows(self, blocks: list[str]) -> bool:
        return not (set(blocks) & self.forbidden)

    def violations(self, blocks: list[str], overlap_flag: bool = False) -> list[str]:
        """All reasons an arm's blocks cannot be used for this task (empty = allowed)."""
        out = []
        bad = set(blocks) & self.forbidden
        if bad:
            out.append(f"forbidden blocks {sorted(bad)}")
        src = self.ds.sources or {}
        for c in self.columns([b for b in blocks if b in self.ds.blocks]):
            hit = set(src.get(c, [])) & self.forbidden_sources
            if hit:
                out.append(f"variable {c} uses forbidden source {sorted(hit)}")
        for b in blocks:
            tier = self.ds.tiers.get(b, "")
            if b in self.overlap and not overlap_flag:
                out.append(f"overlap block {b} requires an explicitly flagged overlap arm")
            elif tier in self.OVERLAP_TIERS and b not in self.overlap and b not in self.forbidden:
                out.append(f"block {b} (tier {tier}) is not a declared overlap sensitivity for task {self.name}")
        return out

    def check(self, blocks: list[str], overlap_flag: bool = False, arm_name: str = "?") -> None:
        v = self.violations(blocks, overlap_flag)
        if v:
            raise ValueError(f"arm {arm_name} not allowed for task {self.name}: " + "; ".join(v))

    def columns(self, blocks: list[str]) -> list[str]:
        cols: list[str] = []
        for b in blocks:
            cols += self.ds.blocks[b]
        return cols

    def tab_matrix(self, cols: list[str]) -> np.ndarray:
        return self.ds.tab[cols].to_numpy(dtype=float)[self.rows]

    def act_feature_columns(self, feature_set: str = "primary") -> list[str]:
        """Predictor columns of a named actigraphy feature set (`act.ACT_FEATURE_SETS`). A non-primary set must be
        fully present (a dataset built before the set existed raises instead of silently using other columns)."""
        if feature_set not in act.ACT_FEATURE_SETS:
            raise ValueError(f"unknown actigraphy feature set {feature_set!r}")
        want = act.ACT_FEATURE_SETS[feature_set]
        cols = [c for c in want if c in self.ds.act_feats]
        if feature_set != "primary" and len(cols) != len(want):
            raise ValueError(f"dataset lacks columns of feature set {feature_set!r}: rebuild the dataset")
        return cols or list(self.ds.act_feats.columns)

    def act_feature_matrix(self, feature_set: str = "primary") -> tuple[np.ndarray, list[str]]:
        cols = self.act_feature_columns(feature_set)
        return self.ds.act_feats[cols].to_numpy(dtype=float)[self.rows], cols

    def raw_act(self) -> np.ndarray:
        return self.ds.act_x[self.rows]

    def summary(self) -> dict:
        return {"task": self.name, "n": len(self), "positives": int(self.y.sum()), "prevalence": round(self.prevalence, 4),
                "min_age": self.cfg.get("min_age", 18), "cohort_rule": self.rule}
