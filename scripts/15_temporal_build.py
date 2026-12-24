"""TV1 step 1: build the harmonised development (2013-14) and validation (2011-12) datasets, gate V0.

Plan: docs/TEMPORAL_VALIDATION_PLAN_2011_2026-12-21.md. Outputs: outputs/temporal_2011_v1/{data,audit}/.
Validation labels are written ONLY to data/LOCKED_val_labels_true.parquet (hashed); the validation dataset stores
labels masked to 0 wherever ascertained. Nothing here prints or summarises 2011-12 outcomes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pat_mm import provenance as pv, temporal as T                       # noqa: E402
from pat_mm.config import load_config, load_features                     # noqa: E402
from pat_mm.data import actigraphy as act                                # noqa: E402
from pat_mm.data.dataset import build_dataset                            # noqa: E402
from pat_mm.data.nhanes_io import load_files                             # noqa: E402
from pat_mm.paths import DATA_PROC, OUTPUTS                              # noqa: E402

OUT = OUTPUTS / "temporal_2011_v1"
V3 = OUTPUTS / "scientific_main_v3"
BLOCKS = ["demo", "race", "ses", "anthro", "grip", "tobacco", "substance", "medical", "bp", "dxa", "oral",
          "smell_taste", "cognition", "labs_core", "labs_fasting", "metals"]


def log(*a):
    print(*a, flush=True)


def frames_identical(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if not (a.index.equals(b.index) and list(a.columns) == list(b.columns)):
        return False
    try:
        pd.testing.assert_frame_equal(a, b, check_exact=True, check_dtype=False, check_index_type=False,
                                      check_column_type=False, check_frame_type=False, check_names=False)
        return True
    except AssertionError:
        return False


def d17_record(name: str, align: dict):
    """D17 evidence: every unexplained participant-day (outcome-blind; minute/day counts only)."""
    pd.DataFrame(align["unexplained_days"]).to_csv(OUT / "audit" / f"d17_unexplained_days_{name}.csv", index=False)
    summ = {k: v for k, v in align.items() if k != "unexplained_days"}
    pv.atomic_write_json(OUT / "audit" / f"d17_alignment_{name}.json", summ)
    log(f"D17 alignment [{name}]: {align['days_unexplained']}/{align['days_checked']} unexplained "
        f"({align['unexplained_rate']:.4%}), all mechanism={align['all_unexplained_d17_mechanism']}, pass={align['d17_pass']}")


def main():
    (OUT / "audit").mkdir(parents=True, exist_ok=True)
    cfg = load_config(V3 / "config_snapshot.yaml")
    feat = load_features()
    audit = {}

    # ---- minute arrays + V0a (2013-14 rows of the combined build == frozen cache, byte for byte)
    wk_h = act.build_week_arrays()                       # frozen data_proc/mims_2013.npz (read only)
    fresh = not (DATA_PROC / "temporal_2011" / "mims_2011.npz").exists()
    wk_g = T.week_arrays_2011(log=log)
    if fresh:
        chk = wk_g.pop("_check_1314_full")
        v0a = {k: bool(np.array_equal(chk[k], wk_h[k], equal_nan=(k in ("x", "legacy_extra"))))
               for k in ("seqn", "x", "wear", "qc", "dow", "legacy_valid", "legacy_extra")}
        audit["V0a_minute_arrays_1314_identical"] = v0a
        pv.atomic_write_json(OUT / "audit" / "v0a_minute_arrays.json", v0a)
        if not all(v0a.values()):
            raise SystemExit(f"GATE V0a FAILED: {v0a}")
        log("V0a ok: combined-build 2013-14 minute arrays identical to frozen cache")
    else:
        v0a = pv.read_json(OUT / "audit" / "v0a_minute_arrays.json")
        if not all(v0a.values()):
            raise SystemExit("GATE V0a previously failed")
        log("V0a: previously verified (2011-12 minute cache exists)")
    log(f"2011-12 complete-week participants in minute arrays: {len(wk_g['seqn'])}")

    # ---- V0b: assembly code reproduces the frozen 2013-14 dataset (full feature config, no harmonisation)
    frozen = build_dataset(cfg, log=lambda *x: None)
    files_h = load_files(T.required_h_files(feat))
    mine, _, align_v0b = T.assemble(files_h, wk_h, feat, cfg, log=log)
    d17_record("dev_2013_full_features", align_v0b)
    v0b = {n: frames_identical(getattr(mine, n), getattr(frozen, n))
           for n in ("tab", "labels", "act_feats", "cohort", "survey")}
    v0b["seqn"] = bool(np.array_equal(mine.seqn, frozen.seqn))
    v0b["act_x"] = bool(np.array_equal(mine.act_x, frozen.act_x, equal_nan=True))
    v0b["content_digest"] = mine.content_digest() == frozen.content_digest()
    pv.atomic_write_json(OUT / "audit" / "v0b_assembly_reproduction.json", v0b)
    if not all(v0b.values()):
        raise SystemExit(f"GATE V0b FAILED: {v0b}")
    log(f"V0b ok: assembly reproduces frozen dataset ({len(mine)} rows; content digest equal)")
    del mine

    # ---- development (harmonised H1) and validation (H1 + H2) datasets on the restricted blocks
    fc = T.restrict_features(feat, BLOCKS)
    names = T.required_h_files(fc)
    dev_files = T.mask_common_items(load_files(names))
    dev, flow_dev, align_dev = T.assemble(dev_files, wk_h, fc, cfg, log=log)
    d17_record("dev_2013_restricted", align_dev)
    val_files, missing = T.load_files_as_h(names)
    if missing:
        raise SystemExit(f"validation files missing: {missing}")
    val_files = T.mask_common_items(val_files)
    val_files, h2 = T.mask_out_of_domain(val_files, fc)
    pd.DataFrame(h2).to_csv(OUT / "audit" / "h2_out_of_domain_masked.csv", index=False)
    val, flow_val, align_val = T.assemble(val_files, wk_g, fc, cfg, log=log)
    d17_record("val_2011", align_val)
    log(f"development rows {len(dev)}, validation rows {len(val)}; H2 masked: "
        f"{[(r['variable'], r['n_masked']) for r in h2]}")

    # H1 effect on development (predictor-only): how many participants' comorbidity count changed
    h1 = {"comorbidity_count_changed": int((dev.tab["comorbidity_count"].fillna(-1) !=
                                            frozen.tab.loc[dev.seqn, "comorbidity_count"].fillna(-1)).sum()),
          "comorbidity_n_answered_changed": int((dev.tab["comorbidity_n_answered"].fillna(-1) !=
                                                 frozen.tab.loc[dev.seqn, "comorbidity_n_answered"].fillna(-1)).sum()),
          "n_dev": len(dev)}
    other = [c for c in dev.tab.columns if c not in ("comorbidity_count", "comorbidity_n_answered")]
    h1["other_columns_identical"] = frames_identical(dev.tab[other], frozen.tab.loc[dev.seqn, other])
    h1["act_feats_identical"] = frames_identical(dev.act_feats, frozen.act_feats.loc[dev.seqn])
    pv.atomic_write_json(OUT / "audit" / "h1_effect_development.json", h1)
    if not (h1["other_columns_identical"] and h1["act_feats_identical"]):
        raise SystemExit(f"H1 changed more than the comorbidity columns: {h1}")
    log(f"H1: {h1}")

    # ---- persist (validation labels masked; true labels locked + hashed)
    sums_dev = T.save_dataset(dev, OUT / "data" / "dev")
    masked = val.labels.where(val.labels.isna(), 0.0)
    sums_val = T.save_dataset(val, OUT / "data" / "val", labels=masked)
    lock = pv.atomic_write_parquet(OUT / "data" / "LOCKED_val_labels_true.parquet", val.labels)
    flow_dev.to_csv(OUT / "data" / "cohort_flow_dev.csv", index=False)
    lockflow = pv.atomic_write_text(OUT / "data" / "LOCKED_cohort_flow_val.csv", flow_val.to_csv(index=False))
    audit.update({"V0b": v0b, "H1": h1, "H2": h2, "alignment_d17": {n: {k: v for k, v in a.items() if k != "unexplained_days"}
                                    for n, a in (("dev", align_dev), ("val", align_val))},
                  "dev_sha256": sums_dev, "val_sha256": sums_val,
                  "locked_sha256": {"LOCKED_val_labels_true.parquet": pv.sha256_file(lock),
                                    "LOCKED_cohort_flow_val.csv": pv.sha256_file(lockflow)},
                  "plan_sha256": pv.sha256_file(Path(__file__).resolve().parent.parent / "docs" /
                                                "TEMPORAL_VALIDATION_PLAN_2011_2026-12-21.md"),
                  "code_sha256": {p: pv.sha256_file(Path(__file__).resolve().parent.parent / p)
                                  for p in ("pat_mm/temporal.py", "scripts/15_temporal_build.py")}})
    pv.atomic_write_json(OUT / "audit" / "build_provenance.json", audit)
    log("done")


if __name__ == "__main__":
    main()
