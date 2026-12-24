"""Build the self-contained bundle for the TV1 Colab run (notebooks/07_colab_tv1.ipynb).

Carries the exact code, configs, weights, frozen 2013-14 inputs (raw files, minute arrays, cached dataset build),
the v3 inputs TV1 reads (config snapshot, manifest, splits, predictions of the TV1 arms) and the TV1 data built
locally by scripts/15_temporal_build.py (validation labels masked; true labels locked + hashed).

Before zipping it checks that:
- every frozen scientific_main_v3 .py file is unchanged;
- the TV1 plan sha256 equals the frozen value;
- the TV1 data on disk match build_provenance.json.
Every file goes in BUNDLE_MANIFEST.json with its sha256; the zip's own sha256 is written next to it.

    python scripts/18_make_tv1_colab_bundle.py   # -> outputs/colab_bundle/pat_mm_tv1_gpu_bundle.zip (+ .sha256)
"""
from __future__ import annotations

import json
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pat_mm import provenance as pv                                       # noqa: E402
from pat_mm.paths import ROOT                                             # noqa: E402

V3, TV1, GPU = "outputs/scientific_main_v3", "outputs/temporal_2011_v1", "outputs/scientific_gpu_v1_merged"
GPU_ARMS = ["l2_tab__lr", "l4_probe_L__lr", "l4_probe_tab_L__lr"]   # 2013-14 PAT-L predictions (addendum §2)
TASKS = ["depression", "ssri", "benzo", "sleep_disorder", "sleep_abnormal"]
ARMS = ["l0_demo__lr", "l1_ses__lr", "l2_tab__lr", "l2_tab__hgb", "l3_act__lr", "l3_tab_act__lr",
        "l4_probe_S__lr", "l4_probe_tab_S__lr"]
INCLUDE = [("pat_mm", "**/*.py"), ("scripts", "*.py"), ("configs", "*.yaml"), ("tests", "*.py"),
           ("weights", "PAT-*_21k_weights.h5"), ("data_raw/nhanes_2013", "*"), ("data_proc/dataset", "*"),
           (f"{V3}/splits", "*"), (f"{TV1}/data", "**/*"), (f"{TV1}/audit", "*")]
INCLUDE += [(f"{V3}/preds/{t}/{a}", "*") for t in TASKS for a in ARMS]
INCLUDE += [(f"{GPU}/splits", "*")] + [(f"{GPU}/preds/{t}/{a}", "*") for t in TASKS for a in GPU_ARMS]
SINGLE = ["requirements.lock.txt", "pyproject.toml", "data_proc/mims_2013.npz", "data_proc/temporal_2011/mims_2011.npz",
          f"{V3}/config_snapshot.yaml", f"{V3}/manifest.json", "docs/TEMPORAL_VALIDATION_PLAN_2011_2026-12-21.md",
          "docs/TEMPORAL_VALIDATION_ADDENDUM_PATL_2026-12-21.md", f"{GPU}/config_snapshot.yaml", f"{GPU}/manifest.json"]
FROZEN = ROOT / "outputs" / "followup_review" / "frozen_code_sha256_scientific_main_v3.txt"
OUT = ROOT / "outputs" / "colab_bundle" / "pat_mm_tv1_gpu_bundle.zip"


def collect() -> list[Path]:
    files = [ROOT / s for s in SINGLE]
    for d, pat in INCLUDE:
        hits = [p for p in sorted((ROOT / d).glob(pat)) if p.is_file() and "__pycache__" not in p.parts]
        if not hits:
            raise SystemExit(f"nothing matched {d}/{pat}")
        files += hits
    return sorted(set(files))


def main() -> None:
    files = collect()
    hashes = {str(p.relative_to(ROOT)): pv.sha256_file(p) for p in files}
    frozen = {}
    for line in FROZEN.read_text().splitlines():
        if line.strip():
            h, p = line.split(None, 1)
            frozen[p.strip()] = h
    bad = {k: (v, hashes.get(k)) for k, v in frozen.items() if k.endswith(".py") and hashes.get(k) != v}
    if bad:
        raise SystemExit(f"frozen scientific_main_v3 code changed: {bad}")
    plan_sha = (ROOT / TV1 / "audit" / "plan_sha256.txt").read_text().split()[0]
    if hashes["docs/TEMPORAL_VALIDATION_PLAN_2011_2026-12-21.md"] != plan_sha:
        raise SystemExit("TV1 plan changed since freeze")
    add_sha = (ROOT / TV1 / "audit" / "addendum_patl_sha256.txt").read_text().split()[0]
    if hashes["docs/TEMPORAL_VALIDATION_ADDENDUM_PATL_2026-12-21.md"] != add_sha:
        raise SystemExit("PAT-L addendum changed since freeze")
    bp = pv.read_json(ROOT / TV1 / "audit" / "build_provenance.json")
    for split in ("dev", "val"):
        for name, h in bp[f"{split}_sha256"].items():
            if hashes.get(f"{TV1}/data/{split}/{name}") != h:
                raise SystemExit(f"TV1 {split} data differ from build provenance: {name}")
    for name, h in bp["locked_sha256"].items():
        if hashes.get(f"{TV1}/data/{name}") != h:
            raise SystemExit(f"locked file differs from build provenance: {name}")
    if any("/preds" in k and k.startswith(TV1) for k in hashes):
        raise SystemExit("bundle would carry TV1 predictions: build it before any fit")
    manifest = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "purpose": "TV1 temporal validation fits + evaluation (10 arms incl. PAT-L, GPU)",
                "plan_sha256": plan_sha, "addendum_patl_sha256": add_sha, "frozen_code_reference": str(FROZEN.relative_to(ROOT)),
                "frozen_py_files_verified": sum(k.endswith(".py") for k in frozen),
                "tv1_code_sha256": {k: hashes[k] for k in ("pat_mm/temporal.py", "scripts/15_temporal_build.py",
                                                           "scripts/16_temporal_fit.py", "scripts/17_temporal_eval.py")},
                "files": hashes}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            z.write(p, str(p.relative_to(ROOT)))
        z.writestr("BUNDLE_MANIFEST.json", json.dumps(manifest, indent=1, sort_keys=True))
    tmp.replace(OUT)
    digest = pv.sha256_file(OUT)
    OUT.with_suffix(".zip.sha256").write_text(f"{digest}  {OUT.name}\n")
    print(json.dumps({"bundle": str(OUT), "sha256": digest, "n_files": len(files),
                      "size_mb": round(OUT.stat().st_size / 1e6, 1)}, indent=1))


if __name__ == "__main__":
    main()
