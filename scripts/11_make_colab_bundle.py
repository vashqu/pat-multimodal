"""Build the self-contained bundle for the Colab GPU run (notebooks/06_colab_gpu_run.ipynb).

The bundle carries the EXACT code, configs, weights, raw NHANES files, minute arrays and the cached dataset build, so
the Colab run reuses the identical dataset build (same cache key, same folds) instead of rebuilding it on another OS.
Every file is listed with its SHA256 in BUNDLE_MANIFEST.json (inside the zip); the zip's own SHA256 is written next to
it and must be pasted into the notebook. Science-code files are checked against the frozen hash list of the local run
(scientific_main_v3) so both runs provably use the same code.

    python scripts/11_make_colab_bundle.py            # -> outputs/colab_bundle/pat_mm_gpu_bundle.zip (+ .sha256)
"""
from __future__ import annotations
import argparse
import json
import time
import zipfile
from pathlib import Path

from pat_mm.paths import ROOT
from pat_mm.provenance import sha256_file

INCLUDE = [
    ("pat_mm", "**/*.py"), ("scripts", "*.py"), ("scripts", "*.sh"), ("configs", "*.yaml"), ("tests", "*.py"),
    ("weights", "PAT-*_21k_weights.h5"), ("data_raw/nhanes_2013", "*"), ("data_proc/dataset", "*"),
]
SINGLE = ["requirements.lock.txt", "pyproject.toml", "data_proc/mims_2013.npz"]
FROZEN = ROOT / "outputs" / "followup_review" / "frozen_code_sha256_scientific_main_v3.txt"


def collect() -> list[Path]:
    files = [ROOT / s for s in SINGLE]
    for d, pat in INCLUDE:
        files += [p for p in sorted((ROOT / d).glob(pat)) if p.is_file() and "__pycache__" not in p.parts]
    return sorted(set(files))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "colab_bundle" / "pat_mm_gpu_bundle.zip"))
    a = ap.parse_args()
    files = collect()
    hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in files}
    frozen = dict(reversed(l.split(None, 1)) for l in FROZEN.read_text().splitlines() if l.strip())
    frozen = {k.strip(): v for k, v in frozen.items()}
    mismatch = {k: (frozen[k], hashes.get(k)) for k in frozen if k.endswith(".py") and hashes.get(k) != frozen[k]}
    if mismatch:
        raise SystemExit(f"code differs from the frozen scientific_main_v3 list: {mismatch}")
    manifest = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "purpose": "Colab GPU run (configs/experiment_gpu.yaml)",
                "frozen_code_reference": str(FROZEN.relative_to(ROOT)), "frozen_py_files_verified": sum(k.endswith(".py") for k in frozen),
                "files": hashes}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            z.write(p, str(p.relative_to(ROOT)))
        z.writestr("BUNDLE_MANIFEST.json", json.dumps(manifest, indent=1, sort_keys=True))
    tmp.replace(out)
    digest = sha256_file(out)
    out.with_suffix(".zip.sha256").write_text(f"{digest}  {out.name}\n")
    print(json.dumps({"bundle": str(out), "sha256": digest, "n_files": len(files),
                      "size_mb": round(out.stat().st_size / 1e6, 1)}, indent=1))


if __name__ == "__main__":
    main()
