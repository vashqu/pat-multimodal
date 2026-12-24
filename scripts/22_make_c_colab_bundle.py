"""Build the Colab bundle for exploratory plan C (scripts/21_exploratory_c.py; notebook 08_colab_plan_c.ipynb).

Gate G1 runs here, before bundling. For every depression fit scope the run will read (5 repeats x 5 folds x
{outer fit, 3 inner fits} x {PAT-S, PAT-L}), it recomputes the cache key from the scope's own training ids and scaler
and loads the file through the production cache lookup (meta equality + sha256 + finite + row count). A miss stops
the build. No model is fitted and nothing is encoded (encoding is forbidden). Only the matched files are bundled,
copied into one directory `cache_c/emb/`.

Also checks that the plan hash equals the frozen value. Writes BUNDLE_MANIFEST.json (sha256 of every file) and the
G1 evidence `outputs/exploratory_c_v1/audit/G1_cache_manifest.csv`.

    python scripts/22_make_c_colab_bundle.py   # -> outputs/colab_bundle/pat_mm_plan_c_bundle.zip (+ .sha256)
"""
from __future__ import annotations

import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pat_mm import exploratory_c as C                                     # noqa: E402
from pat_mm import provenance as pv                                       # noqa: E402
from pat_mm.arms import Context, make_scope                               # noqa: E402
from pat_mm.config import load_config                                     # noqa: E402
from pat_mm.cv import split                                               # noqa: E402
from pat_mm.data.dataset import TaskView, build_dataset                   # noqa: E402
from pat_mm.paths import ROOT                                             # noqa: E402

V3, GPU = "outputs/scientific_main_v3", "outputs/scientific_gpu_v1_merged"
CACHES = {"S": ROOT / V3 / "cache" / "emb", "L": ROOT / "outputs" / "scientific_gpu_v1_b" / "cache" / "emb"}
PLAN = "docs/EXPLORATORY_PLAN_C_REDUNDANCY_2026-12-21.md"
PLAN_SHA = "e73f3a7460a1d0639b93813fe066e9dc09bafcde98231d7d82ef2c56b4014601"
INCLUDE = [("pat_mm", "**/*.py"), ("scripts", "*.py"), ("configs", "*.yaml"), ("tests", "*.py"),
           ("weights", "PAT-S_21k_weights.h5"), ("weights", "PAT-L_21k_weights.h5"),
           ("data_raw/nhanes_2013", "*"), ("data_proc/dataset", "*"), (f"{V3}/splits", "*"), (f"{GPU}/splits", "*")]
INCLUDE += [(f"{V3}/preds/depression/{a}", "*") for a in ("l3_act__lr", "l4_probe_S__lr")]
INCLUDE += [(f"{GPU}/preds/depression/l4_probe_L__lr", "*")]
SINGLE = ["requirements.lock.txt", "pyproject.toml", "data_proc/mims_2013.npz", PLAN,
          f"{V3}/config_snapshot.yaml", f"{V3}/manifest.json", f"{GPU}/config_snapshot.yaml", f"{GPU}/manifest.json",
          "outputs/exploratory_c_v1/audit/plan_sha256.txt"]
OUT = ROOT / "outputs" / "colab_bundle" / "pat_mm_plan_c_bundle.zip"
G1_CSV = ROOT / "outputs" / "exploratory_c_v1" / "audit" / "G1_cache_manifest.csv"


def g1_cache_files() -> pd.DataFrame:
    cfg = load_config(ROOT / V3 / "config_snapshot.yaml")
    ds = build_dataset(cfg, log=lambda *x: None)
    tv = TaskView(ds, C.TASK, cfg["tasks"][C.TASK])
    z = np.load(ROOT / V3 / "splits" / f"folds_{C.TASK}.npz")
    if not (np.array_equal(z["seqn"], tv.seqn) and np.array_equal(z["y"], tv.y)):
        raise SystemExit("G1: dataset rows differ from the saved split")
    C.forbid_encoding()
    ctxs = {s: Context(ds, cfg, embed_cache_dir=CACHES[s], log=lambda *x: None) for s in CACHES}
    rows = []
    for r in range(5):
        for f in range(int(cfg["cv"]["n_splits"])):
            tr, te = split(z["folds"], r, f)
            js = C.job_seed(r, f)
            outer = make_scope(tv, tr, repeat=r, fold=f, stage="outer_fit", exclude_task_rows=te)
            scopes = [("outer", tr, np.concatenate([tr, te]))]
            for i, (itr, iva) in enumerate(C.inner_splits_for(tv.y[tr].astype(int), js, cfg)):
                scopes.append((f"inner{i}", tr[itr], np.concatenate([tr[itr], tr[iva]])))
            for name, fit_rows, out_rows in scopes:
                stage = "outer_fit" if name == "outer" else "inner_fit"
                sc = make_scope(tv, fit_rows, repeat=r, fold=f, stage=stage,
                                parent=None if name == "outer" else outer.digest)
                for size, ctx in ctxs.items():
                    key, meta = ctx.embedding_key(size, sc, tv.rows[out_rows])
                    e = ctx._disk_get(key, meta, len(out_rows))
                    if e is None:
                        raise SystemExit(f"G1 failed: no verified cache file for {size} r{r} f{f} {name} (key {key})")
                    if meta["representation"] != "mean_pool" or meta["weight_set"] != "21k" or \
                            meta["input_rule"] != "primary_qc" or meta["weights_sha256"] == "absent":
                        raise SystemExit(f"G1 failed: unexpected meta {meta}")
                    p = CACHES[size] / f"emb_{key}.npy"
                    rows.append({"size": size, "repeat": r, "fold": f, "scope": name, "key": key,
                                 "n_fit": len(fit_rows), "n_out": len(out_rows), "shape": "x".join(map(str, e.shape)),
                                 "fit_ids_digest": meta["fit_ids_digest"], "weights_sha256": meta["weights_sha256"],
                                 "npy_sha256": pv.sha256_file(p), "src": str(p.relative_to(ROOT))})
    return pd.DataFrame(rows)


def collect() -> list[Path]:
    files = [ROOT / s for s in SINGLE]
    for d, pat in INCLUDE:
        hits = [p for p in sorted((ROOT / d).glob(pat)) if p.is_file() and "__pycache__" not in p.parts]
        if not hits:
            raise SystemExit(f"nothing matched {d}/{pat}")
        files += hits
    return sorted(set(files))


def main() -> None:
    if pv.sha256_file(ROOT / PLAN) != PLAN_SHA:
        raise SystemExit("plan C changed since freeze/amendment 2")
    t0 = time.time()
    g1 = g1_cache_files()
    if len(g1) != 5 * 5 * 4 * 2 or g1.key.duplicated().any():
        raise SystemExit(f"G1: expected 200 distinct scope files, got {len(g1)}")
    G1_CSV.parent.mkdir(parents=True, exist_ok=True)
    g1.to_csv(G1_CSV, index=False)
    print(f"G1 ok: {len(g1)} cache files verified in {time.time() - t0:.0f}s")
    files = collect() + [G1_CSV]
    hashes = {str(p.relative_to(ROOT)): pv.sha256_file(p) for p in files}
    emb = {}
    for _, row in g1.iterrows():
        src = ROOT / row.src
        for ext in (".npy", ".json"):
            s = src.with_suffix(ext)
            emb[f"cache_c/emb/{s.name}"] = s
            hashes[f"cache_c/emb/{s.name}"] = pv.sha256_file(s)
    manifest = {"created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "purpose": "Exploratory plan C (covariate redundancy, depression) fits + evaluation, Colab CPU",
                "plan_sha256": PLAN_SHA, "g1_cache_files": len(g1),
                "plan_c_code_sha256": {k: hashes[k] for k in ("pat_mm/exploratory_c.py", "scripts/21_exploratory_c.py")},
                "files": hashes}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files:
            zf.write(p, str(p.relative_to(ROOT)))
        for arc, p in emb.items():
            zf.write(p, arc)
        zf.writestr("BUNDLE_MANIFEST.json", json.dumps(manifest, indent=1, sort_keys=True))
    tmp.replace(OUT)
    digest = pv.sha256_file(OUT)
    OUT.with_suffix(".zip.sha256").write_text(f"{digest}  {OUT.name}\n")
    print(json.dumps({"bundle": str(OUT), "sha256": digest, "n_files": len(hashes),
                      "size_mb": round(OUT.stat().st_size / 1e6, 1)}, indent=1))


if __name__ == "__main__":
    main()
