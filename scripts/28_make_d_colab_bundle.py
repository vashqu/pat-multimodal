"""Build the Colab bundle and notebook for plan D (baseline ladder; scripts/27_exploratory_d.py).

Packs code, configs, tests, NHANES files, stored predictions of the 8 gate arms and the mean-pooled PAT-S / PAT-L embedding caches
of all five tasks. Fits and encodes nothing. Run `scripts/27_exploratory_d.py --phase check` first (it proves every scope is cached).

    PYTHONPATH=. .venv/bin/python scripts/28_make_d_colab_bundle.py   # -> outputs/colab_bundle/pat_mm_plan_d_bundle.zip, notebooks/09_*
"""
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import nbformat as nbf

from pat_mm import exploratory_d as D
from pat_mm.paths import OUTPUTS, ROOT
from pat_mm.provenance import sha256_file

RUN = {"v3": "outputs/scientific_main_v3", "gpu": "outputs/scientific_gpu_v1_merged"}
CACHE = {"S": OUTPUTS / "scientific_main_v3/cache/emb", "L": OUTPUTS / "scientific_gpu_v1_b/cache/emb"}
PLAN = "docs/EXPLORATORY_PLAN_D_BASELINE_LADDER_2026-12-23.md"
OUT = OUTPUTS / "colab_bundle" / "pat_mm_plan_d_bundle.zip"
INCLUDE = [("pat_mm", "**/*.py"), ("scripts", "*.py"), ("configs", "*.yaml"), ("tests", "*.py"), ("weights", "PAT-*_21k_weights.h5"),
           ("data_raw/nhanes_2013", "*"), ("data_proc/dataset", "*"), (f"{RUN['v3']}/splits", "*"), (f"{RUN['gpu']}/splits", "*")]
INCLUDE += [(f"{RUN[r]}/preds/{t}/{arm}", "*") for t in D.TASKS for r, arm in D.STORED.values()]
SINGLE = ["requirements.lock.txt", "pyproject.toml", "data_proc/mims_2013.npz", PLAN,
          *(f"{RUN[r]}/{f}" for r in RUN for f in ("config_snapshot.yaml", "manifest.json"))]

files = {s: ROOT / s for s in SINGLE}
for d, pat in INCLUDE:
    hits = [p for p in sorted((ROOT / d).glob(pat)) if p.is_file() and "__pycache__" not in p.parts]
    if not hits:
        raise SystemExit(f"nothing matched {d}/{pat}")
    files.update({str(p.relative_to(ROOT)): p for p in hits})
for size, cdir in CACHE.items():
    n = 0
    for j in sorted(cdir.glob("emb_*.json")):
        m = json.loads(j.read_text())["meta"]
        if m["size"] == size and m["representation"] == "mean_pool":
            n += 1
            for p in (j, j.with_suffix(".npy")):
                files[f"cache_d/emb/{p.name}"] = p
    print(f"PAT-{size}: {n} embedding files")
    if n < 500:                                   # 5 tasks x 25 outer folds x (outer + 3 inner scopes)
        raise SystemExit("embedding cache incomplete")
with ThreadPoolExecutor(4) as ex:
    hashes = dict(zip(files, ex.map(sha256_file, files.values())))
tmp = OUT.with_suffix(".tmp")
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as zf:
    for arc, p in files.items():
        zf.write(p, arc, compress_type=zipfile.ZIP_STORED if p.suffix in (".npy", ".npz", ".h5", ".parquet") else zipfile.ZIP_DEFLATED)
    zf.writestr("BUNDLE_MANIFEST.json", json.dumps({"created": time.strftime("%Y-%m-%d %H:%M:%S"), "plan_sha256": hashes[PLAN],
                                                    "files": hashes}, indent=1, sort_keys=True))
tmp.replace(OUT)
digest = sha256_file(OUT)
OUT.with_suffix(".zip.sha256").write_text(f"{digest}  {OUT.name}\n")
print(OUT.name, round(OUT.stat().st_size / 1e6), "MB", digest)

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb = nbf.v4.new_notebook()
nb.cells = [md(f"""# Colab CPU run: exploratory plan D (activity increment over a ladder of baselines)

Plan: `{PLAN}`. **Exploratory, post hoc.** Nothing is encoded; every model is logistic regression.

1. Upload `outputs/colab_bundle/{OUT.name}` to `MyDrive/pat_mm_plan_d/`.
2. Choose a **CPU** runtime. High-RAM is faster, because tasks then run in parallel.
3. *Run All* and approve the Drive mount.

If the session drops, run all cells again. Finished folds are kept on Drive and skipped."""),
    code(f'''DRIVE = "/content/drive/MyDrive/pat_mm_plan_d"
BUNDLE_SHA256 = "{digest}"
GB_PER_TASK = 6        # tasks run in parallel only if RAM and cores allow'''),
    code('''import hashlib, json, os, pathlib, shutil, subprocess, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from google.colab import drive
drive.mount("/content/drive")
ROOT, DRV = pathlib.Path("/content/PAT_multimodal"), pathlib.Path(DRIVE)
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
Z = DRV / "%s"
assert Z.exists(), f"upload the bundle to {Z}"
assert sha256(Z) == BUNDLE_SHA256, "wrong, old or partly uploaded bundle"
if not (ROOT / "BUNDLE_MANIFEST.json").exists():
    zipfile.ZipFile(Z).extractall(ROOT)
MAN = json.loads((ROOT / "BUNDLE_MANIFEST.json").read_text())
assert not [k for k, v in MAN["files"].items() if sha256(ROOT / k) != v], "files differ from the manifest"
OUT = DRV / "exploratory_d_v1"; OUT.mkdir(exist_ok=True)
print("bundle verified:", len(MAN["files"]), "files")''' % OUT.name),
    code('''PY = "/content/venv/bin/python"
def sh(c): print("$", c); subprocess.run(c, shell=True, check=True, cwd=ROOT, env=ENV)
ENV = {**os.environ, "PYTHONPATH": str(ROOT), "TF_CPP_MIN_LOG_LEVEL": "2", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}
if not pathlib.Path(PY).exists():
    sh("pip -q install uv && uv venv --python 3.12.13 /content/venv")
    sh("grep -v -E '^(appnope|pat_mm)==' requirements.lock.txt > /content/req.txt && uv pip install --python " + PY + " -r /content/req.txt")
sh(f"{PY} -m pytest -q -p no:cacheprovider tests/test_exploratory_d.py tests/test_exploratory_c.py tests/test_cv_metrics.py")'''),
    code('''TASKS = ["depression", "ssri", "benzo", "sleep_disorder", "sleep_abnormal"]
ARGS = ["--out", str(OUT), "--cache-s", str(ROOT / "cache_d/emb"), "--cache-l", str(ROOT / "cache_d/emb")]
ram = int(open("/proc/meminfo").readline().split()[1]) / 1e6
n_par = max(1, min(len(TASKS), os.cpu_count(), int(ram // GB_PER_TASK)))
print(f"{ram:.0f} GB RAM, {os.cpu_count()} cores -> {n_par} task(s) at a time")
def fit(t):
    with open(OUT / f"fit_{t}.log", "a") as f:
        rc = subprocess.run([PY, "scripts/27_exploratory_d.py", "--phase", "fit", "--tasks", t, *ARGS], cwd=ROOT, env=ENV,
                            stdout=f, stderr=subprocess.STDOUT).returncode
    print(time.strftime("%H:%M:%S"), t, "exit", rc, "|", (OUT / f"fit_{t}.log").read_text().splitlines()[-1]); return rc
with ThreadPoolExecutor(n_par) as ex:
    rcs = list(ex.map(fit, TASKS))
assert not any(rcs), "a fit stopped: see fit_<task>.log on Drive; do not loosen a gate"'''),
    code('''sh(f"{PY} scripts/27_exploratory_d.py --phase eval --n-boot 10000 " + " ".join(ARGS))
import pandas as pd
display(pd.read_csv(OUT / "D_increments.csv").query("task == 'depression'").round(4)); display(pd.read_csv(OUT / "D_ladder_change.csv").round(4))
z = shutil.make_archive(str(DRV / f"exploratory_d_v1_{time.strftime('%Y%m%d_%H%M')}"), "zip", root_dir=DRV, base_dir=OUT.name)
drive.flush_and_unmount(); print("zip on Drive:", z)'''),
    md("Download the `exploratory_d_v1_*.zip` file from Drive and tell Claude where it is.")]
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "colab": {"provenance": []}}
nbf.write(nb, ROOT / "notebooks" / "09_colab_plan_d.ipynb")
print("wrote notebooks/09_colab_plan_d.ipynb")
