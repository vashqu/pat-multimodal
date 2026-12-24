"""Generate notebooks/08_colab_plan_c.ipynb (thin: verifies, installs, calls scripts/21_exploratory_c.py).

Embeds the bundle sha256 from scripts/22_make_c_colab_bundle.py, so the notebook refuses any other code or data.
One Run All: RAM gate -> bundle verification -> tests -> fit phase (resumable, gate G2 on the first fits) ->
evaluation at 10,000 bootstrap replicates -> tables -> one zip on Drive -> release the VM.
CPU runtime: nothing is encoded (embeddings come from the verified cache), all models are linear.
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pat_mm.paths import ROOT                                             # noqa: E402

BUNDLE = ROOT / "outputs" / "colab_bundle" / "pat_mm_plan_c_bundle.zip"
bundle_sha = BUNDLE.with_suffix(".zip.sha256").read_text().split()[0]

MD_INTRO = """# Colab CPU run: exploratory plan C (do activity representations overlap with routine covariates? depression)

Frozen plan: `docs/EXPLORATORY_PLAN_C_REDUNDANCY_2026-12-21.md` (with amendment 2). **Exploratory, post hoc.**

One *Run All* does everything:
1. **Gates.** It stops unless:
   - the runtime has at least 10 GB RAM;
   - the bundle is byte-identical to the one built on the Mac;
   - the full test suite passes.
2. **Fit phase** (`scripts/21_exploratory_c.py --phase fit`), per repeat × fold:
   - gate G2: the *raw* refits of `l3_act__lr`, `l4_probe_S__lr` and `l4_probe_L__lr` must reproduce the stored
     predictions within 1e-6. Otherwise the run stops at once;
   - C2 residualisation variants, C1 covariate decoders with permuted controls, and the C3 proxy model.
   PAT embeddings are read only from the bundled, verified cache. Any attempt to encode raises an error (gate G1).
3. **Evaluation** at 10,000 bootstrap replicates, then the tables, then **one zip** on Drive.
4. The VM is released once the zip is safely on Drive.

**Before running**
1. Upload `outputs/colab_bundle/pat_mm_plan_c_bundle.zip` to Google Drive at `MyDrive/pat_mm_plan_c/`.
2. In VS Code: *Select Kernel → Colab → New Colab Server*, choose **CPU** (standard RAM is enough; no GPU needed).
3. *Run All*. Approve the Drive mount when prompted.

**Resume:** if the session drops, run all cells again. Each finished fold is a checkpoint on Drive
(`MyDrive/pat_mm_plan_c/exploratory_c_v1/folds/`) and is skipped. Every fit re-seeds, so a resume cannot change any
result.
"""

PARAMS = f'''DRIVE_DIR = "/content/drive/MyDrive/pat_mm_plan_c"   # bundle + persistent outputs
RUN_DIR_NAME = "exploratory_c_v1"
BUNDLE_SHA256 = "{bundle_sha}"
RUN_TESTS = True
MIN_RAM_GB = 10
N_FOLDS = 25          # 5 repeats x 5 folds (fixed by the plan)
'''

MOUNT = '''import subprocess
from google.colab import drive
drive.mount("/content/drive")
ram_gb = int(open("/proc/meminfo").readline().split()[1]) / 1e6
print(f"RAM: {ram_gb:.1f} GB")
assert ram_gb >= MIN_RAM_GB, f"only {ram_gb:.1f} GB RAM"
'''

EXTRACT = '''import hashlib, json, os, pathlib, shutil, zipfile
ROOT = pathlib.Path("/content/PAT_multimodal")
BUNDLE = pathlib.Path(DRIVE_DIR) / "pat_mm_plan_c_bundle.zip"
RUN = "outputs/exploratory_c_v1"

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

assert BUNDLE.exists(), f"upload the bundle to {BUNDLE}"
assert sha256(BUNDLE) == BUNDLE_SHA256, "bundle SHA256 mismatch: wrong, old or partly uploaded bundle"
marker = ROOT / ".bundle_sha256"
if not (marker.exists() and marker.read_text() == BUNDLE_SHA256):
    shutil.rmtree(ROOT, ignore_errors=True)
    zipfile.ZipFile(BUNDLE).extractall(ROOT)
    marker.write_text(BUNDLE_SHA256)
MAN = json.loads((ROOT / "BUNDLE_MANIFEST.json").read_text())

# The run folder persists on Drive: seeded once from the bundle, then symlinked into the repo.
persist = pathlib.Path(DRIVE_DIR) / RUN_DIR_NAME
local = ROOT / RUN
if not persist.exists():
    shutil.copytree(local, persist)
if not local.is_symlink():
    shutil.rmtree(local)
    local.symlink_to(persist, target_is_directory=True)
bad = [k for k, v in MAN["files"].items() if sha256(ROOT / k) != v]
assert not bad, f"files differ from the bundle manifest: {bad[:5]}"
print(f"bundle verified: {len(MAN['files'])} files; {RUN} -> {persist}")
'''

ENV = '''# Exact locked versions (Python 3.12.13) in an isolated venv. CPU only.
VENV = "/content/venv"
PY = f"{VENV}/bin/python"
def sh(cmd, **kw):
    print("$", cmd)
    subprocess.run(cmd, shell=True, check=True, **kw)
if not pathlib.Path(PY).exists():
    sh("pip -q install uv")
    sh(f"uv venv --python 3.12.13 {VENV}")
    sh(f"grep -v -E '^(appnope|pat_mm)==' {ROOT}/requirements.lock.txt > /content/req.txt")
    sh(f"uv pip install --python {PY} -r /content/req.txt")
ENVV = {**os.environ, "PYTHONPATH": str(ROOT), "TF_CPP_MIN_LOG_LEVEL": "2", "CUDA_VISIBLE_DEVICES": ""}
sh(f"{PY} -c \\"from pat_mm.runner import env_info; print(env_info())\\"", env=ENVV, cwd=ROOT)
'''

TESTS = '''if RUN_TESTS:
    sh(f"{PY} -m pytest -q -p no:cacheprovider tests", env=ENVV, cwd=ROOT)
'''

FIT = '''# Fit phase (resumable; gate G2 stops the run on the first non-reproducing fold).
import time
def run_logged(cmd, name):
    log = persist / f"{name}.session.log"
    with open(log, "a") as f:
        f.write(f"=== {time.strftime('%F %T')} start: {' '.join(cmd[1:])}\\n")
        p = subprocess.Popen(cmd, cwd=ROOT, env=ENVV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end=""); f.write(line); f.flush()
        rc = p.wait()
        f.write(f"=== {time.strftime('%F %T')} exit code {rc}\\n")
    return rc
CACHE = str(ROOT / "cache_c" / "emb")
rc_fit = run_logged([PY, "scripts/21_exploratory_c.py", "--phase", "fit", "--cache-dir", CACHE], "fit")
n_done = len(list((persist / "folds").glob("r*_f*.pkl")))
COMPLETE = rc_fit == 0 and n_done == N_FOLDS
print(f"fit exit code {rc_fit}; fold checkpoints {n_done}/{N_FOLDS} ->", "COMPLETE" if COMPLETE else "NOT complete")
'''

EVAL = '''# Evaluation at 10,000 bootstrap replicates (only when every fold is complete).
assert COMPLETE, "fits incomplete: evaluation refused (rerun all cells to resume)"
rc_eval = run_logged([PY, "scripts/21_exploratory_c.py", "--phase", "eval", "--cache-dir", CACHE, "--n-boot", "10000"], "eval")
print("eval exit code", rc_eval)
assert rc_eval == 0, "evaluation failed: fold checkpoints are kept; send the log, do not refit"
bad = [k for k, v in MAN["files"].items() if not k.startswith(RUN) and sha256(ROOT / k) != v]
print("inputs unchanged:", not bad)
assert not bad, bad[:5]
'''

RESULTS = '''# Tables (final: 10,000 replicates). Interpretation happens on the Mac, against the frozen plan.
import pandas as pd
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 50)
for name in ["C2_contrasts", "C2_did", "C2_share_removed", "C2_variants", "C3_proxy", "C1_contrasts"]:
    print(name); display(pd.read_csv(persist / f"{name}.csv").round(4))
'''

ZIPC = '''# Package the run folder as ONE zip on Drive.
zp = pathlib.Path(DRIVE_DIR) / f"{RUN_DIR_NAME}_{time.strftime('%Y%m%d_%H%M')}.zip"
shutil.make_archive(str(zp.with_suffix("")), "zip", root_dir=persist.parent, base_dir=persist.name)
print(zp, round(zp.stat().st_size / 1e6, 1), "MB  sha256", sha256(zp))
'''

KILL = '''# Release the Colab VM. Runs only if every cell above succeeded AND the result zip is on Drive.
from google.colab import runtime
assert zp.exists() and zp.stat().st_size > 1e5, "result zip missing; NOT releasing the VM"
drive.flush_and_unmount()
print("zip safe on Drive:", zp.name, "- releasing the Colab VM in 30 s (interrupt this cell to keep it)")
time.sleep(30)
runtime.unassign()
'''

MD_AFTER = """## After the run

* Download the zip from `MyDrive/pat_mm_plan_c/exploratory_c_v1_*.zip` and tell Claude where it is. On the Mac it is
  verified: plan and code hashes, G2 audit, G3 immutability, and an independent recomputation of the AUROCs.
  Then `docs/EXPLORATORY_C_RESULTS_*.md` is written.
* If evaluation fails, the fold checkpoints on Drive are kept. Record the error; do not refit.
* Everything here is exploratory and describes redundancy, not confounding.
"""

nb = nbf.v4.new_notebook()
nb.cells = [nbf.v4.new_markdown_cell(MD_INTRO), nbf.v4.new_code_cell(PARAMS), nbf.v4.new_code_cell(MOUNT),
            nbf.v4.new_code_cell(EXTRACT), nbf.v4.new_code_cell(ENV), nbf.v4.new_code_cell(TESTS),
            nbf.v4.new_code_cell(FIT), nbf.v4.new_code_cell(EVAL), nbf.v4.new_code_cell(RESULTS),
            nbf.v4.new_code_cell(ZIPC), nbf.v4.new_code_cell(KILL), nbf.v4.new_markdown_cell(MD_AFTER)]
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "colab": {"provenance": []}}
out = ROOT / "notebooks" / "08_colab_plan_c.ipynb"
nbf.write(nb, out)
print(out, "bundle", bundle_sha[:12])
