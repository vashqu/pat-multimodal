"""Generate notebooks/07_colab_tv1.ipynb (thin: verifies, installs, calls scripts/16 and scripts/17).

Embeds the bundle sha256 from scripts/18_make_tv1_colab_bundle.py, so the notebook refuses to run on any other code
or data. One Run All does everything TV1 needs: GPU/RAM gates -> tests -> fits (resumable) -> evaluation at 10,000
bootstrap replicates -> results tables -> one zip on Drive.
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pat_mm.paths import ROOT                                             # noqa: E402

BUNDLE = ROOT / "outputs" / "colab_bundle" / "pat_mm_tv1_gpu_bundle.zip"
bundle_sha = BUNDLE.with_suffix(".zip.sha256").read_text().split()[0]
N_ARMS, N_SUB_ARMS, N_TASKS = 10, 7, 5
N_MAIN, N_SUB = N_TASKS * N_ARMS, N_TASKS * N_SUB_ARMS

MD_INTRO = """# Colab GPU run: TV1 temporal validation on NHANES 2011–12 (all 10 arms, incl. PAT-L)

Frozen plan: `docs/TEMPORAL_VALIDATION_PLAN_2011_2026-12-21.md`. PAT-L addendum:
`docs/TEMPORAL_VALIDATION_ADDENDUM_PATL_2026-12-21.md`. Deviation D17 is in `docs/SPEC_DEVIATIONS.md`.

One *Run All* does every step TV1 needs:
1. **Gates.** It stops unless:
   - TensorFlow sees the GPU;
   - the runtime has High-RAM;
   - the bundle is byte-identical to the one built on the Mac;
   - the full test suite passes.
2. **Fits** (`scripts/16_temporal_fit.py`):
   - gate V1 (fit reproduction against the stored v3 predictions, 1e-9);
   - 10 arms × 5 tasks fitted on the full 2013–14 development cohort and applied to 2011–12;
   - 100 development-subsample refits for the 7 contrast arms (criterion 2).
   Every output is hashed into `LOCK_*.json`. The validation labels the fit step reads are masked to 0.
3. **Evaluation** (`scripts/17_temporal_eval.py`, 10,000 bootstrap replicates). It runs only when every lock is
   complete. It verifies the locks, then unlocks the true 2011–12 labels.
4. **Results tables**, then **one zip** of the run folder on Drive, for download.

**Before running**
1. Upload `outputs/colab_bundle/pat_mm_tv1_gpu_bundle.zip` to Google Drive at `MyDrive/pat_mm_tv1/`.
2. In VS Code: *Select Kernel → Colab → New Colab Server*, choose **GPU (T4)** with **High-RAM**. The PAT-L probe
   needs about 11 GB or more.
3. *Run All*. Approve the Drive mount when prompted.

**Resume:** if the session drops, run all cells again. Outputs live on Drive
(`MyDrive/pat_mm_tv1/temporal_2011_v1_gpu`). Locked outputs whose sha256 still matches are skipped, and every fit
re-seeds, so a resume cannot change any result.

The folder `MyDrive/pat_mm_tv1/temporal_2011_v1` holds the stopped CPU attempt. Keep it as history and do not delete it.
Nothing in it is used.
"""

PARAMS = f'''DRIVE_DIR = "/content/drive/MyDrive/pat_mm_tv1"   # bundle + persistent outputs
RUN_DIR_NAME = "temporal_2011_v1_gpu"              # fresh run folder (the stopped CPU attempt is not reused)
BUNDLE_SHA256 = "{bundle_sha}"
RUN_TESTS = True     # full pytest suite in the Colab environment before fitting (gate V4 on this machine)
MIN_RAM_GB = 24      # High-RAM required: the PAT-L probe peaked at ~11 GB on 7k rows; this run has ~13.4k
N_MAIN, N_SUB = {N_MAIN}, {N_SUB}   # expected locked outputs (fixed by the plan + addendum)
'''

MOUNT = '''import subprocess
from google.colab import drive
drive.mount("/content/drive")
smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                     capture_output=True, text=True)
print("GPU:", smi.stdout.strip() or smi.stderr.strip())
assert smi.returncode == 0 and smi.stdout.strip(), "no GPU: choose a GPU (T4) runtime"
ram_gb = int(open("/proc/meminfo").readline().split()[1]) / 1e6
print(f"RAM: {ram_gb:.1f} GB")
assert ram_gb >= MIN_RAM_GB, f"only {ram_gb:.1f} GB RAM: choose the High-RAM runtime (PAT-L needs it)"
'''

EXTRACT = '''import hashlib, json, os, pathlib, shutil, zipfile
ROOT = pathlib.Path("/content/PAT_multimodal")
BUNDLE = pathlib.Path(DRIVE_DIR) / "pat_mm_tv1_gpu_bundle.zip"
TV1 = "outputs/temporal_2011_v1"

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
local = ROOT / TV1
if not persist.exists():
    shutil.copytree(local, persist)
if not local.is_symlink():
    shutil.rmtree(local)
    local.symlink_to(persist, target_is_directory=True)
bad = [k for k, v in MAN["files"].items() if sha256(ROOT / k) != v]   # bundle files (incl. Drive copies) unchanged
assert not bad, f"files differ from the bundle manifest: {bad[:5]}"
print(f"bundle verified: {len(MAN['files'])} files; {TV1} -> {persist}")
'''

ENV = '''# Exact locked versions (Python 3.12.13) in an isolated venv; CUDA libraries come from tensorflow[and-cuda].
import glob
VENV = "/content/venv"
PY = f"{VENV}/bin/python"
def sh(cmd, **kw):
    print("$", cmd)
    subprocess.run(cmd, shell=True, check=True, **kw)
if not pathlib.Path(PY).exists():
    sh("pip -q install uv")
    sh(f"uv venv --python 3.12.13 {VENV}")
    sh(f"grep -v -E '^(appnope|pat_mm)==' {ROOT}/requirements.lock.txt > /content/req.txt")
    sh(f"uv pip install --python {PY} -r /content/req.txt 'tensorflow[and-cuda]==2.21.0'")
# TF only finds the pip-installed CUDA/cuDNN libraries when they are on LD_LIBRARY_PATH (D16 addendum 2).
NV = sorted(glob.glob(f"{VENV}/lib/python3*/site-packages/nvidia/*/lib"))
assert NV, "no nvidia/*/lib directories in the venv: tensorflow[and-cuda] did not install"
ENVV = {**os.environ, "PYTHONPATH": str(ROOT), "TF_CPP_MIN_LOG_LEVEL": "1", "NVIDIA_TF32_OVERRIDE": "0", "TV1_REQUIRE_GPU": "1",
        "LD_LIBRARY_PATH": ":".join(NV + [os.environ.get("LD_LIBRARY_PATH", "")]).rstrip(":")}
GPU_CHECK = ("import tensorflow as tf; g = tf.config.list_physical_devices('GPU'); print('TF', tf.__version__, g); "
             "assert g, 'TensorFlow sees no GPU'; "
             "x = tf.random.normal((256, 256)); print('GPU matmul ok on', (x @ x).device)")
subprocess.run([PY, "-c", GPU_CHECK], env=ENVV, check=True)
sh(f"{PY} -c \\"from pat_mm.runner import env_info; print(env_info())\\"", env=ENVV, cwd=ROOT)
'''

TESTS = '''if RUN_TESTS:
    sh(f"{PY} -m pytest -q -p no:cacheprovider tests", env=ENVV, cwd=ROOT)
'''

FIT = '''# Step 1: V1 + main fits + criterion-2 refits (resumable). Output streamed and appended to a log on Drive.
import time
def run_logged(cmd, name):
    log = persist / f"{name}.session.log"
    with open(log, "a") as f:
        f.write(f"=== {time.strftime('%F %T')} start: {' '.join(cmd[1:])}\\n")
        p = subprocess.Popen(cmd, cwd=ROOT, env=ENVV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            if "exceeds 10% of free system memory" in line:
                continue
            print(line, end=""); f.write(line); f.flush()
        rc = p.wait()
        f.write(f"=== {time.strftime('%F %T')} exit code {rc}\\n")
    return rc
rc_fit = run_logged([PY, "scripts/16_temporal_fit.py"], "fit")
print("fit exit code", rc_fit)
'''

STATUS = '''# Progress (reads lock files only; no metric is computed).
def lock_count(name):
    p = persist / "preds" / name
    return len(json.loads(p.read_text())) if p.exists() else 0
n_main, n_sub = lock_count("LOCK_main.json"), lock_count("LOCK_sub.json")
fp = persist / "audit" / "fit_provenance.json"
gpus = json.loads(fp.read_text()).get("tf_gpus") if fp.exists() else None
COMPLETE = rc_fit == 0 and n_main == N_MAIN and n_sub == N_SUB
print(f"main {n_main}/{N_MAIN}, subsample sets {n_sub}/{N_SUB}, fit exit {rc_fit}, TF GPUs during fit: {gpus} ->",
      "COMPLETE" if COMPLETE else "NOT complete: rerun all cells")
'''

EVAL = '''# Step 2: evaluation at 10,000 bootstrap replicates (only when every lock is complete).
assert COMPLETE, "fits incomplete: evaluation refused"
rc_eval = run_logged([PY, "scripts/17_temporal_eval.py", "--n-boot", "10000"], "eval")
print("eval exit code", rc_eval)
assert rc_eval == 0, "evaluation failed: locked predictions are kept; send the log, do not refit"
bad = [k for k, v in MAN["files"].items() if k.startswith(("outputs/scientific_main_v3", "outputs/scientific_gpu_v1_merged"))
       and sha256(ROOT / k) != v]
print("2013-14 inputs unchanged:", not bad)
assert not bad, bad[:5]
'''

RESULTS = '''# Results tables (final: 10,000 replicates). Interpretation happens on the Mac, against the frozen plan.
import pandas as pd
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60)
cons = pd.read_csv(persist / "TV1_contrasts.csv")
perf = pd.read_csv(persist / "TV1_performance.csv")
display(cons[["contrast", "family", "task", "d_auroc", "d_auroc_lo", "d_auroc_hi", "p_holm_primary", "sub_n_positive",
              "sub_n_negative", "label", "dev_d_auroc", "dev_label_tv1_rule", "replicates", "dev_runs"]].round(4))
display(perf[["task", "arm", "n", "events", "auroc_val", "auroc_val_lo", "auroc_val_hi", "auroc_dev_cv", "auroc_drop",
              "calibration_intercept", "calibration_slope", "brier"]].round(4))
'''

ZIPC = '''# Package the run folder as ONE zip on Drive (walking many small Drive files from the Mac is slow).
zp = pathlib.Path(DRIVE_DIR) / f"{RUN_DIR_NAME}_{time.strftime('%Y%m%d_%H%M')}.zip"
shutil.make_archive(str(zp.with_suffix("")), "zip", root_dir=persist.parent, base_dir=persist.name)
print(zp, round(zp.stat().st_size / 1e6, 1), "MB  sha256", sha256(zp))
'''

KILL = '''# Release the Colab VM so it stops using compute units. Runs only if every cell above succeeded
# (Run all halts at the first error) AND the result zip is on Drive.
from google.colab import drive, runtime
assert zp.exists() and zp.stat().st_size > 1e6, "result zip missing; NOT releasing the VM"
drive.flush_and_unmount()          # make sure Drive has finished writing
print("zip safe on Drive:", zp.name, "- releasing the Colab VM in 30 s (interrupt this cell to keep it)")
time.sleep(30)
runtime.unassign()
'''

MD_AFTER = """## After the run

* Download the zip written by the last cell (`MyDrive/pat_mm_tv1/temporal_2011_v1_gpu_*.zip`) and tell Claude where it
  is. On the Mac it is checked against the locks and placed under `outputs/`. Then gate V3 (immutability of the
  2013–14 files) runs and the results document `docs/TEMPORAL_VALIDATION_RESULTS_2011_*.md` is written.
* If evaluation fails, the locked predictions on Drive are kept. Record the error; do not refit.
* The tables above are not yet an interpretation. Labels follow plan §5. PAT results carry the pretraining
  contamination caveat. The benchmark is not declared finished.
"""

nb = nbf.v4.new_notebook()
nb.cells = [nbf.v4.new_markdown_cell(MD_INTRO), nbf.v4.new_code_cell(PARAMS), nbf.v4.new_code_cell(MOUNT),
            nbf.v4.new_code_cell(EXTRACT), nbf.v4.new_code_cell(ENV), nbf.v4.new_code_cell(TESTS),
            nbf.v4.new_code_cell(FIT), nbf.v4.new_code_cell(STATUS), nbf.v4.new_code_cell(EVAL),
            nbf.v4.new_code_cell(RESULTS), nbf.v4.new_code_cell(ZIPC), nbf.v4.new_code_cell(KILL),
            nbf.v4.new_markdown_cell(MD_AFTER)]
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU",
               "colab": {"provenance": [], "gpuType": "T4", "machine_shape": "hm"}}
out = ROOT / "notebooks" / "07_colab_tv1.ipynb"
nbf.write(nb, out)
print(out, "bundle", bundle_sha[:12])
