"""Generate notebooks/06_colab_gpu_run.ipynb for the Colab GPU run (thin: it only verifies, installs and calls scripts).

Reads the bundle SHA256 (scripts/11_make_colab_bundle.py) and the scientific_main_v3 manifest digests, and embeds
them so the notebook refuses to train unless the Colab run uses the identical code, dataset build, folds and weights.
"""
from __future__ import annotations
import json
from pathlib import Path

import nbformat as nbf

from pat_mm import provenance as pv
from pat_mm.paths import ROOT

BUNDLE = ROOT / "outputs" / "colab_bundle" / "pat_mm_gpu_bundle.zip"
V3 = ROOT / "outputs" / "scientific_main_v3" / "manifest.json"
SAME_AS_V3 = ["dataset", "splits", "code_sha256", "weights_sha256", "tasks", "features", "schemas"]

bundle_sha = BUNDLE.with_suffix(".zip.sha256").read_text().split()[0]
v3 = pv.read_json(V3)
expected = {k: pv.digest(v3[k]) for k in SAME_AS_V3}

MD_INTRO = """# Colab GPU run: heavy arms + PAT-L (`scientific_gpu_v1`)

Runs the GPU-heavy arms of the registered benchmark on a Colab GPU. The arms are PAT-S/M/L fine-tuning (L5),
nested stacking (L6), L7 / L8-on-L7 and the PAT-M/L probes. The run also includes the reference arms those
contrasts are paired with. Config: `configs/experiment_gpu.yaml`. It is identical to `experiment.yaml` except that
`l5_ft_L` is enabled and two exploratory contrasts are registered for it.

**This is a separate run from the Mac run `scientific_main_v3`.** The manifest records the numerical environment
(Linux/CUDA here), so the results cannot share v3's manifest. Every contrast is computed within one run.
Before any training, this notebook checks that the code, dataset build, folds and weights are byte-identical to v3.

**Before running**
1. Upload `outputs/colab_bundle/pat_mm_gpu_bundle.zip` (~200 MB) to Google Drive at `MyDrive/pat_mm_gpu/`.
2. In VS Code: *Select Kernel → Colab → New Colab Server → GPU (T4)*.
3. *Run All*. Approve the Drive mount when prompted.

**Resume:** after any disconnect or session end, run all cells again. Outputs live on Drive
(`MyDrive/pat_mm_gpu/outputs/scientific_gpu_v1`). Completed jobs carry validated sidecars and are skipped.
A job interrupted mid-way is re-run from scratch.

Do not change the parameters marked *science* between sessions. `ARMS` and `MAX_HOURS` select work only.
"""

PARAMS = f'''RUN_NAME = "scientific_gpu_v1"
DRIVE_DIR = "/content/drive/MyDrive/pat_mm_gpu"        # bundle + persistent outputs
BUNDLE_SHA256 = "{bundle_sha}"
MAX_HOURS = 11.0      # training stops BETWEEN jobs after this budget (free Colab sessions end by ~12 h)
ARMS = None           # None = every GPU-run arm, registered priority order. e.g. ["l5_ft_L"] restricts the work only.
RUN_TESTS = True      # full pytest suite in the Colab environment before training (first session especially)
# Expected manifest section digests (= scientific_main_v3); training is refused if any differs.
EXPECTED_SAME_AS_V3 = {json.dumps(expected, indent=1)}
'''

MOUNT = '''import subprocess
from google.colab import drive
drive.mount("/content/drive")
smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
print(smi.stdout or smi.stderr)
assert smi.returncode == 0, "no GPU: switch the Colab server to a GPU runtime before continuing"
'''

EXTRACT = '''import hashlib, json, os, pathlib, shutil, zipfile
ROOT = pathlib.Path("/content/PAT_multimodal")
BUNDLE = pathlib.Path(DRIVE_DIR) / "pat_mm_gpu_bundle.zip"

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

assert BUNDLE.exists(), f"upload the bundle to {BUNDLE}"
assert sha256(BUNDLE) == BUNDLE_SHA256, "bundle SHA256 mismatch: wrong or corrupted upload"
marker = ROOT / ".bundle_sha256"
if not (marker.exists() and marker.read_text() == BUNDLE_SHA256):
    shutil.rmtree(ROOT, ignore_errors=True)
    zipfile.ZipFile(BUNDLE).extractall(ROOT)
    marker.write_text(BUNDLE_SHA256)
man = json.loads((ROOT / "BUNDLE_MANIFEST.json").read_text())
bad = [k for k, v in man["files"].items() if sha256(ROOT / k) != v]
assert not bad, f"extracted files differ from the bundle manifest: {bad[:5]}"
out = pathlib.Path(DRIVE_DIR) / "outputs"
out.mkdir(parents=True, exist_ok=True)
if not (ROOT / "outputs").is_symlink():
    (ROOT / "outputs").symlink_to(out, target_is_directory=True)
print(f"bundle verified: {len(man['files'])} files; outputs -> {out}")
'''

ENV = '''# Exact locked versions (Python 3.12.13) in an isolated venv; CUDA libraries come from tensorflow[and-cuda].
VENV = "/content/venv"
PY = f"{VENV}/bin/python"
ENVV = {**os.environ, "PYTHONPATH": str(ROOT), "TF_CPP_MIN_LOG_LEVEL": "1"}
def sh(cmd, **kw):
    print("$", cmd)
    subprocess.run(cmd, shell=True, check=True, **kw)
if not pathlib.Path(PY).exists():
    sh("pip -q install uv")
    sh(f"uv venv --python 3.12.13 {VENV}")
    sh(f"grep -v -E '^(appnope|pat_mm)==' {ROOT}/requirements.lock.txt > /content/req.txt")
    sh(f"uv pip install --python {PY} -r /content/req.txt 'tensorflow[and-cuda]==2.21.0'")
sh(f"{PY} -c \\"import tensorflow as tf; g = tf.config.list_physical_devices('GPU'); print('TF', tf.__version__, g); assert g, 'TensorFlow sees no GPU'\\"", env=ENVV)
sh(f"{PY} -c \\"from pat_mm.runner import env_info; print(env_info())\\"", env=ENVV, cwd=ROOT)
'''

TESTS = '''if RUN_TESTS:
    sh(f"{PY} -m pytest -q -p no:cacheprovider tests", env=ENVV, cwd=ROOT)
'''

SELECT = '''# Arms for this run: GPU-heavy arms + PAT-M/L probes + the reference arms their contrasts are paired with.
SEL_CODE = """
import json
from pat_mm.config import load_config
from pat_mm.arms import resolve_arms
ref = ["l2_tab__lr", "l2_tab__hgb", "l2_tab_l7size__hgb"]
arms = resolve_arms(load_config("experiment_gpu.yaml"))
print(json.dumps(ref + [a.name for a in arms if (a.heavy or a.pat_size in ("M", "L")) and a.name not in ref]))
"""
SEL = json.loads(subprocess.run([PY, "-c", SEL_CODE], cwd=ROOT, env=ENVV, capture_output=True, text=True, check=True).stdout)
RUN_ARMS = ARMS or SEL
assert set(RUN_ARMS) <= set(SEL), f"not GPU-run arms: {set(RUN_ARMS) - set(SEL)}"
BASE = [PY, "scripts/03_run_experiments.py", "--config", "experiment_gpu.yaml", "--run-name", RUN_NAME]
print(len(RUN_ARMS), RUN_ARMS)

# Dry run: writes/verifies the manifest (refuses a resume with different science), plans jobs, trains nothing.
sh(" ".join(BASE + ["--dry-run", "--arms", *RUN_ARMS]) + " 2>&1 | grep -v '  skip '", env=ENVV, cwd=ROOT)
DIG_CODE = f"""
import json; from pat_mm import provenance as pv
m = pv.read_json("outputs/{RUN_NAME}/manifest.json")
print(json.dumps({{"digests": {{k: pv.digest(m[k]) for k in {list(EXPECTED_SAME_AS_V3)}}}, "env": m["numerical_env"]}}))
"""
got = json.loads(subprocess.run([PY, "-c", DIG_CODE], cwd=ROOT, env=ENVV, capture_output=True, text=True, check=True).stdout)
diff = {k: v for k, v in got["digests"].items() if v != EXPECTED_SAME_AS_V3[k]}
print("numerical env:", got["env"])
assert not diff, f"manifest differs from scientific_main_v3 in {sorted(diff)}: NOT training"
print("identical to scientific_main_v3: " + ", ".join(EXPECTED_SAME_AS_V3))
'''

TRAIN = '''# Training (resumable). Streams the runner output and appends it to a session log on Drive.
import time
log = pathlib.Path(DRIVE_DIR) / "outputs" / f"{RUN_NAME}.session.log"
cmd = BASE + ["--max-hours", str(MAX_HOURS), "--arms", *RUN_ARMS]
with open(log, "a") as f:
    f.write(f"=== {time.strftime('%F %T')} session start: {' '.join(cmd[1:])}\\n")
    p = subprocess.Popen(cmd, cwd=ROOT, env=ENVV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if "  skip " in line:
            continue
        print(line, end="")
        f.write(line); f.flush()
    rc = p.wait()
    f.write(f"=== {time.strftime('%F %T')} training exit code {rc}\\n")
print("training exit code", rc)
'''

STATUS = '''# Progress: re-plans against the manifest and counts validated completed jobs (trains nothing).
sh(" ".join(BASE + ["--dry-run", "--arms", *SEL]) + " 2>&1 | grep 'planned jobs'", env=ENVV, cwd=ROOT)
'''

MD_AFTER = """## After a session

* Progress lives on Drive: `outputs/scientific_gpu_v1/logs/{runner.log, jobs.jsonl, resource.csv, failures.jsonl}`.
* The run is **not finished** until the status cell reports `to run: 0` for all GPU-run arms.
* Final inference (10,000 bootstrap replicates) is run on the Mac after downloading the run folder from Drive.
  Use `scripts/04_make_report.py --run-name scientific_gpu_v1 --n-boot 10000 ...` and
  `scripts/10_runs_summary.py`. Any report on an incomplete run is provisional.
"""

nb = nbf.v4.new_notebook()
nb.cells = [nbf.v4.new_markdown_cell(MD_INTRO), nbf.v4.new_code_cell(PARAMS), nbf.v4.new_code_cell(MOUNT),
            nbf.v4.new_code_cell(EXTRACT), nbf.v4.new_code_cell(ENV), nbf.v4.new_code_cell(TESTS),
            nbf.v4.new_code_cell(SELECT), nbf.v4.new_code_cell(TRAIN), nbf.v4.new_code_cell(STATUS),
            nbf.v4.new_markdown_cell(MD_AFTER)]
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU",
               "colab": {"provenance": [], "gpuType": "T4"}}
out = ROOT / "notebooks" / "06_colab_gpu_run.ipynb"
nbf.write(nb, out)
print(out, "bundle", bundle_sha[:12])
