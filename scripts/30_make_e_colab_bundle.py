"""Build the Colab bundles and notebook for plan E (scripts/29_exploratory_e.py). Supersedes scripts/28 and notebook 09.

Two zips: the data bundle (NHANES files, 2011-12 minutes for the E3 scaler, stored predictions of the 11 gate arms, PAT-S / PAT-L
embedding caches; 1.9 GB) and the code bundle (code, configs, tests, plans, and the 2011-12 tables and predictions for E7; small). The data bundle is rebuilt only if a data file
changed, so a code or plan change needs one small upload. The code zip replaces any older code inside the data zip.
Fits and encodes nothing. Run `scripts/29_exploratory_e.py --phase check` first.

    PYTHONPATH=. .venv/bin/python scripts/30_make_e_colab_bundle.py   # -> outputs/colab_bundle/pat_mm_plan_e_*.zip, notebooks/12_*
"""
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import nbformat as nbf
import numpy as np
import pandas as pd

from pat_mm import exploratory_d as D
from pat_mm import exploratory_e as X
from pat_mm.paths import OUTPUTS, ROOT
from pat_mm.models.tabular import apply_calibrator
from pat_mm.provenance import sha256_file

RUN = {"v3": "outputs/scientific_main_v3", "gpu": "outputs/scientific_gpu_v1_merged"}
CACHE = {"S": OUTPUTS / "scientific_main_v3/cache/emb", "L": OUTPUTS / "scientific_gpu_v1_b/cache/emb"}
PLAN = "docs/EXPLORATORY_PLAN_E_COMBINED_RUNS_2026-12-23.md"
OUT, CODE_ZIP = (OUTPUTS / "colab_bundle" / f"pat_mm_plan_e_{k}.zip" for k in ("bundle", "code_v3"))
TV = "outputs/temporal_2011_v1_gpu"
CODE_DIRS = ["pat_mm", "scripts", "configs", "tests", "docs", TV]
is_code = lambda arc: arc.startswith(tuple(f"{d}/" for d in CODE_DIRS)) or arc in ("requirements.lock.txt", "pyproject.toml")
INCLUDE = [("pat_mm", "**/*.py"), ("scripts", "*.py"), ("configs", "*.yaml"), ("tests", "*.py"), ("weights", "PAT-*_21k_weights.h5"),
           ("data_raw/nhanes_2013", "*"), ("data_proc/dataset", "*"), (f"{RUN['v3']}/splits", "*"), (f"{RUN['gpu']}/splits", "*")]
INCLUDE += [(f"{TV}/data/dev", "*"), (f"{TV}/data/val", "*"), (f"{TV}/data", "LOCKED_val_labels_true.parquet"),
            *((f"{TV}/preds", f"main__depression__{an}.parquet") for an in ("l2_tab__lr", "l3_tab_act__lr"))]
INCLUDE += [(f"{RUN[r]}/preds/{t}/{arm}", "*") for t in D.TASKS for r, arm in X.STORED.values()]
SINGLE = [X.STORED_C, "requirements.lock.txt", "pyproject.toml", "data_proc/mims_2013.npz", "data_proc/temporal_2011/mims_2011.npz",
          "data_raw/nhanes_2011/DEMO_G.xpt", PLAN, "docs/EXPLORATORY_PLAN_D_BASELINE_LADDER_2026-12-23.md",
          *(f"{RUN[r]}/{f}" for r in RUN for f in ("config_snapshot.yaml", "manifest.json"))]

LOGS = {"v3": OUTPUTS / "scientific_main_v3/logs/fits", "gpu": OUTPUTS / "scientific_gpu_v1_b/logs/fits"}


def stored_C(run, task, arm):
    """C selected in the main run for the 25 folds. The logged calibration must turn the stored raw predictions into the stored calibrated ones,
    which ties each log to the predictions used in the paper."""
    out = []
    for r in range(5):
        for f in range(5):
            m = json.loads((LOGS[run] / task / arm / f"r{r}_f{f}.json").read_text())
            p = pd.read_parquet(ROOT / RUN[run] / "preds" / task / arm / f"r{r}_f{f}.parquet")
            if m["grid"] != X.GRIDS["published"] or m["selected_C"] not in m["grid"] or (m["scope"]["repeat"], m["scope"]["outer_fold"]) != (r, f):
                raise SystemExit(f"unexpected fit log: {task}/{arm} r{r} f{f}")
            if np.abs(apply_calibrator(p.p_raw.to_numpy(), m["calibrator"]) - p.p_cal.to_numpy()).max() > 1e-6:
                raise SystemExit(f"log and predictions do not belong together: {task}/{arm} r{r} f{f}")
            out.append(m["selected_C"])
    return out


(ROOT / X.STORED_C).write_text(json.dumps({"note": "C selected in the main run, folds in order r0 f0, r0 f1, ... r4 f4 (scripts/30)",
                                           "C": {t: {arm: stored_C(run, t, arm) for run, arm in X.STORED.values()} for t in D.TASKS}}, indent=1))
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
                files[f"cache_e/emb/{p.name}"] = p
    print(f"PAT-{size}: {n} embedding files")
    if n < 500:                                   # 5 tasks x 25 outer folds x (outer + 3 inner scopes)
        raise SystemExit("embedding cache incomplete")
with ThreadPoolExecutor(4) as ex:
    hashes = dict(zip(files, ex.map(sha256_file, files.values())))


def write_zip(path, arcs):
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as zf:
        for arc in arcs:
            p = files[arc]
            zf.write(p, arc, compress_type=zipfile.ZIP_STORED if p.suffix in (".npy", ".npz", ".h5", ".parquet") else zipfile.ZIP_DEFLATED)
        zf.writestr("BUNDLE_MANIFEST.json", json.dumps({"created": time.strftime("%Y-%m-%d %H:%M:%S"), "plan_sha256": hashes[PLAN],
                                                        "files": {k: hashes[k] for k in arcs}}, indent=1, sort_keys=True))
    tmp.replace(path)


def data_zip_is_current():
    if not OUT.exists():
        return False
    with zipfile.ZipFile(OUT) as zf:
        old = json.loads(zf.read("BUNDLE_MANIFEST.json"))["files"]
    return {k: v for k, v in old.items() if not is_code(k)} == {k: v for k, v in hashes.items() if not is_code(k)}


if data_zip_is_current():
    print("data bundle unchanged")
else:
    write_zip(OUT, [k for k in files if not is_code(k)])
write_zip(CODE_ZIP, [k for k in files if is_code(k)])
digest = {}
for p in (OUT, CODE_ZIP):
    digest[p.name] = sha256_file(p)
    p.with_suffix(".zip.sha256").write_text(f"{digest[p.name]}  {p.name}\n")
    print(p.name, round(p.stat().st_size / 1e6, 1), "MB", digest[p.name])

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb = nbf.v4.new_notebook()
nb.cells = [md(f"""# Colab run: exploratory plan E (all remaining runs)

Plan: `{PLAN}` (frozen, amendments 1 to 3). **Exploratory, post hoc.** Replaces notebooks 10 and 11.

| Part | What it runs |
|---|---|
| E1 | baseline ladder, from age + sex to all 57 variables |
| E2 | the same models with a wider penalty grid |
| E3 | pretraining controls: untrained PAT-L (5 seeds) and PCA (two scalings) |
| E4 | wear time alone, and on top of the 57 variables |
| E5 | all 57 variables + activity, with a separate penalty for each block |
| E6 | plan C residualisation with the wider penalty grid (depression) |
| E7 | 2011-12 check with and without the three blood metals (depression) |

**Before running**
1. Upload `{CODE_ZIP.name}` ({CODE_ZIP.stat().st_size / 1e6:.0f} MB) from `outputs/colab_bundle/` to `MyDrive/pat_mm_plan_e/`. The data file `{OUT.name}`
   ({OUT.stat().st_size / 1e9:.1f} GB) is unchanged: keep the copy that is already there. Results go to a new folder, `exploratory_e_v3`.
2. Choose a **T4 GPU** runtime. Only step 3 uses the GPU (about 10 minutes).
3. *Run All* and approve the Drive mount. Step 4 fits two real folds first and prints the expected total time.

**If the session drops, or to save GPU units:** run all cells again, on a GPU or CPU runtime. Finished encoders and folds are kept on Drive and
skipped. After step 3 has printed `encode ok`, a CPU runtime is enough. More CPU cores and RAM make it faster, because more jobs run side by side."""),
    md("## 1. Unpack and verify"),
    code(f'''DRIVE = "/content/drive/MyDrive/pat_mm_plan_e"
SHA256 = {json.dumps(digest, indent=4)}      # data first, then code
GB_PER_JOB = 5         # jobs run side by side only if RAM and cores allow'''),
    code('''import glob, hashlib, json, os, pathlib, shutil, subprocess, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from google.colab import drive
drive.mount("/content/drive")
ROOT, DRV = pathlib.Path("/content/PAT_multimodal"), pathlib.Path(DRIVE)
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
DATA_ZIP, CODE_ZIP = SHA256
MARK = pathlib.Path("/content/.plan_e_data_sha256")
def check(name):
    assert (DRV / name).exists(), f"upload {name} to {DRV}"
    assert sha256(DRV / name) == SHA256[name], f"{name}: wrong, old or partly uploaded file"
def unpack(name):
    """Extract and compare every file with the manifest inside the zip. Code inside the data zip is ignored."""
    with zipfile.ZipFile(DRV / name) as z:
        want = {k: v for k, v in json.loads(z.read("BUNDLE_MANIFEST.json"))["files"].items() if name == CODE_ZIP or not is_code(k)}
        z.extractall(ROOT, want)
    assert not [k for k, v in want.items() if sha256(ROOT / k) != v], f"{name}: files differ from the manifest"
    return len(want)
CODE_DIRS = %r
is_code = lambda k: k.startswith(tuple(d + "/" for d in CODE_DIRS)) or k in ("requirements.lock.txt", "pyproject.toml")
check(CODE_ZIP)
if not (MARK.exists() and MARK.read_text() == SHA256[DATA_ZIP]):
    check(DATA_ZIP); shutil.rmtree(ROOT, ignore_errors=True)
    print("data files verified:", unpack(DATA_ZIP)); MARK.write_text(SHA256[DATA_ZIP])
for d in CODE_DIRS: shutil.rmtree(ROOT / d, ignore_errors=True)
print("code files verified:", unpack(CODE_ZIP))
OUT = DRV / "exploratory_e_v3"; OUT.mkdir(exist_ok=True)
GPU = subprocess.run("nvidia-smi -L", shell=True, capture_output=True).returncode == 0
print("GPU:", GPU)''' % (CODE_DIRS,)),
    md("## 2. Install the locked versions and run the tests"),
    code('''PY = "/content/venv/bin/python"
def sh(c, env=None): print("$", c); subprocess.run(c, shell=True, check=True, cwd=ROOT, env=env)
if not pathlib.Path(PY).exists():
    sh("pip -q install uv && uv venv --python 3.12.13 /content/venv")
    sh("grep -v -E '^(appnope|pat_mm)==' requirements.lock.txt > /content/req.txt")
    sh(f"uv pip install --python {PY} -r /content/req.txt" + (" 'tensorflow[and-cuda]==2.21.0'" if GPU else ""))
BASE = {**os.environ, "PYTHONPATH": str(ROOT), "TF_CPP_MIN_LOG_LEVEL": "2"}
CPU_ENV = {**BASE, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
NV = sorted(glob.glob("/content/venv/lib/python3*/site-packages/nvidia/*/lib"))
GPU_ENV = {**BASE, "NVIDIA_TF32_OVERRIDE": "0", "LD_LIBRARY_PATH": ":".join(NV + [os.environ.get("LD_LIBRARY_PATH", "")]).rstrip(":")}
sh(f"{PY} -m pytest -q -p no:cacheprovider tests/test_exploratory_e.py tests/test_exploratory_d.py tests/test_exploratory_c.py tests/test_cv_metrics.py", CPU_ENV)
ARGS = ["--out", str(OUT), "--cache-s", str(ROOT / "cache_e/emb"), "--cache-l", str(ROOT / "cache_e/emb")]
RUN = [PY, "scripts/29_exploratory_e.py"]
ENC = %r''' % (X.ENCODERS,)),
    md("## 3. Encode with PAT-L, untrained PAT-L and PCA (GPU, about 10 minutes)"),
    code('''if any(not (OUT / "emb" / f"{n}.npz").exists() for n in ENC):
    assert GPU, "this step needs a GPU runtime (T4)"
    subprocess.run([PY, "-c", "import tensorflow as tf; assert tf.config.list_physical_devices('GPU'), 'TensorFlow sees no GPU'"], env=GPU_ENV, check=True)
subprocess.run([*RUN, "--phase", "encode", *ARGS], cwd=ROOT, env=GPU_ENV if GPU else CPU_ENV, check=True)'''),
    md("""## 4. Fit (CPU)
**4a. Pilot:** first the two folds that stopped notebooks 10 and 11, then one fold of each long part. All are kept and reused. This checks that the stored models are
reproduced and measures the speed. If a fold is not reproduced, the cell stops here, before the long parts."""),
    code('''TASKS = ["depression", "ssri", "benzo", "sleep_disorder", "sleep_abnormal"]
ram = int(open("/proc/meminfo").readline().split()[1]) / 1e6
N_PAR = max(1, min(os.cpu_count(), int(ram // GB_PER_JOB)))
print(f"{ram:.0f} GB RAM, {os.cpu_count()} cores -> {N_PAR} job(s) at a time")
FOLDS, T0 = OUT / "folds", time.time()
for task, r, f in (("depression", "2", "2"), ("benzo", "1", "1")):
    subprocess.run([*RUN, "--phase", "fit", "--part", "ladder", "--tasks", task, "--repeats", r, "--folds", f, *ARGS], cwd=ROOT, env=CPU_ENV, check=True)
print("==> the two folds that stopped notebooks 10 and 11 are now reproduced")
for part in ("ladder", "block"):
    subprocess.run([*RUN, "--phase", "fit", "--part", part, "--tasks", "depression", "--repeats", "0", "--folds", "0", *ARGS], cwd=ROOT, env=CPU_ENV, check=True)
    sec = float((FOLDS / f"{part}_depression_r0_f0.sec").read_text())
    print(f"==> expected time for '{part}': {sec:.0f} s x 125 folds / {N_PAR} job(s) = {sec * 125 / N_PAR / 3600:.1f} h (finished folds are skipped)")'''),
    md("**4b. The short parts:** 2011-12 check, wear time, pretraining controls, then gate G3 for each task."),
    code('''def fit(job):
    part, task, reps = job
    lf = OUT / f"fit_{part}_{task}_r{reps[0]}.log"
    with open(lf, "a") as f:
        rc = subprocess.run([*RUN, "--phase", "fit", "--part", part, "--tasks", task, "--repeats", *reps, *ARGS], cwd=ROOT, env=CPU_ENV,
                            stdout=f, stderr=subprocess.STDOUT).returncode
    n = len(list(FOLDS.glob(f"{part}_*.pkl")))
    print(f"{time.strftime('%H:%M:%S')} {part} {n}/{25 * len(PART_TASKS(part))} folds | {task} repeats {reps} exit {rc} | {(time.time() - T0) / 60:.0f} min | {lf.read_text().splitlines()[-1]}", flush=True)
    return rc
PART_TASKS = lambda part: ["depression"] if part == "resid" else TASKS
def run_part(part):
    with ThreadPoolExecutor(N_PAR) as ex:
        rcs = list(ex.map(fit, [(part, t, r) for t in PART_TASKS(part) for r in (["0", "1", "2"], ["3", "4"])]))
    assert not any(rcs), f"a {part} job stopped: see fit_{part}_*.log on Drive. Run all again to resume; do not loosen a gate"
subprocess.run([*RUN, "--phase", "metals", *ARGS], cwd=ROOT, env=CPU_ENV, check=True)
run_part("wear"); run_part("controls")
subprocess.run([*RUN, "--phase", "gate3", *ARGS], cwd=ROOT, env=CPU_ENV, check=True)'''),
    md("**4c. The long parts:** ladder with both penalty grids, plan C residualisation, two penalties. Keep the browser tab open."),
    code('''run_part("ladder"); run_part("resid"); run_part("block")          # each job prints a line when it ends, fold by fold progress is in fit_*.log on Drive'''),
    md("## 5. Tables with 10,000 bootstrap replicates"),
    code('''subprocess.run([*RUN, "--phase", "eval", "--n-boot", "10000", "--jobs", str(N_PAR), *ARGS], cwd=ROOT, env=CPU_ENV, check=True)
import pandas as pd
pd.set_option("display.width", 250, "display.max_columns", 40)
show = lambda f, q=None: display((pd.read_csv(OUT / f"{f}.csv").query(q) if q else pd.read_csv(OUT / f"{f}.csv")).round(4))
show("E1_increments", "task == 'depression'"); show("E2_label_comparison", "label_changed")
show("G3_scaler_gate"); show("E3_encoder_check"); show("E3_contrasts", "grid == 'published'")
show("E4_wear", "grid == 'published'"); show("E5_contrasts"); show("E6_change"); show("E6_did"); show("E7_metals")
z = pathlib.Path(shutil.make_archive(str(DRV / f"exploratory_e_v3_{time.strftime('%Y%m%d_%H%M')}"), "zip", root_dir=DRV, base_dir=OUT.name))
print("zip on Drive:", z, round(z.stat().st_size / 1e6), "MB"); drive.flush_and_unmount()'''),
    md("Download the `exploratory_e_v3_*.zip` file from Drive and tell Claude where it is.")]
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "colab": {"provenance": []}, "accelerator": "GPU"}
nbf.write(nb, ROOT / "notebooks" / "12_colab_plan_e_v3.ipynb")
print("wrote notebooks/12_colab_plan_e_v3.ipynb")
