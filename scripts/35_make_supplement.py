"""Anonymised supplementary ZIP for the submission of paper version 2 -> outputs/submission/supplementary_material.zip.

Copies files as they are, from the explicit list below; fits nothing. README.md and the anonymised LICENSE come from paper_v2/supplement/, and the
two requirements files are made from requirements.lock.txt.
Stops if a file is missing, if a name, user name, e-mail address or home folder is found in any file, if a plan does not have the hash recorded
when it was fixed, or if the archive is larger than the 100 MB that TMLR accepts.

    PYTHONPATH=. .venv/bin/python scripts/35_make_supplement.py
"""
import hashlib
import io
import re
import subprocess
import zipfile

from pat_mm.paths import OUTPUTS, ROOT

OUT = OUTPUTS / "submission" / "supplementary_material.zip"
TOP = "supplementary_material"
V3, GPU, E, C, TV = (f"outputs/{d}" for d in ("scientific_main_v3", "scientific_gpu_v1_merged", "exploratory_e_v3", "exploratory_c_v1", "temporal_2011_v1_gpu"))
NOT_USED = {"pat_mm/bench.py", "pat_mm/quick.py", "pat_mm/repro.py", "pat_mm/viz.py"}                      # benchmarks, notebook helpers
SCRIPTS = ("00", "01", "03", "04", "13", "15", "16", "17", "21", "25", "29", "31", "32", "33")
PLANS = ["EXPLORATORY_PLAN_AB_2026-12-21.md", "EXPLORATORY_PLAN_C_REDUNDANCY_2026-12-21.md", "EXPLORATORY_PLAN_E_COMBINED_RUNS_2026-12-23.md",
         "TEMPORAL_VALIDATION_PLAN_2011_2026-12-21.md", "TEMPORAL_VALIDATION_ADDENDUM_PATL_2026-12-21.md"]  # sha256 recorded when fixed
ARMS = {V3: ["l3_act__lr", "l2_tab__lr"],
        GPU: ["l4_probe_M__lr", "l4_probe_tab_M__lr", "l5_ft_S", "l5_ft_M", "l5_ft_L", "l2_tab__hgb", "l6_stack_S", "l7_mm_S"]}

PATTERNS = ["pat_mm/**/*.py", *(f"scripts/{s}_*.py" for s in SCRIPTS), "tests/*.py", "configs/experiment.yaml", "configs/experiment_gpu.yaml",
            "configs/features.yaml", "configs/smoke.yaml", "configs/plan_e_stored_C.json", "pyproject.toml", "THIRD_PARTY_NOTICES.md",
            *(f"docs/{p}" for p in PLANS), "docs/EXPLORATORY_PLAN_D_BASELINE_LADDER_2026-12-23.md",
            "docs/SPEC_DEVIATIONS.md", "docs/IMPLEMENTATION_LOG.md",
            "paper/tables/tab_covariates.tex", "paper_v2/tables/*.tex", "paper_v2/figures/*.pdf",
            "outputs/paper_v2/*.csv", "outputs/paper_v2/provenance_*.json", "outputs/paper_v2/cache/*.parquet",
            f"{E}/*.csv", f"{E}/*.json", f"{E}/folds/ladder_depression_*.pkl", f"{E}/folds/resid_depression_*.pkl",
            f"{C}/*.csv", f"{C}/provenance.json", f"{C}/audit/G2_*.csv", f"{C}/audit/plan_sha256.txt",
            f"{TV}/TV1_*.csv", f"{TV}/provenance_eval.json", f"{TV}/audit/*.json", f"{TV}/audit/*.csv", f"{TV}/audit/*plan_sha256.txt", f"{TV}/audit/addendum_*.txt",
            "outputs/review_contrasts_v1/Q_decoded_gap.csv", "outputs/review_contrasts_v1/provenance_Q.json",
            *(f"{r}/{p}" for r in (V3, GPU) for p in ("splits/*", "manifest.json", "config_snapshot.yaml", "env.json",
                                                      "report/contrasts__mean-within-fold__common__p_cal.csv", "report/ladder__mean-within-fold__common__p_cal.csv")),
            f"{GPU}/MERGE_PROVENANCE.json", *(f"{r}/preds/*/{a}/*.parquet" for r, arms in ARMS.items() for a in arms),
            "data_proc/dataset/labels.parquet", "data_proc/dataset/survey_design_full.parquet", "data_proc/dataset/cohort_flow.csv"]

LIGHT = {"numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "pyarrow", "pyyaml", "psutil", "requests"}  # enough for scripts 31 to 33

sha = lambda b: hashlib.sha256(b).hexdigest()


def collect():
    files = {}
    for pat in PATTERNS:
        hits = [p for p in sorted(ROOT.glob(pat)) if p.is_file() and "__pycache__" not in p.parts and p.name != ".DS_Store" and "PROVISIONAL" not in p.name]
        if not hits:
            raise SystemExit(f"nothing matched {pat}")
        files.update({str(p.relative_to(ROOT)): p.read_bytes() for p in hits if str(p.relative_to(ROOT)) not in NOT_USED})
    for name in ("README.md", "LICENSE"):
        files[name] = (ROOT / "paper_v2" / "supplement" / name).read_bytes()
    lock = (ROOT / "requirements.lock.txt").read_text().splitlines()
    pins = [x for x in lock if not x.startswith("pat_mm")]                                                # this project itself, used from the folder
    files["requirements.txt"] = ("\n".join(pins) + "\n").encode()
    files["requirements_statistics.txt"] = ("\n".join(x for x in pins if x.split("==")[0] in LIGHT) + "\n").encode()
    return files


def identity_terms():
    """Terms are read from the machine and the licence, so that this script names nobody."""
    git = lambda k: subprocess.run(["git", "config", k], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    holder = re.search(r"Copyright \(c\) \d+ (.+)", (ROOT / "LICENSE").read_text()).group(1)
    mail = git("user.email")
    parts = [ROOT.home().name, git("user.name"), mail, *re.split(r"[@._+-]", mail.split("@")[0]), *holder.split()]
    return sorted({t.lower() for t in parts if len(t) >= 4}) + ["/users/", "@gmail", "/home/"]


def scan(files, terms):
    bad = []
    for name, raw in files.items():
        blobs = [name.encode(), raw]
        if name.endswith(".npz"):
            blobs += [zipfile.ZipFile(io.BytesIO(raw)).read(n) for n in zipfile.ZipFile(io.BytesIO(raw)).namelist()]
        if any(t.encode() in b.lower() for b in blobs for t in terms):
            bad.append(name)
    return bad


files, terms = collect(), identity_terms()
if bad := scan(files, terms):
    raise SystemExit(f"identifying text in: {bad}")
record = files["docs/IMPLEMENTATION_LOG.md"].decode() + files[f"{TV}/audit/plan_sha256.txt"].decode()
if changed := [p for p in PLANS if sha(files[f"docs/{p}"]) not in record]:
    raise SystemExit(f"plan differs from the hash in the log: {changed}")
files["SHA256SUMS"] = "".join(f"{sha(b)}  {n}\n" for n, b in sorted(files.items())).encode()

OUT.parent.mkdir(parents=True, exist_ok=True)
tmp = OUT.with_suffix(".tmp")
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
    for name, raw in sorted(files.items()):                                                              # fixed date, no owner, no folder metadata
        info = zipfile.ZipInfo(f"{TOP}/{name}", (2026, 1, 1, 0, 0, 0))
        info.compress_type, info.create_system, info.external_attr = zipfile.ZIP_DEFLATED, 3, 0o644 << 16
        zf.writestr(info, raw)
size = tmp.stat().st_size / 1e6
if size > 95:
    raise SystemExit(f"{size:.1f} MB: too large for the submission")
tmp.replace(OUT)
print(f"{len(files)} files, {sum(map(len, files.values())) / 1e6:.1f} MB unpacked, {size:.1f} MB zipped, {len(terms)} identity terms, none found")
print(sha(OUT.read_bytes()), OUT.relative_to(ROOT))
