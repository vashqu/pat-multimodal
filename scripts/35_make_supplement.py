"""Anonymised supplementary ZIP for the TMLR submission -> outputs/submission/supplementary_material.zip.

Packs only code, notebooks, configs, tests, and the splits/results/predictions needed to reproduce every table, figure
and statistic of the manuscript (no internal working logs, no superseded notebooks, and unified `paper/` naming with no
draft/version suffixes).
Stops if a file is missing, if any identifying, internal-workflow or versioned-draft text is found, or if the archive
exceeds 95 MB.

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
NOT_USED = {"pat_mm/repro.py"}                                                                            # local tutorial-wiring helper only
SCRIPTS = ("00", "01", "03", "04", "13", "15", "16", "17", "21", "25", "29")
NOTEBOOKS_RAW = ("01_data_overview.ipynb", "02_baselines_interactive.ipynb", "03_pat_benchmark.ipynb",
                 "04_pat_arms.ipynb", "05_results.ipynb", "06_colab_gpu_run.ipynb")
NOTEBOOKS_CLEANED = {
    "notebooks/07_colab_tv1.ipynb": "notebooks/07_colab_tv1.ipynb",
    "notebooks/08_colab_plan_c.ipynb": "notebooks/08_colab_plan_c.ipynb",
    "notebooks/12_colab_plan_e_v3.ipynb": "notebooks/12_colab_plan_e.ipynb",
}
ARMS = {V3: ["l3_act__lr", "l2_tab__lr"],
        GPU: ["l4_probe_M__lr", "l4_probe_tab_M__lr", "l5_ft_S", "l5_ft_M", "l5_ft_L", "l2_tab__hgb", "l6_stack_S", "l7_mm_S"]}

PATTERNS = ["pat_mm/**/*.py", *(f"scripts/{s}_*.py" for s in SCRIPTS), *(f"notebooks/{n}" for n in NOTEBOOKS_RAW),
            "tests/*.py", "configs/experiment.yaml", "configs/experiment_gpu.yaml",
            "configs/features.yaml", "configs/smoke.yaml", "configs/plan_e_stored_C.json", "pyproject.toml", "THIRD_PARTY_NOTICES.md",
            f"{E}/*.csv", f"{E}/*.json", f"{E}/folds/ladder_depression_*.pkl", f"{E}/folds/resid_depression_*.pkl",
            f"{C}/*.csv", f"{C}/provenance.json", f"{C}/audit/G2_refit_reproduction.csv",
            f"{TV}/TV1_*.csv", f"{TV}/provenance_eval.json", f"{TV}/audit/*.json", f"{TV}/audit/*.csv",
            "outputs/review_contrasts_v1/Q_decoded_gap.csv", "outputs/review_contrasts_v1/provenance_Q.json",
            *(f"{r}/{p}" for r in (V3, GPU) for p in ("splits/*", "manifest.json", "config_snapshot.yaml", "env.json",
                                                      "report/contrasts__mean-within-fold__common__p_cal.csv", "report/ladder__mean-within-fold__common__p_cal.csv")),
            f"{GPU}/MERGE_PROVENANCE.json", *(f"{r}/preds/*/{a}/*.parquet" for r, arms in ARMS.items() for a in arms),
            "data_proc/dataset/labels.parquet", "data_proc/dataset/survey_design_full.parquet", "data_proc/dataset/cohort_flow.csv"]

LIGHT = {"numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "pyarrow", "pyyaml", "psutil", "requests"}  # enough for scripts 31 to 33

sha = lambda b: hashlib.sha256(b).hexdigest()


def unified_paper_scripts():
    """Rewrite the three manuscript-reproduction scripts to use unified `paper/` and `outputs/paper/` paths in the zip."""
    s31 = (ROOT / "scripts/31_paper_v2_numbers.py").read_text(encoding="utf-8")
    for old, new in (
        ("Numbers for version 2 of the paper (paper_v2/).", "Numbers for the manuscript (paper/)."),
        ("scripts/31_paper_v2_numbers.py", "scripts/31_paper_numbers.py"),
        ('OUT = OUTPUTS / "paper_v2"', 'OUT = OUTPUTS / "paper"'),
    ):
        assert old in s31, f"missing in script 31: {old}"
        s31 = s31.replace(old, new)

    s32 = (ROOT / "scripts/32_paper_v2_tables.py").read_text(encoding="utf-8")
    for old, new in (
        ("LaTeX tables of paper version 2 -> paper_v2/tables/.", "LaTeX tables of the manuscript -> paper/tables/."),
        ("outputs/paper_v2/ (scripts/31_paper_v2_numbers.py)", "outputs/paper/ (scripts/31_paper_numbers.py)"),
        ("scripts/32_paper_v2_tables.py", "scripts/32_paper_tables.py"),
        ('("paper_v2", "exploratory_e_v3"', '("paper", "exploratory_e_v3"'),
        ('T = ROOT / "paper_v2" / "tables"', 'T = ROOT / "paper" / "tables"'),
        (
            '# ------------------------------------------------------------------------------------------------ covariate list: unchanged from version 1\n'
            'shutil.copyfile(ROOT / "paper" / "tables" / "tab_covariates.tex", T / "tab_covariates.tex")',
            '# ------------------------------------------------------------------------------------------------ covariate list: pre-built from the full dataset\n'
            'assert (T / "tab_covariates.tex").exists(), "tab_covariates.tex missing in paper/tables/"',
        ),
    ):
        assert old in s32, f"missing in script 32: {old}"
        s32 = s32.replace(old, new)

    s33 = (ROOT / "scripts/33_paper_v2_figures.py").read_text(encoding="utf-8")
    for old, new in (
        ("Figures of paper version 2 -> paper_v2/figures/", "Figures of the manuscript -> paper/figures/"),
        ("scripts/33_paper_v2_figures.py", "scripts/33_paper_figures.py"),
        ('("paper_v2", "exploratory_e_v3"', '("paper", "exploratory_e_v3"'),
        ('OUT = ROOT / "paper_v2" / "figures"', 'OUT = ROOT / "paper" / "figures"'),
    ):
        assert old in s33, f"missing in script 33: {old}"
        s33 = s33.replace(old, new)

    return {
        "scripts/31_paper_numbers.py": s31.encode("utf-8"),
        "scripts/32_paper_tables.py": s32.encode("utf-8"),
        "scripts/33_paper_figures.py": s33.encode("utf-8"),
    }


def collect():
    files = {}
    for pat in PATTERNS:
        hits = [p for p in sorted(ROOT.glob(pat)) if p.is_file() and "__pycache__" not in p.parts and p.name != ".DS_Store" and "PROVISIONAL" not in p.name]
        if not hits:
            raise SystemExit(f"nothing matched {pat}")
        files.update({str(p.relative_to(ROOT)): p.read_bytes() for p in hits if str(p.relative_to(ROOT)) not in NOT_USED})

    # Unified paper tables & figures (paper/tables/, paper/figures/) and outputs (outputs/paper/)
    for p in sorted((ROOT / "paper_v2" / "tables").glob("*.tex")):
        txt = p.read_text(encoding="utf-8")
        txt = txt.replace("scripts/32_paper_v2_tables.py", "scripts/32_paper_tables.py")
        txt = txt.replace("scripts/26_make_review_tables.py", "scripts/32_paper_tables.py")
        files[f"paper/tables/{p.name}"] = txt.encode("utf-8")
    for p in sorted((ROOT / "paper_v2" / "figures").glob("*.pdf")):
        files[f"paper/figures/{p.name}"] = p.read_bytes()
    for pat in ("*.csv", "provenance_*.json", "cache/*.parquet"):
        for p in sorted((ROOT / "outputs" / "paper_v2").glob(pat)):
            if "PROVISIONAL" not in p.name:
                files[f"outputs/paper/{p.relative_to(ROOT / 'outputs' / 'paper_v2')}"] = p.read_bytes()

    files.update(unified_paper_scripts())

    # Clean "(v2)" from 01_data_overview.ipynb heading and pack submission README, LICENSE, and cleaned Colab notebooks
    files["notebooks/01_data_overview.ipynb"] = files["notebooks/01_data_overview.ipynb"].replace(b"Data overview (v2)", b"Data overview")
    for name in ("README.md", "LICENSE"):
        files[name] = (ROOT / "paper_v2" / "supplement" / name).read_bytes()
    for src, dst in NOTEBOOKS_CLEANED.items():
        files[dst] = (ROOT / "paper_v2" / "supplement" / src).read_bytes()

    lock = (ROOT / "requirements.lock.txt").read_text().splitlines()
    pins = [x for x in lock if not x.startswith("pat_mm")]                                                # this project itself, used from the folder
    files["requirements.txt"] = ("\n".join(pins) + "\n").encode()
    files["requirements_statistics.txt"] = ("\n".join(x for x in pins if x.split("==")[0] in LIGHT) + "\n").encode()
    return files


def forbidden_terms():
    """Identity terms (read from local git/licence so this script names nobody), internal/AI cues, and draft-version names."""
    git = lambda k: subprocess.run(["git", "config", k], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    holder = re.search(r"Copyright \(c\) \d+ (.+)", (ROOT / "LICENSE").read_text()).group(1)
    mail = git("user.email")
    parts = [ROOT.home().name, git("user.name"), mail, *re.split(r"[@._+-]", mail.split("@")[0]), *holder.split()]
    return sorted({t.lower() for t in parts if len(t) >= 4}) + [
        "/users/", "@gmail", "/home/",
        "opus_5", "claude", "gemini", "chatgpt", "openai", "anthropic", "fable",
        "the user", "user decision", "pasted by", "red todo", "i deleted it", "my first bundle",
        "paper_v2", "paper version 2", "version 2 of", "version 1", "plan_e_v3", "26_make_review_tables",
    ]


def scan(files, terms):
    bad = []
    for name, raw in files.items():
        blobs = [name.encode(), raw]
        if name.endswith(".npz"):
            blobs += [zipfile.ZipFile(io.BytesIO(raw)).read(n) for n in zipfile.ZipFile(io.BytesIO(raw)).namelist()]
        if any(t.encode() in b.lower() for b in blobs for t in terms):
            bad.append(name)
    return bad


files, terms = collect(), forbidden_terms()
if bad := scan(files, terms):
    raise SystemExit(f"forbidden text in: {bad}")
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
print(f"{len(files)} files, {sum(map(len, files.values())) / 1e6:.1f} MB unpacked, {size:.1f} MB zipped, {len(terms)} forbidden terms, none found")
print(sha(OUT.read_bytes()), OUT.relative_to(ROOT))
