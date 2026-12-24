"""Anonymised supplementary ZIP for the TMLR submission -> outputs/submission/supplementary_material.zip.

Packs only core library code, standalone CLI scripts, configs, unit tests, and the splits/results/predictions needed to
reproduce every table, figure and statistic of the manuscript (no internal working docs, no notebooks, unified `paper/`
naming). All core `pat_mm/` modules are packed byte-for-byte intact; standalone runner scripts `13`, `15`–`17`, `21`, `29`
get a minimal guard so absent local `docs/` files never raise.
Stops if a file is missing, if any identifying, AI-assistant, draft-version or leftover text is found, or if the archive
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
NOT_USED = {"pat_mm/bench.py", "pat_mm/quick.py", "pat_mm/repro.py", "pat_mm/viz.py"}                     # local benchmarks / notebook helpers
SCRIPTS_RAW = ("00", "01", "03", "04", "25")
ARMS = {V3: ["l3_act__lr", "l2_tab__lr"],
        GPU: ["l4_probe_M__lr", "l4_probe_tab_M__lr", "l5_ft_S", "l5_ft_M", "l5_ft_L", "l2_tab__hgb", "l6_stack_S", "l7_mm_S"]}

PATTERNS = ["pat_mm/**/*.py", *(f"scripts/{s}_*.py" for s in SCRIPTS_RAW),
            "tests/*.py", "configs/experiment.yaml", "configs/experiment_gpu.yaml",
            "configs/features.yaml", "configs/smoke.yaml", "configs/plan_e_stored_C.json",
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


def replace_exact(src: str, pairs: list[tuple[str, str]], label: str) -> str:
    for old, new in pairs:
        assert old in src, f"missing in {label}: {old!r}"
        src = src.replace(old, new)
    return src


def standalone_runner_scripts() -> dict[str, bytes]:
    """Guard optional local `docs/` plan-hash lookups in scripts 13, 15-17, 21, 29 so they run standalone without docs/."""
    edits = {
        "scripts/13_exploratory_a.py": [
            ("Exploratory plan A (docs/EXPLORATORY_PLAN_AB_2026-12-21.md, frozen).", "Exploratory analyses A1-A5 (PAT-L contrasts, decision curves, operating points, subgroups, redundancy)."),
            ("--sections A1,A2,A3,A4,A5   (A6 is scripts/14_exploratory_a6.py)", "--sections A1,A2,A3,A4,A5"),
            ('"final": FINAL, "plan_sha256": sha(ROOT / "docs/EXPLORATORY_PLAN_AB_2026-12-21.md"),',
             '"final": FINAL, "plan_sha256": (sha(p) if (p := ROOT / "docs/EXPLORATORY_PLAN_AB_2026-12-21.md").exists() else None),'),
        ],
        "scripts/15_temporal_build.py": [
            ("Plan: docs/TEMPORAL_VALIDATION_PLAN_2011_2026-12-21.md. Outputs: outputs/temporal_2011_v1/{data,audit}/.",
             "Outputs: outputs/temporal_2011_v1/{data,audit}/."),
            ('"plan_sha256": pv.sha256_file(Path(__file__).resolve().parent.parent / "docs" /\n'
             '                                                "TEMPORAL_VALIDATION_PLAN_2011_2026-12-21.md"),',
             '"plan_sha256": (pv.sha256_file(p) if (p := Path(__file__).resolve().parent.parent / "docs" / "TEMPORAL_VALIDATION_PLAN_2011_2026-12-21.md").exists() else None),'),
        ],
        "scripts/16_temporal_fit.py": [
            ("Plan: docs/TEMPORAL_VALIDATION_PLAN_2011_2026-12-21.md. Reads ONLY masked validation labels (all 0 where",
             "Reads ONLY masked validation labels (all 0 where"),
            ('# PAT-L: docs/TEMPORAL_VALIDATION_ADDENDUM_PATL_2026-12-21.md', '# PAT-L exploratory arms'),
            ('# set by notebooks/07_colab_tv1.ipynb (addendum §3)', '# optional GPU guard'),
            ('"plan_sha256": pv.sha256_file(ROOT / "docs" / "TEMPORAL_VALIDATION_PLAN_2011_2026-12-21.md"),\n'
             '        "addendum_patl_sha256": pv.sha256_file(ROOT / "docs" / "TEMPORAL_VALIDATION_ADDENDUM_PATL_2026-12-21.md"),',
             '"plan_sha256": (pv.sha256_file(p) if (p := ROOT / "docs" / "TEMPORAL_VALIDATION_PLAN_2011_2026-12-21.md").exists() else None),\n'
             '        "addendum_patl_sha256": (pv.sha256_file(p) if (p := ROOT / "docs" / "TEMPORAL_VALIDATION_ADDENDUM_PATL_2026-12-21.md").exists() else None),'),
        ],
        "scripts/17_temporal_eval.py": [
            ("Plan: docs/TEMPORAL_VALIDATION_PLAN_2011_2026-12-21.md. Outputs: outputs/temporal_2011_v1/TV1_*.csv + provenance.",
             "Outputs: outputs/temporal_2011_v1/TV1_*.csv + provenance."),
            ("# PAT-L addendum (docs/TEMPORAL_VALIDATION_ADDENDUM_PATL_2026-12-21.md), exploratory", "# PAT-L exploratory arms"),
            ('"plan_sha256": pv.sha256_file(ROOT / "docs" / "TEMPORAL_VALIDATION_PLAN_2011_2026-12-21.md"),\n'
             '        "addendum_patl_sha256": pv.sha256_file(ROOT / "docs" / "TEMPORAL_VALIDATION_ADDENDUM_PATL_2026-12-21.md"),',
             '"plan_sha256": (pv.sha256_file(p) if (p := ROOT / "docs" / "TEMPORAL_VALIDATION_PLAN_2011_2026-12-21.md").exists() else None),\n'
             '        "addendum_patl_sha256": (pv.sha256_file(p) if (p := ROOT / "docs" / "TEMPORAL_VALIDATION_ADDENDUM_PATL_2026-12-21.md").exists() else None),'),
        ],
        "scripts/21_exploratory_c.py": [
            ("Exploratory plan C (docs/EXPLORATORY_PLAN_C_REDUNDANCY_2026-12-21.md, frozen + amendment 2). EXPLORATORY.",
             "Exploratory covariate decoding and linear residualisation (depression cohort)."),
            ('if sha(PLAN) != PLAN_SHA:\n    raise SystemExit(f"stop: plan hash {sha(PLAN)} != frozen {PLAN_SHA}")',
             'if PLAN.exists() and sha(PLAN) != PLAN_SHA:\n    raise SystemExit(f"stop: plan hash {sha(PLAN)} != frozen {PLAN_SHA}")'),
            ('"plan": str(PLAN.relative_to(ROOT)), "plan_sha256": PLAN_SHA,',
             '"plan": (str(PLAN.relative_to(ROOT)) if PLAN.exists() else None), "plan_sha256": (PLAN_SHA if PLAN.exists() else None),'),
        ],
        "scripts/29_exploratory_e.py": [
            ("Exploratory plan E runner (docs/EXPLORATORY_PLAN_E_COMBINED_RUNS_2026-12-23.md). Runs on Colab.",
             "Exploratory runner: covariate ladder, extended penalty grid, pretraining controls, wear totals, separate penalties, extended-grid residualisation, blood metals."),
            ('VERSION = hashlib.sha256("".join(sha(ROOT / p) for p in [*CODE, PLAN.relative_to(ROOT)]).encode()).hexdigest()',
             '_PLAN_SHA = sha(PLAN) if PLAN.exists() else "7df4712dfd2c2ea48fe722fc248eaebcdd29f5e435ca530b0b379699e2fc848a"\n'
             'VERSION = hashlib.sha256(("".join(sha(ROOT / p) for p in CODE) + _PLAN_SHA).encode()).hexdigest()'),
            ('"plan_sha256": sha(PLAN),', '"plan_sha256": (sha(PLAN) if PLAN.exists() else None),'),
        ],
    }
    return {rel: replace_exact((ROOT / rel).read_text(encoding="utf-8"), pairs, rel).encode("utf-8") for rel, pairs in edits.items()}


def unified_paper_scripts() -> dict[str, bytes]:
    """Rewrite the three manuscript-reproduction scripts to use unified `paper/` and `outputs/paper/` paths in the zip."""
    s31 = replace_exact((ROOT / "scripts/31_paper_v2_numbers.py").read_text(encoding="utf-8"), [
        ("Numbers for version 2 of the paper (paper_v2/).", "Numbers for the manuscript (paper/)."),
        ("scripts/31_paper_v2_numbers.py", "scripts/31_paper_numbers.py"),
        ('OUT = OUTPUTS / "paper_v2"', 'OUT = OUTPUTS / "paper"'),
    ], "script 31")
    s32 = replace_exact((ROOT / "scripts/32_paper_v2_tables.py").read_text(encoding="utf-8"), [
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
    ], "script 32")
    s33 = replace_exact((ROOT / "scripts/33_paper_v2_figures.py").read_text(encoding="utf-8"), [
        ("Figures of paper version 2 -> paper_v2/figures/", "Figures of the manuscript -> paper/figures/"),
        ("scripts/33_paper_v2_figures.py", "scripts/33_paper_figures.py"),
        ('("paper_v2", "exploratory_e_v3"', '("paper", "exploratory_e_v3"'),
        ('OUT = ROOT / "paper_v2" / "figures"', 'OUT = ROOT / "paper" / "figures"'),
    ], "script 33")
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

    files.update(standalone_runner_scripts())
    files.update(unified_paper_scripts())

    # Cleaned metadata / notices for the standalone zip
    tp = replace_exact((ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8"), [
        ("| Tutorial notebooks (self-supervised pretraining; fine-tuning) and demo arrays | used locally for wiring checks (`scripts/05_repro_tutorial.py`) | **Not redistributed.** Obtain them from the upstream repository. |\n", ""),
        ("Exact versions are in `requirements.lock.txt`.", "Exact versions are in `requirements.txt`."),
    ], "THIRD_PARTY_NOTICES.md")
    files["THIRD_PARTY_NOTICES.md"] = tp.encode("utf-8")
    pp = replace_exact((ROOT / "pyproject.toml").read_text(encoding="utf-8"), [
        ("(full lock: requirements.lock.txt)", "(full lock: requirements.txt)"),
    ], "pyproject.toml")
    files["pyproject.toml"] = pp.encode("utf-8")

    # Strip dead local-only references from two unhashed files (keeps all 22 hashed pat_mm/ modules untouched)
    files["pat_mm/__init__.py"] = replace_exact(files["pat_mm/__init__.py"].decode("utf-8"), [
        ("pat_mm.bench               PAT-S/M/L speed + memory benchmark (subprocess isolated)\n", ""),
    ], "pat_mm/__init__.py").encode("utf-8")
    files["tests/test_scientific_validity.py"] = replace_exact(files["tests/test_scientific_validity.py"].decode("utf-8"), [
        (
            "after its contract passed (2026-11-12 remediation; see docs/RESOLUTION_LEDGER.md). Where an API changed, the test was\n"
            "adapted to the explicit v2 interface with its substantive assertion preserved (v1 copy:\n"
            "outputs/scientific_audit/baseline_pre_implementation/test_scientific_validity_v1.py). Real artifacts are optional on a",
            "after its contract passed. Real artifacts are optional on a",
        ),
    ], "tests/test_scientific_validity.py").encode("utf-8")

    for name in ("README.md", "LICENSE"):
        files[name] = (ROOT / "paper_v2" / "supplement" / name).read_bytes()

    lock = (ROOT / "requirements.lock.txt").read_text().splitlines()
    # Strip project editable pin and macOS-only appnope so requirements.txt installs cleanly on Linux too
    pins = [x for x in lock if not x.startswith(("pat_mm", "appnope=="))]
    files["requirements.txt"] = ("\n".join(pins) + "\n").encode()
    files["requirements_statistics.txt"] = ("\n".join(x for x in pins if x.split("==")[0] in LIGHT) + "\n").encode()
    return files


def forbidden_terms():
    """Identity terms (read from local git/licence so this script names nobody), internal/AI cues, and draft/leftover names."""
    git = lambda k: subprocess.run(["git", "config", k], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    holder = re.search(r"Copyright \(c\) \d+ (.+)", (ROOT / "LICENSE").read_text()).group(1)
    mail = git("user.email")
    parts = [ROOT.home().name, git("user.name"), mail, *re.split(r"[@._+-]", mail.split("@")[0]), *holder.split()]
    return sorted({t.lower() for t in parts if len(t) >= 4}) + [
        "/users/", "@gmail", "/home/",
        "opus_5", "claude", "gemini", "chatgpt", "openai", "anthropic", "fable",
        "the user", "user decision", "pasted by", "red todo", "i deleted it", "my first bundle",
        "dataviz skill", "palette validator", "do not loosen",
        "paper_v2", "paper version 2", "version 2 of", "version 1", "plan_e_v3", "26_make_review_tables",
        "requirements.lock.txt", "scripts/05_", "scripts/10_", "scripts/14_", "notebooks 10", "the mac",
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
