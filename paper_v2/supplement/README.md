# Supplementary material (anonymised for double-blind review)

Code, configuration files, unit tests, cross-validation splits, result tables and stored predictions for the TMLR
submission on Pretrained Actigraphy Transformer (PAT) embeddings versus a broad covariate set in NHANES 2013–14. All
20 results tables (`scripts/32`), all 7 figures (`scripts/33`) and the main performance, contrast, decision-curve,
residualisation, survey-design and antidepressant statistics (`scripts/31`) can be reproduced directly from this archive
without refitting models. Dataset-level descriptive counts (such as covariate missingness and raw wear statistics) and
per-fold fine-tuning logs require building the dataset or running the full pipeline from raw data.

The complete repository will be released publicly on GitHub upon acceptance; it is not linked here to preserve
double-blind review.

## 1. Quick verification (tables, figures, numbers)

Python 3.12. Run all commands from this directory:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements_statistics.txt      # lightweight: no TensorFlow, no data download
export PYTHONPATH=.

.venv/bin/python scripts/32_paper_tables.py                # stored results -> paper/tables/ (20 tables)
.venv/bin/python scripts/33_paper_figures.py               # stored results -> paper/figures/ (7 figures)
.venv/bin/python scripts/31_paper_numbers.py --n-boot 1000 # stored predictions -> AUROCs, contrasts, CIs
```

- `paper/tables/` and `paper/figures/` already contain the exact versions compiled into the manuscript. Running scripts
  32 and 33 overwrites them; all generated tables match byte-for-byte.
- Script 31 recomputes the main statistics from participant-level predictions. With `--n-boot < 10000` it writes
  separate files marked `PROVISIONAL` to `outputs/paper/` (identical point estimates, slightly noisier intervals).
  Passing `--n-boot 10000` reproduces the exact stored files (under 5 minutes with `--jobs 5` on an 8-core CPU).
- `SHA256SUMS` lists the SHA256 checksum of every file in this archive.

## 2. Mapping to manuscript sections

| Manuscript section | Code | Stored outputs (`outputs/`) |
|---|---|---|
| Main benchmark: tasks, models, splits, five primary contrasts (Sections 3–6, Appendices C–D, I–K, O) | `scripts/03`, `04`; `pat_mm/arms.py`, `runner.py`, `metrics.py`, `report.py` | `scientific_main_v3/`, `scientific_gpu_v1_merged/` |
| PAT-L vs handcrafted, decision curves, survey design, antidepressant sensitivity (Sections 6.1–6.2, Appendices J–K, M) | `scripts/13`, `31`; `pat_mm/exploratory.py` | `paper/` |
| Covariate decoding & linear residualisation, first penalty grid (Sections 6.3–6.4, Appendix H) | `scripts/21`, `25`; `pat_mm/exploratory_c.py` | `exploratory_c_v1/`, `review_contrasts_v1/` |
| Six-step covariate ladder, extended penalty grid, pretraining controls, separate penalties, wear totals, extended-grid residualisation, blood metals (Sections 6.1–6.5, Appendices E–H, L, N) | `scripts/29`; `pat_mm/exploratory_d.py`, `exploratory_e.py` | `exploratory_e_v3/` |
| Temporal check in NHANES 2011–12 (Section 6.5, Appendix N) | `scripts/15`, `16`, `17`; `pat_mm/temporal.py` | `temporal_2011_v1_gpu/` |
| Manuscript numbers, 20 tables and 7 figures | `scripts/31`, `32`, `33` | `paper/` |

## 3. Naming conventions in files

| In code / CSVs | In the manuscript |
|---|---|
| `HAND`, `l3_act__lr` | 46 handcrafted activity features |
| `PAT_S`, `PAT_M`, `PAT_L`, `l4_probe_*` | frozen PAT embeddings with ridge logistic regression |
| `l5_ft_*`, `l6_stack_S`, `l7_mm_S` | staged fine-tuning (PAT-L: 24/25 head-only), stack, bottleneck fusion |
| `L2`, `l2_tab__lr`, `l2_tab__hgb` | all 57 covariates, logistic regression or boosted trees |
| `step` 0 to 6 | covariate steps (0 = activity alone, 1 = age & sex, 6 = all 57 covariates) |
| grid `published`, `wide` | first penalty grid, extended penalty grid |
| `benzo`, `ssri`, `sleep_disorder`, `sleep_abnormal` | the four secondary outcomes |

## 4. Folder layout & provenance notes

```
pat_mm/      library: data prep, actigraphy features, labels, models, CV splits, inference & calibration
scripts/     pipeline, analysis and manuscript-reproduction scripts (00, 01, 03, 04, 13, 15–17, 21, 25, 29, 31–33)
configs/     feature dictionary, cohort rules, tasks, models, contrasts and stored penalties
tests/       leakage, label, feature, model and statistical-inference unit tests
outputs/     CV splits, result tables, provenance metadata and predictions read by scripts 31–33
data_proc/   derived outcome labels, survey design frame and cohort flow counts (public NHANES)
paper/       exact LaTeX tables and PDF figures compiled into the manuscript
```

- **Provenance digests:** Every module under `pat_mm/` that carries a recorded `code_sha256` in `manifest.json` or
  `provenance*.json` (22 of 31 files) matches its recorded digest byte-for-byte. (The remaining 9 utility/configuration
  files were not hashed.) Hash-locked config/source comments and provenance JSONs preserve their original internal file
  references untouched.
- **What runs directly on this archive:** Only `scripts/31`–`33` and `pytest tests` run directly on the files included
  here. Re-running `scripts/03`, `04`, `13`, `15`–`17`, `21`, `25` or `29` requires first downloading raw data and
  rebuilding the full dataset, cached embeddings and run directories (`scripts/00`–`03`). In `scripts/13`, `15`–`17`,
  `21` and `29`, the hash check on the internal analysis-plan files (not included in this archive) was made optional so
  those scripts do not fail on missing `docs/` files if re-run from scratch.

## 5. Unit tests & full pipeline

```bash
.venv/bin/pip install -r requirements.txt                  # full environment including TensorFlow
.venv/bin/python -m pytest tests                           # tests requiring raw data or weights are skipped
```

Refitting models from scratch requires downloading the public NHANES/PhysioNet files and released PAT weights:

```bash
.venv/bin/python scripts/00_download_all.py                # NHANES (CDC), minute-level data (PhysioNet), PAT weights
.venv/bin/python scripts/01_build_dataset.py --rebuild --rebuild-actigraphy
.venv/bin/python scripts/03_run_experiments.py --config experiment.yaml --run-name my_run --dry-run
```

## 6. Data and licences

- **Data.** NHANES is public and de-identified (CDC/NCHS). Minute-level actigraphy files are from Koffman & Muschelli on
  PhysioNet (doi:10.13026/d7sw-f662, CC0). Raw data are not redistributed here. Users of NHANES agree not to attempt to
  identify participants.
- **PAT.** Architecture by Ruan et al. (CC BY 4.0). Released weights are downloaded by `scripts/00_download_all.py`.
- **This code.** MIT licence (`LICENSE`); third-party attributions in `THIRD_PARTY_NOTICES.md`.
