# Supplementary material (anonymised for double-blind review)

Code, analysis plans, log and stored results for the submission on Pretrained Actigraphy Transformer (PAT) embeddings and
health covariates in NHANES 2013–14. The results tables and figures of the paper can be rebuilt from this archive in about
a minute, without fitting a model.

This archive holds what is needed to check the paper. The complete repository, with all stored predictions, notebooks and
trained-model logs, will be released publicly on GitHub upon acceptance. It is not linked here to keep the review
double-blind.

## 1. Quick check

Python 3.12. Run everything from this folder.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements_statistics.txt      # small: no TensorFlow, no data download
export PYTHONPATH=.

.venv/bin/python scripts/32_paper_v2_tables.py             # stored results -> paper_v2/tables/
.venv/bin/python scripts/33_paper_v2_figures.py            # stored results -> paper_v2/figures/
.venv/bin/python scripts/31_paper_v2_numbers.py --n-boot 1000   # stored predictions -> AUROCs, contrasts, intervals
```

- `paper_v2/tables/` and `paper_v2/figures/` already hold the versions used in the paper. Scripts 32 and 33 overwrite them;
  the tables should come out identical.
- Script 31 recomputes the statistics from participant-level predictions. With fewer than 10,000 bootstrap replicates it
  writes separate files marked `PROVISIONAL` to `outputs/paper_v2/`. Point estimates are then the same as in the paper and
  intervals differ slightly. `--n-boot 10000` reproduces the paper and overwrites the stored files. With `--jobs 5` on an
  8-core laptop, 1,000 replicates took 40 seconds and 10,000 took under 5 minutes.
- `SHA256SUMS` lists the checksum of every file.

## 2. Where to find each analysis

| Paper | Plan (`docs/`) | Code | Stored results (`outputs/`) |
|---|---|---|---|
| Main benchmark: tasks, models, splits, five primary contrasts | `configs/experiment.yaml`, `configs/experiment_gpu.yaml` | `scripts/03`, `04`; `pat_mm/arms.py`, `runner.py`, `metrics.py`, `report.py` | `scientific_main_v3/`, `scientific_gpu_v1_merged/` |
| Labelling rule, PAT-L vs handcrafted features, decision curves | plan A (`EXPLORATORY_PLAN_AB_…`) | `scripts/13`; `pat_mm/exploratory.py` | recomputed by script 31: `paper_v2/` |
| Removing covariate information, decoding covariates (first penalty grid) | plan C (`EXPLORATORY_PLAN_C_…`) | `scripts/21`; `pat_mm/exploratory_c.py` | `exploratory_c_v1/` |
| Extended penalty grid, covariate steps, controls without pretraining, separate penalties, wear variables, blood metals | plan E (`EXPLORATORY_PLAN_E_…`) | `scripts/29`; `pat_mm/exploratory_d.py`, `exploratory_e.py` | `exploratory_e_v3/` |
| NHANES 2011–12 | `TEMPORAL_VALIDATION_PLAN_…` and `…_ADDENDUM_…` | `scripts/15`, `16`, `17`; `pat_mm/temporal.py` | `temporal_2011_v1_gpu/` |
| Contrast of the decoded-covariate models | none | `scripts/25`, section Q | `review_contrasts_v1/` |
| All numbers, tables and figures of the paper | – | `scripts/31`, `32`, `33` | `paper_v2/` |

Plan D was absorbed by plan E and never run on its own. Part A6 of plan A was run but is not reported in the paper; it is
not in this archive.

**The record.** `docs/IMPLEMENTATION_LOG.md` is the full working log and `docs/SPEC_DEVIATIONS.md` lists deviations and
amendments. Both are unedited, so they also name files that are only in the complete repository. "The user" in them is an
author of this paper. The checksums of the plans when they were fixed or amended are in the log and in the `plan_sha256.txt`
files. The code checksums that the fitting runs stored (`manifest.json`, `provenance*.json`) match the code in this
archive; scripts 25 and 31, which fit nothing, were extended after some of their sections had been run.

## 3. Names used in the files

| In the files | In the paper |
|---|---|
| `HAND`, `l3_act__lr` | 46 handcrafted activity features |
| `PAT_S`, `PAT_M`, `PAT_L`, `l4_probe_*` | frozen PAT embeddings with logistic regression |
| `l5_ft_*`, `l6_stack_S`, `l7_mm_S` | fine-tuned PAT, stack, fusion model |
| `L2`, `l2_tab__lr`, `l2_tab__hgb` | all 57 covariates, with logistic regression or boosted trees |
| `step` 0 to 6 | covariate steps: 0 = activity alone, 1 = age and sex, 6 = all 57 covariates |
| grid `published`, `wide` | first grid, extended grid |
| `benzo`, `ssri`, `sleep_disorder`, `sleep_abnormal` | the four secondary tasks |
| label "evidence", "uncertain", "no demonstrated …" | the rule in Section 5 of the paper |

## 4. Folders

```
configs/     features, cohort, tasks, models, contrasts, seeds
pat_mm/      library: data preparation, features, labels, models, cross-validation, statistics
scripts/     the scripts named above; 00 and 01 download the data and build the dataset
tests/       leakage, label, feature, model and statistics tests
docs/        analysis plans with their amendments, log, deviations
outputs/     splits, result tables, and the predictions that script 31 reads
data_proc/   outcome labels, survey design variables and cohort counts, derived from public NHANES files
paper_v2/    tables and figures as used in the paper
paper/       one table (list of covariates) that script 32 copies; it is made from the full dataset
```

The `.pkl` files in `outputs/exploratory_e_v3/folds/` are pandas tables written by `scripts/29`. Only the depression folds
that script 31 reads are included.

## 5. Tests and full pipeline

```bash
.venv/bin/pip install -r requirements.txt                  # full environment, with TensorFlow
.venv/bin/python -m pytest tests                           # tests that need downloaded data or weights are skipped
```

Refitting the models needs the public data and the released PAT weights:

```bash
.venv/bin/python scripts/00_download_all.py                # NHANES 2013–14 (CDC), minute-level data (PhysioNet), PAT weights
.venv/bin/python scripts/01_build_dataset.py --rebuild --rebuild-actigraphy
.venv/bin/python scripts/03_run_experiments.py --config experiment.yaml --run-name my_run --dry-run     # lists the jobs
```

The options of scripts 15 to 29 are described at the top of each file. They expect the outputs of the main runs, including
cached PAT embeddings, which are too large for this archive.

Computers used:

| Part | Computer |
|---|---|
| Main logistic-regression models, frozen PAT-S | Apple M3 laptop, 8 cores, 16 GB, CPU only; under 4 hours |
| Frozen PAT-M and PAT-L, fine-tuned PAT-S and PAT-M, boosted trees, stack, fusion | Google Colab, T4 GPU, standard memory; several sessions |
| Fine-tuned PAT-L | Google Colab, L4 GPU, High-RAM (it ran out of memory on a T4) |
| Removing covariate information, first penalty grid | Google Colab, CPU only; about 2 hours |
| NHANES 2011–12 | Google Colab, T4 GPU, High-RAM |
| Extended penalty grid, covariate steps, controls without pretraining | Google Colab, T4 GPU, High-RAM |

## 6. Data and licences

- **Data.** NHANES is public and de-identified (CDC/NCHS). The minute-level files are the copy by Koffman and Muschelli on
  PhysioNet (doi:10.13026/d7sw-f662, CC0). Raw data are not included. Users of NHANES agree not to try to identify
  participants.
- **PAT.** Architecture by Ruan et al. (CC BY 4.0). Their released weights are downloaded by script 00, not included.
- **This code.** MIT licence, see `LICENSE`. Third-party material: `THIRD_PARTY_NOTICES.md`.
