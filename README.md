# PAT multimodal: does wrist actigraphy add predictive value beyond tabular health data?

A pre-specified, leakage-audited benchmark on **NHANES 2013–14**. It asks whether a week of wrist actigraphy adds
**predictive** value beyond NHANES tabular data (demographics, socioeconomic status, examination, laboratory and
questionnaire data). The actigraphy is used in several forms:
- hand-crafted features;
- the frozen [Pretrained Actigraphy Transformer (PAT)](https://github.com/njacobsonlab/Pretrained-Actigraphy-Transformer);
- fine-tuned PAT;
- stacking;
- a token-level multimodal encoder.

Outcomes: depression (PHQ-9 ≥ 10, primary) and the PAT paper's other downstream tasks (SSRI use, benzodiazepine
use, sleep disorder, abnormal sleep duration). A null result is an acceptable outcome. The point is to measure
the incremental value honestly, with uncertainty.

> **Status (2026-12-21).** All 5,050 scheduled training jobs have validated outputs. They come from two runs: a
> local CPU run (`scientific_main_v3`) and a Colab GPU run (`scientific_gpu_v1_merged`). Reports use 10,000
> bootstrap replicates. The results are **not peer-reviewed and not final**. Exploratory analyses were planned after
> the main results were read, and are labelled as exploratory. External validation has not yet been done.

## Main findings so far

The full numbers and caveats are in [`docs/FINDINGS_2026-12-21.md`](docs/FINDINGS_2026-12-21.md) and
[`docs/EXPLORATORY_A_RESULTS_2026-12-21.md`](docs/EXPLORATORY_A_RESULTS_2026-12-21.md).

- **Depression (primary):** *no demonstrated improvement* from actigraphy by any route, on top of the tabular model
  (five primary contrasts, every ΔAUROC within ±0.006, Holm p = 1.00). The tabular model alone reaches AUROC ≈ 0.77.
- **SSRI use and abnormal sleep:** *evidence of improvement*, about +0.02 AUROC, from simple additions (hand-crafted
  features or a frozen PAT probe with logistic regression). Complex fusion adds nothing beyond that.
- **Actigraphy alone:** PAT-L embeddings outrank hand-crafted features by about 0.03–0.04 AUROC (exploratory). Most
  of that advantage disappears once tabular data are included.
- **Fine-tuning PAT does not beat a frozen linear probe** in this setting.
- The signal that remains comes mainly from **diurnal timing and the sleep window**, not activity volume (exploratory).

Labels follow a fixed rule:
- **evidence of improvement**: the bootstrap CI excludes 0 *and* the corrected repeated-CV t-test gives p < 0.05;
- **uncertain**: only one of the two criteria holds;
- **no demonstrated improvement**: neither holds.

The rule was written before the exploratory analyses but after the main reports had been read (disclosed in the
findings document).

## Design

| Topic | Decision | Where |
|---|---|---|
| Cohort | adults with ≥ 600 valid minutes on ≥ 4 of days 2–8 (finite, non-negative MIMS; PAXPREDM ∈ {1,2}; no QC flag) | `pat_mm/data/actigraphy.py` |
| Labels | PHQ-9 ≥ 10 complete-case. Medication labels with ascertainment (an unidentified drug is not a negative). Sleep labels three-valued | `pat_mm/data/labels.py` |
| Leakage | per-task forbidden blocks *and* forbidden source files (including derived variables), enforced in the scheduler and in every fit | `configs/experiment.yaml`, `TaskView.check` |
| Preprocessing | everything learned is fitted inside the training fold: PAT scaler, embeddings, imputers, encoders, calibrators | `pat_mm/arms.py` |
| Comparison ladder | L0 age+sex → L1 +SES → L2 +tabular → L3 +hand-crafted actigraphy → L4 frozen PAT probe → L5 fine-tuned PAT → L6 stacking → L7 multimodal token encoder → L8 +Tier-C biomarkers | `configs/experiment.yaml` |
| Validation | repeated stratified 5-fold CV with identical folds for every arm (5 repeats for light arms, 1 for heavy arms) | `pat_mm/cv.py` |
| Estimand | pair-weighted mean of within-fold AUROCs per repeat, averaged over common complete repeats | `pat_mm/metrics.py` |
| Inference | paired participant bootstrap (10,000 replicates, conditional on fitted scores); Nadeau–Bengio corrected repeated-CV t-test; Holm on the primary family; Rao–Wu survey-weighted sensitivity | `pat_mm/metrics.py`, `pat_mm/report.py` |
| Reproducibility | immutable run manifests (a change to the science raises an error before any write); per-job sidecars with digests; resumable runs | `pat_mm/runner.py`, `pat_mm/provenance.py` |

The PAT encoder is re-implemented in Keras 3. It matches the authors' code numerically for S, M and L (≤ 2e-5;
see the parity tests) and loads their released weights. We use the **Set B (21k) weights**, which were pretrained
without the 2013–14 cohort.

## Repository layout

```
configs/    features.yaml (feature dictionary, NA codes, sources), experiment.yaml (cohort, tasks, arms, contrasts),
            experiment_gpu.yaml (Colab run), smoke.yaml, followup_mini.yaml
pat_mm/     data/ (download, NHANES I/O, actigraphy QC + features, labels, dataset)  models/ (tabular, PAT Keras,
            stacking, multimodal)  arms.py  cv.py  runner.py  metrics.py  report.py  exploratory.py  provenance.py
scripts/    00 download | 01 build dataset | 02 bench PAT | 03 run experiments | 04 report | 05 tutorial repro |
            07 validate rebuild | 08 L5 diagnostics | 09 L7 bench | 10 run summary | 11–12 Colab bundle/notebook |
            13–14 exploratory analyses
notebooks/  thin notebooks that import from pat_mm (overview, baselines, PAT arms, results, Colab GPU run)
tests/      scientific-validity contracts, remediation and regression tests
docs/       plan, audit resolution ledger, spec deviations, implementation log, findings
legacy/     original exploratory scripts (historical; not used by the pipeline)
```

Data, weights and outputs are **not** included in the repository (see `.gitignore`). They are downloaded or
regenerated by the scripts.

## Getting started

Requires Python 3.12. Tested with TensorFlow 2.21.0, Keras 3.15.1 and scikit-learn 1.9.1 (full lock in
`requirements.lock.txt`).

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.lock.txt && .venv/bin/pip install -e .

.venv/bin/python scripts/00_download_all.py              # NHANES 2013–14 XPT files, PhysioNet minute data, PAT weights
.venv/bin/python scripts/01_build_dataset.py --rebuild --rebuild-actigraphy
.venv/bin/python -m pytest tests -ra                      # all contracts (about 180 tests)

# end-to-end smoke test (toy schedules; the numbers are not results)
.venv/bin/python scripts/03_run_experiments.py --config smoke.yaml --run-name smoke --max-hours 2
.venv/bin/python scripts/04_make_report.py --run-name smoke --n-boot 500 --estimand mean-within-fold --repeats common
```

- **Full benchmark:** `configs/experiment.yaml`; commands and measured cost are in `docs/IMPLEMENTATION_LOG.md`.
- **Hardware:** light arms and PAT-S/M run on a laptop CPU (developed on an Apple M3). PAT-L fine-tuning and the L7
  arms need a GPU (`notebooks/06_colab_gpu_run.ipynb`).

## Known limitations

- **Cross-sectional design.** Questionnaires and medications precede the wearable week. These are prediction
  results, not causal or prospective-risk results.
- **A single survey cycle (2013–14).** No external validation yet.
- **The confidence intervals understate uncertainty.**
  - The participant bootstrap holds the fitted models fixed.
  - Heavy arms have one CV repeat.
  - There is no household identifier, so within-household correlation is not modelled.
- **Survey weights.** Survey-weighted results are conditional on the selected wearable cohort; they are not national estimates.
- **What "tabular" includes.** L2 includes DXA and laboratory measurements: this is "tabular information", not
  "cheap clinical data".
- **SSRI and benzodiazepine labels** may partly reflect medication effects on activity rather than the condition itself.

## Attribution and citation

This project builds on other people's work. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for licences.
If you use this repository, please cite it (see [`CITATION.cff`](CITATION.cff)) **and** the works below.

**Pretrained Actigraphy Transformer (PAT).** Architecture, pretrained weights and downstream task definitions
(CC BY 4.0):

> F. Y. Ruan, A. Zhang, J. Y. Oh, S. Jin and N. C. Jacobson, "A Foundation Model for Wearable Movement Data in
> Mental Health Research," *IEEE Journal of Biomedical and Health Informatics*, 2026.
> doi:[10.1109/JBHI.2026.3694809](https://doi.org/10.1109/JBHI.2026.3694809). Preprint: arXiv:2411.15240.
> Code and weights: https://github.com/njacobsonlab/Pretrained-Actigraphy-Transformer

**Minute-level actigraphy (PhysioNet, CC0 1.0):**

> Koffman, L., & Muschelli, J. (2026). Minute level step counts and physical activity data from the National Health
> and Nutrition Examination Survey (NHANES) 2011-2014 (version 1.0.2). PhysioNet. RRID:SCR_007345.
> https://doi.org/10.13026/d7sw-f662
>
> Koffman, L., Crainiceanu, C., & Muschelli, J. (2024). Comparing Step Counting Algorithms for High-Resolution Wrist
> Accelerometry Data in NHANES 2011-2014. *Medicine & Science in Sports & Exercise*. doi:10.1249/MSS.0000000000003616
>
> Pollard, T., Moody, B. E., Lehman, L., Gow, B., Fernandes, C., Xie, C., Johnson, A., Mark, R. G., & Heldt, T.
> (2026). PhysioNet as a global platform for biomedical research. *Nature Health*.
> https://doi.org/10.1038/s44360-026-00096-z

**NHANES (public domain, U.S. Government):**

> Centers for Disease Control and Prevention (CDC), National Center for Health Statistics (NCHS). National Health
> and Nutrition Examination Survey Data, 2013–2014. Hyattsville, MD: U.S. Department of Health and Human Services,
> Centers for Disease Control and Prevention. https://wwwn.cdc.gov/nchs/nhanes/

NHANES data users agree not to attempt to identify any individual participant.

**Methods used:**
- Nadeau & Bengio (2003), corrected resampled t-test, *Machine Learning* 52:239–281.
- Holm (1979), *Scandinavian Journal of Statistics* 6:65–70.
- Vickers & Elkin (2006), decision curve analysis, *Medical Decision Making* 26:565–574.
- Rao & Wu (1988), rescaling bootstrap for complex surveys, *JASA* 83:231–241.
- John et al. (2019), MIMS units, *Journal for the Measurement of Physical Behaviour* 2:268–281.
- scikit-learn (Pedregosa et al., 2011, *JMLR* 12:2825–2830).
- TensorFlow and Keras.

## Licence

Code in this repository: MIT (see [`LICENSE`](LICENSE)).
- The PAT-derived components remain under CC BY 4.0 with attribution to the original authors:
  - the encoder architecture in `pat_mm/models/pat_keras.py`;
  - the downstream task definitions.
- Data and weights are not redistributed here. They keep their own terms (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).
