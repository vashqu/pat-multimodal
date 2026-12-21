# Third-party notices

This repository's own code is MIT-licensed (see `LICENSE`). It builds on the third-party work listed below.
Nothing in this file is legal advice. Check each source's current terms before redistributing data or weights.

## 1. Pretrained Actigraphy Transformer (PAT)

- **Source:** https://github.com/njacobsonlab/Pretrained-Actigraphy-Transformer
- **Authors:** Franklin Y. Ruan, Aiwei Zhang, Jenny Y. Oh, SouYoung Jin, Nicholas C. Jacobson
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/
- **Paper:** "A Foundation Model for Wearable Movement Data in Mental Health Research," *IEEE Journal of
  Biomedical and Health Informatics* (2026), doi:10.1109/JBHI.2026.3694809. Preprint: arXiv:2411.15240.

**What we use and how it was changed** (CC BY 4.0 §3(a)(1)(B) requires changes to be indicated):

| Material | Where | Changes |
|---|---|---|
| PAT encoder architecture (patch embedding, fixed sin/cos positional encoding, transformer blocks) | `pat_mm/models/pat_keras.py` | Re-implemented in Keras 3 from the authors' notebooks. The topology is kept identical so the released `.h5` weights load, and it is verified numerically (≤ 2e-5) by the parity tests in `tests/`. Added: a staged fine-tuning schedule, nested validation, token outputs for fusion, and fold-scoped preprocessing. |
| Pretrained weights, Set B (`PAT-{S,M,L}_21k_weights.h5`) | downloaded by `pat_mm/data/download.py` into `weights/` | Not modified. **Not redistributed** in this repository. The upstream README states no separate terms for the weights. |
| Downstream task definitions (depression, SSRI, benzodiazepine, sleep disorder, sleep abnormality) | `configs/experiment.yaml`, `pat_mm/data/labels.py` | Taken from the paper's Table II. The medication labels add an ascertainment rule (an unidentified drug is not a negative). |
| Tutorial notebooks (self-supervised pretraining; fine-tuning) and demo arrays | used locally for wiring checks (`scripts/05_repro_tutorial.py`) | **Not redistributed.** Obtain them from the upstream repository. |

## 2. NHANES 2013–2014 (CDC / NCHS)

- **Source:** https://wwwn.cdc.gov/nchs/nhanes/ (XPT files downloaded by `pat_mm/data/nhanes_io.py`)
- **Licence:** a U.S. Government work in the public domain.
- **Terms:** users must not attempt to identify any individual participant, and must not link the data to
  identify individuals.
- **Not redistributed** here.

## 3. Minute-level NHANES 2011–2014 actigraphy (PhysioNet)

- **Source:** https://physionet.org/content/minute-level-step-count-nhanes/1.0.2/ (doi:10.13026/d7sw-f662)
- **Authors:** Lily Koffman, John Muschelli
- **Licence:** Creative Commons Zero 1.0 Universal (CC0 1.0)
- **Cite:**
  - the dataset;
  - Koffman, Crainiceanu & Muschelli (2024), *MSSE*, doi:10.1249/MSS.0000000000003616;
  - Pollard et al. (2026), "PhysioNet as a global platform for biomedical research," *Nature Health*,
    doi:10.1038/s44360-026-00096-z.
- **Not redistributed** here.

## 4. Software dependencies

TensorFlow and Keras (Apache-2.0), scikit-learn (BSD-3-Clause), NumPy and SciPy (BSD-3-Clause), pandas
(BSD-3-Clause), PyArrow (Apache-2.0), PyYAML (MIT), h5py (BSD-3-Clause), matplotlib (PSF-based matplotlib
licence), tqdm (MPL-2.0/MIT), requests (Apache-2.0), pytest (MIT). Exact versions are in `requirements.lock.txt`.
