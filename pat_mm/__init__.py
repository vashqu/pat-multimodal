"""pat_mm: PAT (Pretrained Actigraphy Transformer) + NHANES tabular multimodal prediction.

Layout
------
pat_mm.paths / config      project paths, YAML config loading (with `extends:` inheritance)
pat_mm.data.*              download, NHANES IO, feature/label builders, actigraphy, dataset assembly
pat_mm.models.*            tabular sklearn models, PAT (Keras) encoder / probe / fine-tune
pat_mm.arms                declarative comparison arms -> fit_predict
pat_mm.cv / metrics        repeated stratified folds, AUROC/AUPRC/Brier, paired bootstrap
pat_mm.runner              resumable experiment runner (time/resource logged)
pat_mm.bench               PAT-S/M/L speed + memory benchmark (subprocess isolated)
pat_mm.report              result aggregation, ladder tables, ensembles
pat_mm.utils.*             seeds, timing, resource monitor, logging
"""
__version__ = "0.1.0"
