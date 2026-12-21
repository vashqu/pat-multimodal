"""Generate the review notebooks. They contain NO logic of their own: every cell calls into the pat_mm package.
Re-run this script to regenerate (it overwrites notebooks/*.ipynb).
"""
import nbformat as nbf
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "notebooks"
OUT.mkdir(exist_ok=True)
HEAD = '''%load_ext autoreload
%autoreload 2
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
%matplotlib inline
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
from pat_mm import viz
from pat_mm.config import load_config
from pat_mm.paths import OUTPUTS
cfg = load_config("experiment.yaml")'''


def nb(name, cells):
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"display_name": "Python 3 (pat_mm .venv)", "language": "python", "name": "python3"}
    n.cells = [nbf.v4.new_markdown_cell(c[1]) if c[0] == "md" else nbf.v4.new_code_cell(c[1]) for c in cells]
    nbf.write(n, OUT / name)


nb("01_data_overview.ipynb", [
 ("md", "# 01 - Data overview (v2)\nPersisted, manifest-verified dataset: cohort rules (primary = known wear + QC), cohort flow, label "
        "ascertainment, availability REASONS (design vs unresolved vs observed), and actigraphy coverage. Logic lives in `pat_mm.data.*`."),
 ("code", HEAD + "\nfrom pat_mm.data.dataset import build_dataset, TaskView\nds = build_dataset(cfg)\nprint(len(ds), 'rows (complete week, any configured wear rule); primary rule:', ds.cohort_rule)"),
 ("md", "## Task cohorts (primary rule) and sensitivity rules"),
 ("code", "pd.DataFrame([TaskView(ds, n, dict(t, cohort_rule=r)).summary() for n, t in cfg['tasks'].items() for r in ['primary_qc', 'legacy', 'wake_qc']])"),
 ("code", "pd.read_csv('../data_proc/dataset/cohort_flow.csv').query(\"rule == 'primary_qc'\")"),
 ("md", "## Availability: any / all observed, and WHY a block is absent (adults)"),
 ("code", "adult = ds.tab.age >= 18\npd.DataFrame({b: ds.availability_reasons.loc[adult, b].astype(str).value_counts(normalize=True).round(3) for b in ds.blocks}).T.fillna(0)"),
 ("code", "viz.plot_availability(ds, min_age=18); plt.show()"),
 ("md", "## Actigraphy coverage and QC (features use valid minutes on valid days only)"),
 ("code", "ds.act_feats[['n_valid_days', 'frac_nonwear', 'frac_unknown_wear', 'frac_qc_flagged', 'sleep_n_eligible_windows', 'sleep_mainbout_n_windows']].describe().round(3)"),
 ("code", "viz.plot_mean_profile(ds); plt.show()\nviz.plot_week(ds.act_x[0], f'participant {ds.seqn[0]} (gaps = not known-wear)'); plt.show()"),
 ("md", "## Labels incl. ascertainment (unknown drug identity is NOT a negative)"),
 ("code", "ds.labels.loc[adult, ['depression', 'ssri_use', 'benzo_use', 'ssri_use_unknown_as_negative', 'sleep_disorder', 'sleep_abnormal', 'n_unidentified']].describe().loc[['count', 'mean']].T.round(4)"),
])

nb("02_baselines_interactive.ipynb", [
 ("md", "# 02 - Baseline ladder, interactive\nSame arms, scopes, nested tuning, calibration and leakage guards as the runner (`pat_mm.quick.quick_cv`). "
        "AUROC = mean-within-fold estimand. Paired comparisons use `metrics.compare_cv` (participants resampled with all their fold predictions; conditional CI)."),
 ("code", HEAD + "\nfrom pat_mm.data.dataset import build_dataset\nfrom pat_mm.quick import quick_cv\nfrom pat_mm import metrics\nds = build_dataset(cfg)"),
 ("code", "TASK = 'depression'\nARMS = ['l0_demo__lr', 'l1_ses__lr', 'l2_tab__lr', 'l2_tab__hgb', 'l3_tab_act__lr']\nN_REPEATS = 1"),
 ("code", "res, preds, infos = quick_cv(ds, cfg, TASK, ARMS, n_repeats=N_REPEATS)\nres"),
 ("md", "## Paired difference vs L2 LR (same folds and participants)"),
 ("code", "ref = preds[preds.arm == 'l2_tab__lr']\nrows = []\nfor a in ARMS:\n    if a == 'l2_tab__lr':\n        continue\n    c = metrics.compare_cv(preds[preds.arm == a], ref, n_boot=500)\n    rows.append({'arm': a, 'd_auroc': c['d_auroc'], 'lo': c['d_auroc_lo'], 'hi': c['d_auroc_hi'], 'd_brier': c['d_brier']})\npd.DataFrame(rows).round(4)"),
])

nb("03_pat_benchmark.ipynb", [
 ("md", "# 03 - PAT-S/M/L speed and memory on this machine\nEach configuration runs in its own subprocess with a memory kill-switch; swap/available-RAM telemetry is best-effort (None when the OS denies it)."),
 ("code", HEAD + "\nfrom pat_mm import bench\nfrom pat_mm.utils.resources import thermal_speed_limit, on_ac_power\nprint('on AC power:', on_ac_power(), '| thermal speed limit:', thermal_speed_limit())"),
 ("code", "RUN_BENCH = False\nBENCH_CSV = OUTPUTS / 'bench' / 'bench.csv'\nif RUN_BENCH or not BENCH_CSV.exists():\n    df = bench.run_suite(sizes=('S', 'M', 'L'), batches=(4, 8, 16), steps=3)\n    BENCH_CSV.parent.mkdir(exist_ok=True); df.to_csv(BENCH_CSV, index=False)\ndf = pd.read_csv(BENCH_CSV)\ndf"),
 ("code", "viz.plot_bench(df); plt.show()"),
 ("md", "## Extrapolated staged-L5 cost per task (upper bound; inner selection runs head + 2 fine-tune schedules, then a refit)"),
 ("code", "best = df[df.status == 'ok'].sort_values('train_s_per_sample').drop_duplicates('size')\nft = cfg['pat']['finetune']['ft_stage']\nrows = []\nfor _, r in best.iterrows():\n    e = bench.estimate_finetune_hours(r, 4437, ft['max_epochs'] * (len(ft['encoder_lrs']) + 1), cfg['cv']['n_splits'], 1, cfg['pat']['finetune']['val_fraction'])\n    rows.append({'size': r['size'], 'batch': r['batch'], 'hours_per_task_upper': round(e['hours_per_task_max'], 2)})\npd.DataFrame(rows)"),
])

nb("04_pat_arms.ipynb", [
 ("md", "# 04 - PAT arms\nFrozen embeddings are computed under a FIT SCOPE (scaler fitted on one training fold only); there is no whole-cohort scaling. "
        "The staged L5 fine-tune selects its schedule on an inner validation split and is refit on the outer-training fold."),
 ("code", HEAD + "\nfrom pat_mm.data.dataset import build_dataset, TaskView\nfrom pat_mm.arms import Context, make_scope\nfrom pat_mm.cv import make_folds, split\nfrom pat_mm.quick import quick_cv\nds = build_dataset(cfg)\nctx = Context(ds, cfg, embed_cache_dir=OUTPUTS / 'embeddings_v2')"),
 ("code", "TASK, SIZE = 'depression', 'S'\ntv = TaskView(ds, TASK, cfg['tasks'][TASK])\ntr, te = split(make_folds(tv.y, 5, 1, cfg['run']['seed']), 0, 0)\nscope = make_scope(tv, tr, repeat=0, fold=0, exclude_task_rows=te)\nE = ctx.embedding_for(SIZE, scope, tv.rows[tr])\nfrom sklearn.decomposition import PCA\nZ = PCA(2, random_state=0).fit_transform(E)\nfig, ax = plt.subplots(figsize=(6, 4.5)); sc = ax.scatter(Z[:, 0], Z[:, 1], c=ds.tab.age.to_numpy()[tv.rows[tr]], s=6); plt.colorbar(sc, label='age'); plt.show()"),
 ("code", "res, preds, infos = quick_cv(ds, cfg, TASK, ['l0_demo__lr', f'l4_probe_{SIZE}__lr'], n_repeats=1, ctx=ctx)\nres"),
 ("md", "## One staged fine-tune fold (diagnostic; inner-validation learning curves)"),
 ("code", "RUN_L5 = False\nif RUN_L5:\n    res5, p5, inf5 = quick_cv(ds, cfg, TASK, ['l5_ft_S'], n_repeats=1, folds=[0], ctx=ctx)\n    display(res5); print(inf5[0]['selected'])\n    for name, h in inf5[0]['histories'].items():\n        h = pd.DataFrame(h); plt.plot(h.epoch, h.val_loss, label=name)\n    plt.legend(); plt.ylabel('inner validation log loss'); plt.show()"),
])

nb("05_results.ipynb", [
 ("md", "# 05 - Results\nReads a run's VALIDATED predictions. Estimands are labelled; incomplete runs are flagged. No model is fitted on outer-test scores."),
 ("code", HEAD + "\nfrom pat_mm import report\nfrom pat_mm.provenance import read_json\nRUN = 'scientific_main_v2' if (OUTPUTS / 'scientific_main_v2' / 'run_status.json').exists() else 'scientific_smoke_v5'\nrun_dir = OUTPUTS / RUN\nrun_cfg = load_config(run_dir / 'config_snapshot.yaml')\nprint(RUN, read_json(run_dir / 'run_status.json'))\ntasks = report.list_tasks(run_dir); NS = run_cfg['cv']['n_splits']"),
 ("md", "## Prespecified contrasts (primary family Holm-adjusted; CIs conditional on fixed scores; cvt_* = training-uncertainty sensitivity)"),
 ("code", "con = report.contrast_table(run_dir, run_cfg, n_boot=500)\ncon[[c for c in ['family', 'task', 'contrast', 'arm_a', 'arm_b', 'n', 'events', 'd_auroc', 'd_auroc_lo', 'd_auroc_hi', 'p_holm_primary', 'cvt_lo', 'cvt_hi', 'status'] if c in con]].round(4)"),
 ("md", "## Ladder vs L2 (LR), mean-within-fold estimand on common repeats, with calibration"),
 ("code", "ladder = report.ladder_table(run_dir, tasks, 'l2_tab__lr', 'common', 500, NS)\nladder.round(3)"),
 ("code", "for t in tasks:\n    viz.plot_ladder(ladder, t, 'l2_tab__lr'); plt.show()"),
 ("md", "## Time and machine stress"),
 ("code", "report.timing_summary(run_dir).round(2)"),
 ("code", "viz.plot_resource_timeline(run_dir / 'logs' / 'resource.csv'); plt.show()"),
])
print("wrote", sorted(p.name for p in OUT.glob("*.ipynb")))
